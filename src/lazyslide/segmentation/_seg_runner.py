from __future__ import annotations

import shutil
import tempfile
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree, box, prepare
from wsidata import TileSpec, WSIData
from wsidata.io import add_shapes

from lazyslide import _api
from lazyslide._checkpoint import (
    _DEFAULT_MAX_DIRTY_BYTES,
    CheckpointManager,
    COWBlockAccumulator,
    _atomic_save_npy,
    _atomic_write_parquet,
    fingerprint_amp,
    fingerprint_model,
    fingerprint_shapes,
    fingerprint_tiles,
    resumable_subset,
)
from lazyslide._const import Key
from lazyslide._utils import default_pbar, find_stack_level, warn_deprecated
from lazyslide.cv import (
    InstanceMap,
    ProbabilityMap,
    nms,
)
from lazyslide.cv.mask import repair_invalid_geometry

if TYPE_CHECKING:
    import torch
    from lazyslide_models import SegmentationModelProtocol


def _pool_cell_features(
    instance_map: np.ndarray,
    patch_token_map: np.ndarray,
    instance_ids,
) -> dict[int, np.ndarray]:
    """Mean-pool patch tokens for each instance in ``instance_ids``.

    For every instance, tokens are averaged over the patches whose
    nearest-neighbour downsampled location falls inside the instance — the same
    pooling as a per-instance ``(instance_map == id)`` mask, computed for all
    instances at once.

    Parameters
    ----------
    instance_map : np.ndarray, shape ``[H, W]``
        Integer instance ID map for the tile.
    patch_token_map : np.ndarray, shape ``[D, PH, PW]``
        Patch token feature map from a ViT segmentation model.
    instance_ids : sequence of int
        The instance IDs to extract features for.

    Returns
    -------
    dict[int, np.ndarray]
        Mapping ``instance_id -> mean-pooled feature vector [D]``.
    """
    D, PH, PW = patch_token_map.shape
    H, W = instance_map.shape
    ids = np.asarray(list(instance_ids))
    if ids.size == 0:
        return {}

    # Nearest-neighbour downsample of the instance labels to patch resolution,
    # done once and reused for every instance.
    row_idx = np.round(np.linspace(0, H - 1, PH)).astype(int)
    col_idx = np.round(np.linspace(0, W - 1, PW)).astype(int)
    inst_patch = instance_map[np.ix_(row_idx, col_idx)].reshape(-1)  # [P]
    tokens = patch_token_map.reshape(D, -1)  # [D, P]

    # Membership of each patch to each requested instance: [K, P].
    membership = inst_patch[None, :] == ids[:, None]
    counts = membership.sum(axis=1)  # [K]
    # Grouped sum of tokens per instance via one matmul: [K, P] @ [P, D] -> [K, D]
    sums = membership.astype(tokens.dtype) @ tokens.T

    features: dict[int, np.ndarray] = {}
    hit = counts > 0
    hit_idx = np.flatnonzero(hit)
    if hit_idx.size:
        means = sums[hit_idx] / counts[hit_idx, None].astype(tokens.dtype)
        for k, idx in enumerate(hit_idx):
            features[int(ids[idx])] = means[k]

    # Fallback: instances too small to land on any patch grid point use the
    # nearest patch token to their full-resolution centroid. Compute every such
    # centroid in a SINGLE pass over the full-res map (one np.isin + grouped
    # bincount) rather than one ``np.where`` scan per missed instance.
    miss_idx = np.flatnonzero(~hit)
    if miss_idx.size:
        miss_ids = ids[miss_idx]
        flat = instance_map.reshape(-1)
        sel = np.isin(flat, miss_ids)
        Km = miss_ids.size
        cnt = np.zeros(Km, dtype=np.int64)
        sum_y = np.zeros(Km, dtype=np.float64)
        sum_x = np.zeros(Km, dtype=np.float64)
        if sel.any():
            lin = np.flatnonzero(sel)
            order = np.argsort(miss_ids)
            slot = order[np.searchsorted(miss_ids[order], flat[lin])]
            cnt = np.bincount(slot, minlength=Km)
            sum_y = np.bincount(slot, weights=lin // W, minlength=Km)
            sum_x = np.bincount(slot, weights=lin % W, minlength=Km)
        for j, idx in enumerate(miss_idx):
            inst = int(ids[idx])
            if cnt[j] == 0:
                features[inst] = np.zeros(D, dtype=patch_token_map.dtype)
                continue
            py = min(int((sum_y[j] / cnt[j]) * PH / H), PH - 1)
            px = min(int((sum_x[j] / cnt[j]) * PW / W), PW - 1)
            features[inst] = patch_token_map[:, py, px]
    return features


def _nms_by_tissue(
    cells: gpd.GeoDataFrame,
    tissues: gpd.GeoDataFrame,
    prob_col: str,
) -> gpd.GeoDataFrame:
    """Run NMS independently for each tissue row.

    Cells are assigned to the first tissue piece they intersect so a cell that
    touches multiple tissue geometries is not duplicated in the output.
    """
    if len(cells) == 0:
        return cells
    if len(tissues) == 0:
        return cells.iloc[[]].reset_index(drop=True)

    chunks = []
    assigned = np.zeros(len(cells), dtype=bool)
    for tissue_geom in tissues.geometry:
        if tissue_geom is None or tissue_geom.is_empty:
            continue
        mask = (~assigned) & cells.geometry.intersects(tissue_geom).to_numpy()
        if not mask.any():
            continue
        assigned[mask] = True
        chunk = nms(cells.iloc[np.flatnonzero(mask)], prob_col)
        if len(chunk) > 0:
            chunks.append(chunk)

    if len(chunks) == 0:
        return cells.iloc[[]].reset_index(drop=True)
    return gpd.GeoDataFrame(
        pd.concat(chunks, ignore_index=True),
        crs=cells.crs,
    ).reset_index(drop=True)


class _CellFeatureStore:
    def __init__(self, low_memory: bool = False):
        self.low_memory = low_memory
        self._tmpdir = tempfile.TemporaryDirectory() if low_memory else None
        self._chunks = []
        self._id_chunks: list[np.ndarray] = []
        self._dtype = None
        self._dim = None

    def append(self, features: np.ndarray, cell_ids: np.ndarray):
        if features.size == 0:
            return
        features = np.asarray(features)
        cell_ids = np.asarray(cell_ids, dtype=np.int64)
        if self._dtype is None:
            self._dtype = features.dtype
            self._dim = features.shape[1]
        self._id_chunks.append(cell_ids.copy())
        if self.low_memory:
            path = f"{self._tmpdir.name}/cell_features_{len(self._chunks)}.npy"
            chunk = np.lib.format.open_memmap(
                path,
                mode="w+",
                dtype=features.dtype,
                shape=features.shape,
            )
            chunk[:] = features
            chunk.flush()
            self._chunks.append(path)
        else:
            self._chunks.append(features)

    def __len__(self) -> int:
        return len(self._chunks)

    def select(
        self,
        surviving_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        surviving_ids = np.asarray(surviving_ids, dtype=np.int64)
        if surviving_ids.size == 0:
            features = np.empty((0, self._dim), dtype=self._dtype)
            return features, surviving_ids, np.zeros(0, dtype=bool)

        feature_ids = np.concatenate(self._id_chunks).astype(np.int64, copy=False)
        order = np.argsort(feature_ids)
        sorted_ids = feature_ids[order]
        loc = np.searchsorted(sorted_ids, surviving_ids)
        valid = loc < sorted_ids.size
        valid[valid] &= sorted_ids[loc[valid]] == surviving_ids[valid]
        loc = loc[valid]
        selected_ids = surviving_ids[valid]
        selected_pos = order[loc]
        if self.low_memory:
            features = self._select_low_memory(selected_pos)
        else:
            all_features = np.concatenate(self._chunks, axis=0)
            features = all_features[selected_pos]
        return features, selected_ids, valid

    def _select_low_memory(self, selected_pos: np.ndarray) -> np.ndarray:
        features = np.empty(
            (len(selected_pos), self._dim),
            dtype=self._dtype,
        )
        offsets = np.cumsum([0, *[len(ids) for ids in self._id_chunks]])
        for chunk_ix, path in enumerate(self._chunks):
            start, end = offsets[chunk_ix], offsets[chunk_ix + 1]
            mask = (selected_pos >= start) & (selected_pos < end)
            if not mask.any():
                continue
            chunk = np.load(path, mmap_mode="r")
            features[mask] = chunk[selected_pos[mask] - start]
        return features

    def append_file(self, path: str | Path, cell_ids: np.ndarray) -> None:
        """Register an existing on-disk ``.npy`` feature chunk (mmap-backed)."""
        cell_ids = np.asarray(cell_ids, dtype=np.int64)
        if cell_ids.size == 0:
            return
        chunk = np.load(path, mmap_mode="r")
        if self._dtype is None:
            self._dtype = chunk.dtype
            self._dim = chunk.shape[1]
        self._id_chunks.append(cell_ids.copy())
        self._chunks.append(str(path))
        self.low_memory = True

    def close(self):
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def _atomic_write_geoparquet(path: Path, gdf: gpd.GeoDataFrame) -> None:
    _atomic_write_parquet(gdf.reset_index(drop=True), path)


def semantic(
    wsi: WSIData,
    model: str | SegmentationModelProtocol,
    tile_key=Key.tiles,
    class_names: list[str] | Mapping[int, str] | None = None,
    transform=None,
    mode: Literal["constant", "gaussian"] = "gaussian",
    sigma_scale: float = 0.125,
    low_memory: bool | None = None,
    threshold: float = 0.5,
    ignore_index: int | None = 0,
    buffer_px: int = 2,
    chunk_size: int = 512,
    batch_size=4,
    num_workers=0,
    device=None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype = None,
    pbar: bool | None = None,
    key_added="anatomical_structures",
    *,
    prefetch_factor: int | None = None,
    compile: bool | None = None,
    compile_kws: dict | None = None,
    checkpoint: str | Path | None = None,
    checkpoint_interval: float | None = None,
    checkpoint_mode: Literal["resume", "overwrite"] = "resume",
):
    """
    :term:`Semantic segmentation` for the :term:`whole slide image <WSI>`.

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The WSIData object to work on.
    model : str or SegmentationModelProtocol
        The segmentation model: a model registry key (see :ref:`models-section`)
        or a model instance.
    tile_key : str, default: "tiles"
        The key of the tile table.
    class_names : list of str or dict, optional
        The class names for the segmentation. Either a list of class names or a dict mapping class indices to names.
    transform : callable, default: None
        The transformation to apply to each input tile before segmentation.
    mode : {"constant", "gaussian"}, default: "gaussian"
        The probability distribution to apply for the prediction map.
        "constant" uses uniform weights, "gaussian" applies a Gaussian weighting.
        Only matters where tiles overlap.
    sigma_scale : float, default: 0.125
        The scale of the Gaussian sigma for the importance map if mode is "gaussian".
    low_memory : bool, optional
        .. deprecated:: 0.13.0
            Has no effect and will be removed in 0.14.0.
    threshold : float, default: 0.5
        The threshold to binarize the probability map for segmentation.
    ignore_index : int or None, default: 0
        The index to ignore during segmentation (e.g., background).
    buffer_px : int, default: 2
        The buffer in pixels to apply when merging :term:`polygons <polygon>`.
    chunk_size : int, default: 512
        The size of chunks to process at a time when merging probability maps.
    batch_size : int, default: 4
        The batch size for segmentation.
    num_workers : int, default: 0
        The number of workers for data loading.
    device : str, default: None
        The device for the model (e.g., "cpu" or "cuda"). If None, automatically selected.
    amp : bool, optional
        Whether to use automatic mixed precision.
    autocast_dtype : torch.dtype, optional
        The dtype for automatic mixed precision.
    pbar : bool, optional
        Whether to show the progress bar.
    key_added : str, default: "anatomical_structures"
        The key for the added :term:`instance` shapes in the WSIData object.
    prefetch_factor : int, optional
        The number of batches loaded in advance by each worker.
        Only used when :code:`num_workers > 0`.
    compile : bool, optional
        Whether to compile the model with :func:`torch.compile`.
        Compilation is best-effort and is silently skipped for models
        that do not support it.
    compile_kws : dict, optional
        Keyword arguments passed to :func:`torch.compile`.
    checkpoint : str or Path, optional
        Directory path for saving and resuming run progress. When provided,
        per-tissue progress and spatial probability blocks are flushed
        periodically to disk so interrupted runs resume automatically.
    checkpoint_interval : float, optional
        Minimum interval in seconds between checkpoint flushes. If None, uses
        ``settings.checkpoint_interval``. Set to ``0`` to flush every batch.
    checkpoint_mode : {"resume", "overwrite"}, default: "resume"
        How to handle an existing checkpoint at ``checkpoint``. ``"resume"``
        validates compatibility and continues from the last committed tile;
        ``"overwrite"`` discards previous checkpoint artifacts and starts fresh.

    Returns
    -------
    None
        The segmentation results are added to the WSIData object under the specified key.

    """
    raw_model = model
    if isinstance(model, str):
        from lazyslide_models import MODEL_REGISTRY

        model = MODEL_REGISTRY[model]()
    spec = wsi.tile_spec(tile_key)
    if spec is not None and (spec.overlap_x == 0 or spec.overlap_y == 0):
        warnings.warn(
            f"The tiles in '{tile_key}' do not overlap, so the tile grid can show "
            "in the masks. Consider zs.pp.tile_tissues(..., overlap=0.25).",
            stacklevel=find_stack_level(),
        )
    runner = SemanticSegmentationRunner(
        wsi=wsi,
        model=model,
        tile_key=tile_key,
        transform=transform,
        mode=mode,
        sigma_scale=sigma_scale,
        low_memory=low_memory,
        threshold=threshold,
        ignore_index=ignore_index,
        buffer_px=buffer_px,
        chunk_size=chunk_size,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        device=device,
        amp=amp,
        autocast_dtype=autocast_dtype,
        compile=compile,
        compile_kws=compile_kws,
        pbar=pbar,
        class_names=class_names,
        checkpoint=checkpoint,
        checkpoint_interval=checkpoint_interval,
        checkpoint_mode=checkpoint_mode,
        _raw_model=raw_model,
    )
    shapes = runner.run()
    # Add the segmentation results to the WSIData
    add_shapes(wsi, key=key_added, shapes=shapes.explode().reset_index(drop=True))


def _initialize_merging_prob_masks(out: np.ndarray, height: int, width: int):
    """Create the merging mask for one [C, H, W] tile probability map."""
    if out.ndim != 3:
        raise ValueError(f"Unsupported shape for probability mask: {out.shape}")
    return np.zeros((out.shape[0], height, width), dtype=np.float32)


def create_importance_map(
    patch_size: (int, int),
    sigma_scale: float = 0.125,
    mode: Literal["constant", "gaussian"] = "gaussian",
):
    import torch

    if mode == "constant":
        return torch.ones(patch_size)
    elif mode == "gaussian":
        sigmas = torch.tensor(patch_size) * sigma_scale

        importance_map = None
        for i, size in enumerate(patch_size):
            x = torch.arange(
                start=-(size - 1) / 2.0,
                end=(size - 1) / 2.0 + 1,
                dtype=torch.float,
            )
            x = torch.exp(x**2 / (-2 * sigmas[i] ** 2))  # 1D gaussian
            if i == 0:
                importance_map = x
            else:
                importance_map = importance_map.unsqueeze(-1) * x.unsqueeze(0)
        # Floor the weights so a small sigma_scale cannot underflow them to 0 and
        # drop pixels covered only by tile edges. MONAI floors at 1e-3, but that
        # ties every weight beyond ~3.7 sigma, so overlaps near tile corners
        # would blend as a plain average.
        return importance_map.clamp_(min=1e-6)
    else:
        raise ValueError(
            f"Unsupported mode: {mode}. Supported modes are 'constant' and 'gaussian'."
        )


class Runner(ABC):
    @abstractmethod
    def run(self) -> gpd.GeoDataFrame:
        """
        Run the segmentation.
        This method should be implemented by subclasses.
        """

    def __call__(self):
        """
        Call the run method.
        This method is provided for convenience and can be overridden by subclasses.
        """
        return self.run()

    @staticmethod
    def tiler(array, tile_size=512):
        _C, H, W = array.shape

        if H <= tile_size and W <= tile_size:
            # Image is smaller than the tile size — yield once
            yield array, (0, H, 0, W)
        else:
            for i in range(0, max(H, 1), tile_size):
                for j in range(0, max(W, 1), tile_size):
                    i_end = min(i + tile_size, H)
                    j_end = min(j + tile_size, W)
                    tile = array[:, i:i_end, j:j_end]
                    yield tile, (i, i_end, j, j_end)


class TileDataset:
    """A map-style dataset over the tiles of a WSI.

    Deliberately a plain class rather than a ``torch.utils.data.Dataset``
    subclass. It uses no torch itself, and PyTorch's ``DataLoader`` accepts any
    object implementing ``__len__`` and ``__getitem__`` as a map-style dataset,
    so keeping it torch-free means importing this module does not import torch.

    Defining it at module level (instead of inside a closure) is what keeps it
    picklable: ``DataLoader(num_workers>0)`` pickles the dataset under the spawn
    start method (the default on macOS/Windows), which requires the class to be
    importable by its qualified name.
    """

    def __init__(
        self,
        wsi: WSIData,
        tiles: gpd.GeoDataFrame,
        tile_spec: TileSpec,
        transform: Callable | None = None,
    ):
        self.tiles_xy = tiles.bounds[["minx", "miny"]].to_numpy()
        self.tile_spec = tile_spec
        self.reader = wsi.reader
        self.reader.detach_reader()
        self.transform = transform

    def __len__(self):
        return len(self.tiles_xy)

    def __getitem__(self, idx):
        x, y = self.tiles_xy[idx]
        # Read the tile image from the WSI
        img = self.reader.get_region(
            x,
            y,
            width=self.tile_spec.ops_width,
            height=self.tile_spec.ops_height,
            level=self.tile_spec.ops_level,
        )
        img = self.reader.resize_img(
            img, dsize=[self.tile_spec.width, self.tile_spec.height]
        )
        if self.transform:
            img = self.transform(img)

        return {
            "image": img,
            "x": x,
            "y": y,
        }


class SemanticSegmentationRunner(Runner):
    def __init__(
        self,
        wsi: WSIData,
        model: SegmentationModelProtocol,
        tile_key: str = Key.tiles,
        transform: Callable | None = None,
        mode: Literal["constant", "gaussian"] = "gaussian",
        sigma_scale: float = 0.125,
        low_memory: bool | None = None,
        threshold: float = 0.5,
        ignore_index: int | None = 0,
        class_names: list[str] | Mapping[int, str] | None = None,
        buffer_px: int = 2,
        chunk_size: int = 512,
        batch_size: int = 4,
        num_workers: int = 0,
        device: str | None = None,
        amp: bool | None = None,
        autocast_dtype: torch.dtype = None,
        pbar: bool | None = None,
        *,
        prefetch_factor: int | None = None,
        compile: bool | None = None,
        compile_kws: dict | None = None,
        checkpoint: str | Path | None = None,
        checkpoint_interval: float | None = None,
        checkpoint_mode: Literal["resume", "overwrite"] = "resume",
        _checkpoint_task: str = "seg.semantic",
        _raw_model: object | None = None,
        _checkpoint_extra_fp: dict | None = None,
    ):
        if low_memory is not None:
            warn_deprecated(
                "`low_memory` of `zs.seg.semantic`, `zs.seg.artifact` and "
                "`SemanticSegmentationRunner` is deprecated since v0.13.0 and will be "
                "removed in v0.14.0; it has no effect, remove it."
            )
        self.wsi = wsi
        self.model = model
        self._raw_model = model if _raw_model is None else _raw_model
        self._custom_transform = transform is not None
        self.tile_key = tile_key
        self.transform = transform or model.get_transform()
        self.mode = mode
        self.sigma_scale = sigma_scale
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.buffer_px = buffer_px
        self.chunk_size = chunk_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.device = _api.default_value("device", device)
        self._compile = compile
        self._compile_kws = compile_kws
        self._model_prepared = False
        self.amp = _api.default_value("amp", amp)
        self.autocast_dtype = _api.default_value("autocast_dtype", autocast_dtype)
        self.class_names = class_names
        self.pbar = _api.default_value("pbar", pbar)
        self.checkpoint = checkpoint
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_mode = checkpoint_mode
        self._checkpoint_task = _checkpoint_task
        self._checkpoint_extra_fp = dict(_checkpoint_extra_fp or {})
        if self.checkpoint is None:
            self._prepare_model()

        self.tile_spec = wsi.tile_spec(tile_key)
        tissue_key = self.tile_spec.tissue_name
        self.has_tissue = tissue_key in wsi
        # No tissue associated with the tile key
        # Uses the whole image as a single tissue

        if not self.has_tissue:
            wsi_bounds = wsi.properties.bounds
            bx, by, bw, bh = wsi_bounds
            tissues = gpd.GeoDataFrame(
                {
                    "tissue_id": [0],
                    "geometry": [box(bx, by, bx + bw, by + bh)],
                }
            )
        else:
            tissues = wsi[tissue_key]
        self.tissues = tissues
        self.downsample = self.tile_spec.base_downsample

    @cached_property
    def importance_map(self):
        """
        Create the importance map based on the patch size and sigma scale.
        The importance map is used to weight the model output.
        """
        patch_size = (self.tile_spec.height, self.tile_spec.width)
        return create_importance_map(
            patch_size=patch_size,
            sigma_scale=self.sigma_scale,
            mode=self.mode,
        )

    def _polygonize_chunks(self, chunk_iter, tissue, minx: float, miny: float):
        """Convert normalized ``(chunk, (i, i_end, j, j_end))`` slices into dissolved polygons."""
        seg_objects = []
        for tile, (i, _i_end, j, _j_end) in chunk_iter:
            if tile.sum() > 0:
                m = ProbabilityMap(tile, class_names=self.class_names)
                df = m.to_polygons(
                    threshold=self.threshold, ignore_index=self.ignore_index
                )
                if len(df) > 0:
                    df["geometry"] = df["geometry"].translate(xoff=j, yoff=i)
                    seg_objects.append(df)
        if len(seg_objects) == 0:
            return []
        seg_results = pd.concat(seg_objects, ignore_index=True).reset_index(drop=True)
        seg_results["geometry"] = (
            seg_results["geometry"]
            .scale(xfact=self.downsample, yfact=self.downsample, origin=(0, 0))
            .translate(xoff=minx, yoff=miny)
            .buffer(0)
        )
        tissue_results = []
        for class_id, class_group in seg_results.groupby("class"):
            tol = max(1.0, float(self.buffer_px) * float(self.downsample))
            buffered = class_group.geometry.buffer(tol)
            united = buffered.union_all()
            cleaned = gpd.GeoDataFrame(geometry=[united.buffer(-tol)])
            cleaned = cleaned.explode(index_parts=False).reset_index(drop=True)
            cleaned = cleaned[cleaned.intersects(tissue)]
            cleaned["class"] = class_id
            if "prob" in class_group:
                cleaned["prob"] = float(class_group["prob"].max())
            tissue_results.append(cleaned)
        return tissue_results

    def _build_checkpoint_manager(self) -> CheckpointManager:
        assert self.checkpoint is not None
        model_fp, unverified = fingerprint_model(self._raw_model)
        if self._custom_transform:
            unverified.append(
                "Custom `transform` cannot be verified for changes on resume."
            )
        fp = {
            "tiles": fingerprint_tiles(self.wsi, self.tile_key),
            "tissues": fingerprint_shapes(self.tissues),
            "model": model_fp,
            "mode": self.mode,
            "sigma_scale": float(self.sigma_scale),
            "threshold": float(self.threshold),
            "ignore_index": self.ignore_index,
            "buffer_px": int(self.buffer_px),
            "chunk_size": int(self.chunk_size),
            "class_names": self.class_names,
            "custom_transform": self._custom_transform,
            **self._checkpoint_extra_fp,
        }
        return CheckpointManager(
            self.checkpoint,
            task=self._checkpoint_task,
            fingerprint=fp,
            soft_fingerprint=fingerprint_amp(self.amp, self.autocast_dtype),
            unverified_warnings=unverified,
            mode=self.checkpoint_mode,
            interval=self.checkpoint_interval,
        )

    def _prepare_model(self) -> None:
        if not self._model_prepared:
            self.model.to(self.device)
            self.model = _api.maybe_compile(
                self.model, self._compile, self._compile_kws
            )
            self._model_prepared = True

    def run(self) -> gpd.GeoDataFrame:
        import torch
        from torch.utils.data import DataLoader

        ckpt_ctx = (
            self._build_checkpoint_manager()
            if self.checkpoint is not None
            else nullcontext(None)
        )

        with ckpt_ctx as ckpt:
            if ckpt is not None and ckpt.is_completed:
                tissue_files = list(ckpt.state.get("tissue_files", []))
                if not tissue_files:
                    return gpd.GeoDataFrame(columns=["geometry"])
                frames = [
                    gpd.read_parquet(ckpt.dir / "tissues" / f) for f in tissue_files
                ]
                return gpd.GeoDataFrame(
                    pd.concat(frames, ignore_index=True)
                ).reset_index(drop=True)

            self._prepare_model()
            results = []
            saved_tissue_idx = (
                int(ckpt.state.get("tissue_idx", 0)) if ckpt is not None else 0
            )
            tissue_files: list[str] = (
                list(ckpt.state.get("tissue_files", [])) if ckpt is not None else []
            )
            sig_ctx = ckpt.guard_signals() if ckpt is not None else nullcontext()

            with sig_ctx, default_pbar(disable=not self.pbar) as progress_bar:
                amp_ctx = _api.autocast(self.device, self.amp, self.autocast_dtype)
                loader_kws = _api.loader_kws(
                    self.device, self.num_workers, self.prefetch_factor
                )
                non_blocking = loader_kws["pin_memory"]
                importance = self.importance_map.numpy()
                with amp_ctx, torch.inference_mode():
                    for tissue_idx, (_, row) in enumerate(self.tissues.iterrows()):
                        if ckpt is not None and tissue_idx < saved_tissue_idx:
                            continue
                        tid = row["tissue_id"]
                        tissue = row["geometry"]
                        minx, miny, maxx, maxy = tissue.bounds
                        height, width = maxy - miny, maxx - minx
                        # map the tissue bounds to the tile mpp
                        height, width = (
                            int(height / self.downsample),
                            int(width / self.downsample),
                        )

                        # Get tiles within the tissue bounds
                        if self.has_tissue:
                            current_tiles = self.wsi[self.tile_key][
                                self.wsi[self.tile_key]["tissue_id"] == tid
                            ]
                        else:
                            current_tiles = self.wsi[self.tile_key]

                        start_tile_idx = (
                            int(ckpt.state.get("next_tile_idx", 0))
                            if (ckpt is not None and tissue_idx == saved_tissue_idx)
                            else 0
                        )

                        if ckpt is not None:
                            acc: COWBlockAccumulator | None = None
                            saved_nc = (
                                ckpt.state.get("n_channels")
                                if tissue_idx == saved_tissue_idx
                                else None
                            )
                            if saved_nc is not None and start_tile_idx > 0:
                                acc = COWBlockAccumulator(
                                    ckpt.dir / "blocks",
                                    (height, width),
                                    int(saved_nc),
                                    channels_last=False,
                                    block_size=self.chunk_size,
                                    active_blocks=ckpt.state.get("blocks"),
                                )
                            processed = start_tile_idx

                            def _flush_tissue_acc(_acc=None, _tidx=tissue_idx, _proc=0):
                                if _acc is None:
                                    return
                                next_seq = int(ckpt.state.get("block_seq", 0)) + 1
                                new_active, superseded = _acc.flush_dirty(next_seq)
                                ckpt.commit(
                                    {
                                        "tissue_idx": _tidx,
                                        "next_tile_idx": _proc,
                                        "blocks": new_active,
                                        "block_seq": next_seq,
                                        "n_channels": _acc.n_channels,
                                        "tissue_files": tissue_files,
                                    }
                                )
                                _acc.commit_dirty(new_active, superseded)

                            if len(current_tiles) > 0:
                                ds = TileDataset(
                                    wsi=self.wsi,
                                    tiles=current_tiles,
                                    tile_spec=self.tile_spec,
                                    transform=self.transform,
                                )
                                n_cur = len(ds)
                                run_ds = (
                                    resumable_subset(ds, start_tile_idx)
                                    if start_tile_idx < n_cur
                                    else None
                                )
                                dl = (
                                    DataLoader(
                                        run_ds,
                                        batch_size=self.batch_size,
                                        shuffle=False,
                                        **loader_kws,
                                    )
                                    if run_ds is not None
                                    else []
                                )
                                task = progress_bar.add_task(
                                    f"Processing tissue {tid}",
                                    total=n_cur,
                                    completed=start_tile_idx,
                                )
                                mutating_batch = False
                                try:
                                    for chunk in dl:
                                        images = chunk["image"]
                                        xs, ys = (
                                            np.asarray(chunk["x"]),
                                            np.asarray(chunk["y"]),
                                        )
                                        images = images.to(
                                            self.device, non_blocking=non_blocking
                                        )
                                        output = self.model.segment(images)
                                        probability_map = output.probability_map
                                        if probability_map is None:
                                            raise ValueError(
                                                "Semantic segmentation requires probability_map "
                                                "but the model returned None. "
                                                "This model may only support instance segmentation."
                                            )
                                        if isinstance(probability_map, torch.Tensor):
                                            probability_map = (
                                                probability_map
                                                * self.importance_map.to(
                                                    probability_map.device
                                                )
                                            )
                                            probability_map = (
                                                probability_map.detach()
                                                .float()
                                                .cpu()
                                                .numpy()
                                            )
                                        elif isinstance(probability_map, np.ndarray):
                                            probability_map = (
                                                probability_map * importance
                                            )
                                        else:
                                            raise TypeError(
                                                f"Probability map type {type(probability_map)} is not supported"
                                            )
                                        mutating_batch = True
                                        for i in range(len(xs)):
                                            if acc is None:
                                                if probability_map[i].ndim != 3:
                                                    raise ValueError(
                                                        f"Unsupported shape for probability mask: {probability_map[i].shape}"
                                                    )
                                                acc = COWBlockAccumulator(
                                                    ckpt.dir / "blocks",
                                                    (height, width),
                                                    int(probability_map[i].shape[0]),
                                                    channels_last=False,
                                                    block_size=self.chunk_size,
                                                    active_blocks=ckpt.state.get(
                                                        "blocks"
                                                    ),
                                                )
                                            pos_x = int(
                                                (xs[i] - minx) / self.downsample
                                            )
                                            pos_y = int(
                                                (ys[i] - miny) / self.downsample
                                            )
                                            acc.add_tile(
                                                pos_y,
                                                pos_x,
                                                probability_map[i],
                                                importance,
                                            )
                                        processed += len(images)
                                        mutating_batch = False
                                        progress_bar.update(task, advance=len(images))
                                        progress_bar.refresh()
                                        if (
                                            ckpt.interrupted_signal is not None
                                            or (
                                                acc is not None
                                                and acc.needs_memory_flush()
                                            )
                                            or ckpt.should_flush()
                                        ):
                                            _flush_tissue_acc(
                                                acc, tissue_idx, processed
                                            )
                                            ckpt.raise_if_interrupted()
                                except KeyboardInterrupt:
                                    if not mutating_batch:
                                        _flush_tissue_acc(acc, tissue_idx, processed)
                                    raise

                            if acc is not None:
                                if acc.has_dirty() or processed != ckpt.next_tile_idx:
                                    _flush_tissue_acc(acc, tissue_idx, processed)
                                tissue_results = self._polygonize_chunks(
                                    acc.iter_normalized_blocks(), tissue, minx, miny
                                )
                                if tissue_results:
                                    tissue_gdf = gpd.GeoDataFrame(
                                        pd.concat(tissue_results, ignore_index=True)
                                    ).reset_index(drop=True)
                                    fname = f"tissue_{tissue_idx:06d}.parquet"
                                    _atomic_write_geoparquet(
                                        ckpt.dir / "tissues" / fname, tissue_gdf
                                    )
                                    tissue_files.append(fname)
                            # Advance past this tissue and clean up its temporary blocks
                            ckpt.commit(
                                {
                                    "tissue_idx": tissue_idx + 1,
                                    "next_tile_idx": 0,
                                    "blocks": {},
                                    "block_seq": 0,
                                    "n_channels": None,
                                    "tissue_files": tissue_files,
                                }
                            )
                            shutil.rmtree(ckpt.dir / "blocks", ignore_errors=True)
                            continue

                        # Non-checkpoint path
                        prob_mask = None
                        count_mask = np.zeros((height, width), dtype=np.float32)

                        if len(current_tiles) > 0:
                            ds = TileDataset(
                                wsi=self.wsi,
                                tiles=current_tiles,
                                tile_spec=self.tile_spec,
                                transform=self.transform,
                            )
                            dl = DataLoader(
                                ds, batch_size=self.batch_size, **loader_kws
                            )

                            task = progress_bar.add_task(
                                f"Processing tissue {tid}", total=len(ds)
                            )

                            for chunk in dl:
                                images = chunk["image"]
                                xs, ys = np.asarray(chunk["x"]), np.asarray(chunk["y"])
                                images = images.to(
                                    self.device, non_blocking=non_blocking
                                )
                                output = self.model.segment(images)

                                probability_map = output.probability_map
                                if probability_map is None:
                                    raise ValueError(
                                        "Semantic segmentation requires probability_map "
                                        "but the model returned None. "
                                        "This model may only support instance segmentation."
                                    )

                                if isinstance(probability_map, torch.Tensor):
                                    # Update the out tensor with the importance map
                                    probability_map = (
                                        probability_map
                                        * self.importance_map.to(probability_map.device)
                                    )
                                    # Get output back to cpu
                                    probability_map = (
                                        probability_map.detach().cpu().numpy()
                                    )
                                elif isinstance(probability_map, np.ndarray):
                                    probability_map *= importance
                                else:
                                    raise TypeError(
                                        f"Probability map type {type(probability_map)} is not supported"
                                    )

                                # Calculate the position of the tile in the tissue bounds
                                for i in range(len(xs)):
                                    # Update the probability mask
                                    if prob_mask is None:
                                        # Initialize the probability mask with the shape of the output
                                        prob_mask = _initialize_merging_prob_masks(
                                            probability_map[i], height, width
                                        )
                                    pos_x = int((xs[i] - minx) / self.downsample)
                                    pos_y = int((ys[i] - miny) / self.downsample)
                                    slice_y = slice(
                                        pos_y,
                                        np.clip(
                                            pos_y + self.tile_spec.height,
                                            a_max=height,
                                            a_min=None,
                                        ),
                                    )
                                    slice_x = slice(
                                        pos_x,
                                        np.clip(
                                            pos_x + self.tile_spec.width,
                                            a_max=width,
                                            a_min=None,
                                        ),
                                    )
                                    # Clip out if it exceeds the mask boundaries
                                    h = slice_y.stop - slice_y.start
                                    w = slice_x.stop - slice_x.start
                                    prob_mask[:, slice_y, slice_x] += probability_map[
                                        i
                                    ][:, :h, :w]
                                    # Sum the weights too, so the blend is a weighted mean
                                    count_mask[slice_y, slice_x] += importance[:h, :w]
                                progress_bar.update(task, advance=len(images))
                                progress_bar.refresh()
                        # Skip if no tiles were processed
                        if prob_mask is None:
                            continue
                        # Normalize by the weight sum; pixels no tile covers stay 0
                        np.divide(
                            prob_mask, count_mask, out=prob_mask, where=count_mask > 0
                        )
                        results.extend(
                            self._polygonize_chunks(
                                self.tiler(prob_mask, tile_size=self.chunk_size),
                                tissue,
                                minx,
                                miny,
                            )
                        )
                progress_bar.refresh()

            if ckpt is not None:
                ckpt.mark_completed(
                    {
                        "tissue_idx": len(self.tissues),
                        "next_tile_idx": 0,
                        "tissue_files": tissue_files,
                    }
                )
                if not tissue_files:
                    return gpd.GeoDataFrame(columns=["geometry"])
                frames = [
                    gpd.read_parquet(ckpt.dir / "tissues" / f) for f in tissue_files
                ]
                return gpd.GeoDataFrame(
                    pd.concat(frames, ignore_index=True)
                ).reset_index(drop=True)

        # Concatenate all results into a single GeoDataFrame
        if len(results) == 0:
            return gpd.GeoDataFrame(columns=["geometry"])
        return gpd.GeoDataFrame(pd.concat(results, ignore_index=True)).reset_index(
            drop=True
        )


class CellSegmentationRunner(Runner):
    def __init__(
        self,
        wsi: WSIData,
        model: SegmentationModelProtocol,
        tile_key: str = Key.tiles,
        transform: Callable | None = None,
        size_filter: bool = True,
        nucleus_size: (int, int) = (20, 1000),
        batch_size: int = 4,
        num_workers: int = 0,
        device: str | None = None,
        amp: bool | None = None,
        autocast_dtype: torch.dtype = None,
        class_names: list[str] | Mapping[int, str] | None = None,
        pbar: bool | None = None,
        extract_features: bool = False,
        low_memory: bool = False,
        postprocess_workers: int = 0,
        overlap_ownership: bool = False,
        *,
        prefetch_factor: int | None = None,
        compile: bool | None = None,
        compile_kws: dict | None = None,
        checkpoint: str | Path | None = None,
        checkpoint_interval: float | None = None,
        checkpoint_mode: Literal["resume", "overwrite"] = "resume",
        _raw_model: object | None = None,
        _checkpoint_extra_fp: dict | None = None,
    ):
        self.wsi = wsi
        self.model = model
        self._raw_model = model if _raw_model is None else _raw_model
        self._custom_transform = transform is not None
        self.tile_key = tile_key
        self.transform = transform or model.get_transform()
        self.size_filter = size_filter
        self.nucleus_size = nucleus_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.device = _api.default_value("device", device)
        self._compile = compile
        self._compile_kws = compile_kws
        self._model_prepared = False
        self.amp = _api.default_value("amp", amp)
        self.autocast_dtype = _api.default_value("autocast_dtype", autocast_dtype)
        self.class_names = class_names
        self.pbar = _api.default_value("pbar", pbar)
        self.extract_features = extract_features
        self.low_memory = low_memory
        self.checkpoint = checkpoint
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_mode = checkpoint_mode
        self._checkpoint_extra_fp = dict(_checkpoint_extra_fp or {})
        if self.checkpoint is None:
            self._prepare_model()
        if postprocess_workers < 0:
            raise ValueError("postprocess_workers must be non-negative")
        self.postprocess_workers = postprocess_workers

        self.tile_spec = wsi.tile_spec(tile_key)
        self.downsample = self.tile_spec.base_downsample
        self.overlap_ownership = overlap_ownership and (
            self.tile_spec.overlap_x > 0 or self.tile_spec.overlap_y > 0
        )
        self._tile_bounds = None
        self._tile_centers = None
        self._tile_neighbors = None
        self._tile_position_indices = None
        if self.overlap_ownership:
            tiles = self.wsi[self.tile_key]
            bounds = tiles.bounds[["minx", "miny", "maxx", "maxy"]].to_numpy()
            self._tile_bounds = bounds
            self._tile_centers = np.column_stack(
                ((bounds[:, 0] + bounds[:, 2]) / 2, (bounds[:, 1] + bounds[:, 3]) / 2)
            )
            tree = STRtree(tiles.geometry.to_numpy())
            self._tile_neighbors = [
                np.asarray(tree.query(geom, predicate="intersects"), dtype=np.int64)
                for geom in tiles.geometry
            ]
            self._tile_position_indices = {
                (float(row[0]), float(row[1])): i for i, row in enumerate(bounds)
            }

    def _instance_owner_filter(self, pos_x: float, pos_y: float):
        if not self.overlap_ownership:
            return None
        current = self._tile_position_indices.get((float(pos_x), float(pos_y)))
        if current is None:
            return None
        neighbors = self._tile_neighbors[current]

        def owns_region(region) -> bool:
            row, col = region.centroid
            point = np.asarray(
                [
                    float(pos_x) + col * self.downsample,
                    float(pos_y) + row * self.downsample,
                ]
            )
            bounds = self._tile_bounds[neighbors]
            covered = (
                (bounds[:, 0] <= point[0])
                & (point[0] <= bounds[:, 2])
                & (bounds[:, 1] <= point[1])
                & (point[1] <= bounds[:, 3])
            )
            candidates = neighbors[covered]
            if candidates.size == 0 or current not in candidates:
                return True
            delta = self._tile_centers[candidates] - point
            distance = np.einsum("ij,ij->i", delta, delta)
            owner = int(candidates[np.argmin(distance)])
            return owner == current

        return owns_region

    def _postprocess_batch(
        self,
        instance_map: np.ndarray,
        probability_map: np.ndarray | None,
        patch_token_map: np.ndarray | None,
        xs: np.ndarray,
        ys: np.ndarray,
        tile_box,
        tissue,
        class_names,
    ) -> list[tuple[gpd.GeoDataFrame, np.ndarray | None]]:
        """Polygonize and filter one inference batch on a CPU worker."""
        batch_results = []
        has_tokens = self.extract_features and patch_token_map is not None
        for i in range(len(xs)):
            pos_x = xs[i]
            pos_y = ys[i]
            out = instance_map[i]
            prob_map = probability_map[i] if probability_map is not None else None

            m = InstanceMap(out, prob_map=prob_map, class_names=class_names)
            df = m.to_polygons(
                detect_holes=False,
                region_filter=self._instance_owner_filter(pos_x, pos_y),
            )
            if len(df) == 0:
                continue

            df = df[~df["geometry"].intersects(tile_box)]
            if len(df) == 0:
                continue

            df = df.copy()
            geometry = df["geometry"].affine_transform(
                [self.downsample, 0, 0, self.downsample, pos_x, pos_y]
            )
            df["geometry"] = repair_invalid_geometry(geometry)

            if self.size_filter:
                df = df[df["geometry"].area.between(*self.nucleus_size)]
                if len(df) == 0:
                    continue
            df = df[df["geometry"].intersects(tissue)]
            if len(df) == 0:
                continue
            if "class" in df.columns:
                df = df[df["class"] != "Background"]
                if len(df) == 0:
                    continue

            features = None
            if has_tokens:
                inst_arr = df["instance_id"].to_numpy()
                pooled = _pool_cell_features(
                    out, patch_token_map[i], np.unique(inst_arr)
                )
                features = np.stack([pooled[int(inst)] for inst in inst_arr])

            batch_results.append(
                (df.drop(columns="instance_id", errors="ignore"), features)
            )
        if not batch_results:
            return []

        # Collapse tile-sized frames while the batch is still on the CPU worker.
        # The main thread then accumulates O(batches), rather than O(tiles),
        # frames for the final concatenation.
        frames, feature_chunks = zip(*batch_results)
        batch_frame = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True))
        batch_features = None
        if has_tokens:
            batch_features = np.concatenate(feature_chunks, axis=0)
        return [(batch_frame, batch_features)]

    def _build_checkpoint_manager(self, tissues: gpd.GeoDataFrame) -> CheckpointManager:
        assert self.checkpoint is not None
        model_fp, unverified = fingerprint_model(
            self._raw_model, extra=self._checkpoint_extra_fp or None
        )
        if self._custom_transform:
            unverified.append(
                "Custom `transform` cannot be verified for changes on resume."
            )
        fp = {
            "tiles": fingerprint_tiles(self.wsi, self.tile_key),
            "tissues": fingerprint_shapes(tissues),
            "model": model_fp,
            "size_filter": bool(self.size_filter),
            "nucleus_size": list(self.nucleus_size),
            "extract_features": bool(self.extract_features),
            "overlap_ownership": bool(self.overlap_ownership),
            "class_names": self.class_names,
            "custom_transform": self._custom_transform,
        }
        return CheckpointManager(
            self.checkpoint,
            task="seg.cells",
            fingerprint=fp,
            soft_fingerprint=fingerprint_amp(self.amp, self.autocast_dtype),
            unverified_warnings=unverified,
            mode=self.checkpoint_mode,
            interval=self.checkpoint_interval,
        )

    def _prepare_model(self) -> None:
        if not self._model_prepared:
            self.model.to(self.device)
            self.model = _api.maybe_compile(
                self.model, self._compile, self._compile_kws
            )
            self._model_prepared = True

    def run(
        self,
    ) -> gpd.GeoDataFrame | tuple[gpd.GeoDataFrame, np.ndarray, np.ndarray]:
        tissue_key = self.tile_spec.tissue_name
        tissues = self.wsi[tissue_key]

        ckpt_ctx = (
            self._build_checkpoint_manager(tissues)
            if self.checkpoint is not None
            else nullcontext(None)
        )

        with ckpt_ctx as ckpt:
            empty = gpd.GeoDataFrame(columns=["geometry", "cell_id"])
            if ckpt is not None and ckpt.is_completed:
                final_cells_path = ckpt.dir / "final_cells.parquet"
                if not final_cells_path.exists():
                    if self.extract_features:
                        return empty, np.empty((0, 0)), np.empty((0,), dtype=np.int64)
                    return empty
                cells = gpd.read_parquet(final_cells_path)
                if self.extract_features:
                    feat_path = ckpt.dir / "final_features.npy"
                    ids_path = ckpt.dir / "final_ids.npy"
                    if feat_path.exists() and ids_path.exists():
                        return (
                            cells,
                            np.load(feat_path),
                            np.load(ids_path).astype(np.int64, copy=False),
                        )
                    return (
                        cells,
                        np.empty((len(cells), 0)),
                        cells["cell_id"].to_numpy(dtype=np.int64),
                    )
                return cells

            # Feature chunks track the same globally unique cell_id assigned to
            # polygon rows. In low-memory mode without checkpointing, chunks are
            # backed by an on-disk temp dir; with checkpointing, chunks already
            # live in ckpt.dir/chunks and are attached via append_file().
            feature_store = _CellFeatureStore(
                low_memory=self.extract_features and self.low_memory and ckpt is None
            )
            try:
                return self._run_uncompleted(ckpt, tissues, empty, feature_store)
            finally:
                feature_store.close()

    def _run_uncompleted(
        self,
        ckpt: CheckpointManager | None,
        tissues: gpd.GeoDataFrame,
        empty: gpd.GeoDataFrame,
        feature_store: _CellFeatureStore,
    ) -> gpd.GeoDataFrame | tuple[gpd.GeoDataFrame, np.ndarray, np.ndarray]:
        import torch
        from torch.utils.data import DataLoader

        start_idx = ckpt.next_tile_idx if ckpt is not None else 0
        global_cell_idx = (
            int(ckpt.state.get("next_cell_id", 0)) if ckpt is not None else 0
        )
        chunk_records: list[dict] = (
            list(ckpt.state.get("chunks", [])) if ckpt is not None else []
        )
        chunk_seq = int(ckpt.state.get("chunk_seq", 0)) if ckpt is not None else 0
        class_names = self.class_names
        if ckpt is not None and class_names is None and ckpt.meta.get("class_names"):
            class_names = {int(k): v for k, v in ckpt.meta["class_names"].items()}

        collected_tiles = start_idx
        buf_results: list[gpd.GeoDataFrame] = []
        buf_features: list[np.ndarray] = []
        buf_cell_ids: list[np.ndarray] = []
        buf_feature_bytes = 0

        tile_dataset = self.wsi.ds.tile_images(
            tile_key=self.tile_key, transform=self.transform
        )
        n_tiles = len(tile_dataset)
        if start_idx < n_tiles:
            self._prepare_model()

        sig_ctx = ckpt.guard_signals() if ckpt is not None else nullcontext()
        with sig_ctx, default_pbar(disable=not self.pbar) as progress_bar:
            amp_ctx = _api.autocast(self.device, self.amp, self.autocast_dtype)
            with amp_ctx, torch.inference_mode():
                run_dataset = (
                    resumable_subset(tile_dataset, start_idx)
                    if start_idx < n_tiles
                    else None
                )

                loader_kws = _api.loader_kws(
                    self.device, self.num_workers, self.prefetch_factor
                )
                pin_memory = loader_kws["pin_memory"]
                tile_loader = (
                    DataLoader(
                        run_dataset,
                        batch_size=self.batch_size,
                        shuffle=False,
                        **loader_kws,
                    )
                    if run_dataset is not None
                    else []
                )

                results = []
                _warned_no_tokens = False

                # Inner boundary of a tile. Cells touching it are clipped by the
                # tile edge and dropped (the same cell is captured whole in a
                # neighbouring/overlapping tile). Constant across tiles -> build once
                # and prepare it for fast repeated intersection tests.
                tile_box = (
                    box(0, 0, self.tile_spec.width, self.tile_spec.height)
                    .buffer(-2)
                    .boundary
                )
                prepare(tile_box)
                # Tissue shapes may be user-supplied (e.g. loaded annotations), so
                # repair invalid rings before the union — GEOS raises on them.
                tissue = repair_invalid_geometry(tissues.geometry).union_all()
                prepare(tissue)

                task = progress_bar.add_task(
                    "Processing tiles", total=n_tiles, completed=start_idx
                )

                mutating_collect = False

                def collect(batch_results, batch_n: int):
                    nonlocal \
                        global_cell_idx, \
                        collected_tiles, \
                        buf_feature_bytes, \
                        mutating_collect
                    mutating_collect = True
                    for df, features in batch_results:
                        n = len(df)
                        cell_ids = np.arange(
                            global_cell_idx, global_cell_idx + n, dtype=np.int64
                        )
                        global_cell_idx += n
                        df = df.copy()
                        df["cell_id"] = cell_ids
                        if ckpt is not None:
                            buf_results.append(df)
                            if features is not None:
                                buf_features.append(features)
                                buf_cell_ids.append(cell_ids)
                                buf_feature_bytes += features.nbytes
                        else:
                            if features is not None:
                                feature_store.append(features, cell_ids)
                            results.append(df)
                    collected_tiles += batch_n
                    mutating_collect = False

                def _flush_cell_chunks():
                    nonlocal chunk_seq, buf_feature_bytes
                    if ckpt is None:
                        return
                    if buf_results:
                        chunk_seq += 1
                        chunks_dir = ckpt.dir / "chunks"
                        cells_name = f"cells_{chunk_seq:06d}.parquet"
                        chunk_gdf = gpd.GeoDataFrame(
                            pd.concat(buf_results, ignore_index=True)
                        )
                        _atomic_write_geoparquet(chunks_dir / cells_name, chunk_gdf)
                        feat_name = None
                        ids_name = None
                        if buf_features:
                            feat_name = f"feat_{chunk_seq:06d}.npy"
                            ids_name = f"ids_{chunk_seq:06d}.npy"
                            _atomic_save_npy(
                                chunks_dir / feat_name,
                                np.concatenate(buf_features, axis=0),
                            )
                            _atomic_save_npy(
                                chunks_dir / ids_name,
                                np.concatenate(buf_cell_ids, axis=0),
                            )
                        chunk_records.append(
                            {
                                "cells": cells_name,
                                "features": feat_name,
                                "cell_ids": ids_name,
                            }
                        )
                        buf_results.clear()
                        buf_features.clear()
                        buf_cell_ids.clear()
                        buf_feature_bytes = 0
                    meta = {}
                    if isinstance(class_names, Mapping):
                        meta["class_names"] = {
                            str(k): v for k, v in class_names.items()
                        }
                    ckpt.commit(
                        {
                            "next_tile_idx": collected_tiles,
                            "next_cell_id": global_cell_idx,
                            "chunks": chunk_records,
                            "chunk_seq": chunk_seq,
                            "meta": meta,
                        }
                    )

                executor = (
                    ThreadPoolExecutor(
                        max_workers=self.postprocess_workers,
                        thread_name_prefix="lazyslide-cell-postprocess",
                    )
                    if self.postprocess_workers
                    else None
                )
                pending: deque = deque()
                max_pending = max(1, self.postprocess_workers * 2)

                def _drain_pending():
                    while pending:
                        fut, bsz = pending[0]
                        res = fut.result()
                        collect(res, bsz)
                        pending.popleft()

                try:
                    for chunk in tile_loader:
                        images = chunk["image"]
                        bsz = len(images)
                        xs, ys = np.asarray(chunk["x"]), np.asarray(chunk["y"])
                        images = images.to(self.device, non_blocking=pin_memory)
                        output = self.model.segment(images)

                        instance_map = output.instance_map
                        if instance_map is None:
                            raise ValueError(
                                "Cell segmentation requires instance_map "
                                "but the model returned None. "
                                "This model may only support semantic segmentation."
                            )
                        probability_map = output.probability_map
                        patch_token_map = output.patch_token_map

                        if class_names is None and output.classes is not None:
                            class_names = {
                                i: name for i, name in enumerate(output.classes)
                            }

                        if isinstance(instance_map, torch.Tensor):
                            instance_map = (
                                instance_map.detach().cpu().to(torch.int).numpy()
                            )
                        if isinstance(probability_map, torch.Tensor):
                            probability_map = probability_map.detach().cpu().numpy()
                        if isinstance(patch_token_map, torch.Tensor):
                            patch_token_map = (
                                patch_token_map.detach().cpu().float().numpy()
                            )

                        if (
                            self.extract_features
                            and patch_token_map is None
                            and not _warned_no_tokens
                        ):
                            warnings.warn(
                                "extract_features=True but model does not return "
                                "patch_token_map. Feature extraction will be skipped.",
                                stacklevel=find_stack_level(),
                            )
                            _warned_no_tokens = True

                        args = (
                            instance_map,
                            probability_map,
                            patch_token_map,
                            xs,
                            ys,
                            tile_box,
                            tissue,
                            class_names,
                        )
                        if executor is None:
                            collect(self._postprocess_batch(*args), bsz)
                        else:
                            pending.append(
                                (
                                    executor.submit(self._postprocess_batch, *args),
                                    bsz,
                                )
                            )
                            if len(pending) >= max_pending:
                                fut, done_bsz = pending[0]
                                res = fut.result()
                                collect(res, done_bsz)
                                pending.popleft()
                        progress_bar.update(task, advance=bsz)

                        if ckpt is not None and (
                            ckpt.interrupted_signal is not None
                            or (
                                self.low_memory
                                and buf_feature_bytes >= _DEFAULT_MAX_DIRTY_BYTES
                            )
                            or ckpt.should_flush()
                        ):
                            _drain_pending()
                            _flush_cell_chunks()
                            ckpt.raise_if_interrupted()

                    _drain_pending()
                    if ckpt is not None:
                        _flush_cell_chunks()
                except KeyboardInterrupt:
                    if not mutating_collect:
                        _drain_pending()
                        if ckpt is not None:
                            _flush_cell_chunks()
                    raise
                finally:
                    if executor is not None:
                        executor.shutdown(wait=True, cancel_futures=True)
            progress_bar.refresh()

        if ckpt is not None:
            chunks_dir = ckpt.dir / "chunks"
            results = [
                gpd.read_parquet(chunks_dir / rec["cells"]) for rec in chunk_records
            ]
            if self.extract_features:
                for rec in chunk_records:
                    if rec["features"] is not None and rec["cell_ids"] is not None:
                        ids = np.load(chunks_dir / rec["cell_ids"])
                        feature_store.append_file(chunks_dir / rec["features"], ids)

        # If no results
        if len(results) == 0:
            if ckpt is not None:
                ckpt.mark_completed({"next_tile_idx": n_tiles})
            if self.extract_features:
                return empty, np.empty((0, 0)), np.empty((0,), dtype=np.int64)
            return empty
        # Concatenate all results into a single GeoDataFrame
        cells = gpd.GeoDataFrame(pd.concat(results, ignore_index=True)).reset_index(
            drop=True
        )
        # If all results are empty dataframe
        if len(cells) == 0:
            if ckpt is not None:
                ckpt.mark_completed({"next_tile_idx": n_tiles})
            if self.extract_features:
                return empty, np.empty((0, 0)), np.empty((0,), dtype=np.int64)
            return empty
        if "prob" not in cells:
            cells["prob"] = 1
        # Drop overlapping cells independently within each tissue piece.
        cells = _nms_by_tissue(cells, tissues, "prob")

        if self.extract_features:
            if len(feature_store) == 0:
                if ckpt is not None:
                    _atomic_write_geoparquet(ckpt.dir / "final_cells.parquet", cells)
                    ckpt.mark_completed({"next_tile_idx": n_tiles})
                # extract_features=True but model never returned patch_token_map.
                return (
                    cells,
                    np.empty((len(cells), 0)),
                    cells["cell_id"].to_numpy(dtype=np.int64),
                )
            surviving_ids = cells["cell_id"].to_numpy(dtype=np.int64)
            features, surviving_ids, valid = feature_store.select(surviving_ids)
            if not valid.all():
                # Mixed-output models can produce some cells without token maps.
                cells = cells[valid].reset_index(drop=True)
            if ckpt is not None:
                _atomic_write_geoparquet(ckpt.dir / "final_cells.parquet", cells)
                _atomic_save_npy(ckpt.dir / "final_features.npy", features)
                _atomic_save_npy(ckpt.dir / "final_ids.npy", surviving_ids)
                ckpt.mark_completed({"next_tile_idx": n_tiles})
            return cells, features, surviving_ids

        if ckpt is not None:
            _atomic_write_geoparquet(ckpt.dir / "final_cells.parquet", cells)
            ckpt.mark_completed({"next_tile_idx": n_tiles})
        return cells
