from __future__ import annotations

import re
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import shapely
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale, Sequence, Translation
from wsidata import WSIData

from lazyslide import _api
from lazyslide._checkpoint import (
    CheckpointManager,
    COWBlockAccumulator,
    _atomic_save_npy,
    _fsync_dir,
    advise_dontneed,
    fingerprint_amp,
    fingerprint_model,
    fingerprint_tiles,
    resumable_subset,
)
from lazyslide._const import Key
from lazyslide._utils import default_pbar

if TYPE_CHECKING:
    import torch
    from lazyslide_models import (
        MarkerMapModelProtocol,
        TilePredictionModelProtocol,
        VirtualStainModelProtocol,
    )

_BOUNDS_CHUNK_SIZE = 500_000


def virtual_stain(
    wsi: WSIData,
    model: str
    | VirtualStainModelProtocol
    | MarkerMapModelProtocol
    | TilePredictionModelProtocol = "rosie",
    image_key: str | None = None,
    tile_key: str = Key.tiles,
    device: str | None = None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype = None,
    batch_size: int = 32,
    num_workers: int = 0,
    pbar: bool | None = None,
    *,
    prefetch_factor: int | None = None,
    compile: bool | None = None,
    compile_kws: dict | None = None,
    postprocess: bool = False,
    canvas: Literal["slide", "tiles"] = "slide",
    checkpoint: str | Path | None = None,
    checkpoint_interval: float | None = None,
    checkpoint_mode: Literal["resume", "overwrite"] = "resume",
):
    """
    Translate the :term:`H&E` images to :term:`multiplexed images`.

    A new :term:`multi-channel image` will be created and stored in the :term:`WSIData` object.
    The marker name is recorded in the image channel names.

    What gets produced depends on the kind of model, not on its name:

    - A tile prediction model predicts one value per column for each tile. The
      result is a coarse image with one pixel per tile, holding the predicted
      values as float32. With ``postprocess=True``, ROSIE's output is
      contrast-stretched per channel into uint8 for display instead.
    - A marker map model, such as GigaTIME, predicts a value for every pixel.
      Tiles are stitched into one image, blended where they overlap.
    - A virtual stain model predicts one or more RGB stains for every pixel.
      Each stain is stored as its own RGB image.

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The whole-slide image data to work on.
    model : str or VirtualStainModelProtocol or MarkerMapModelProtocol or TilePredictionModelProtocol, default: "rosie"
        The virtual staining model to use: a model registry key (see
        :ref:`models-section`), or an instance of a virtual stain, marker map or
        tile prediction model.
    image_key : str, default: None
        The key to store the new image. For a virtual stain model this is a
        prefix, and each stain is stored under ``'{image_key}_{stain}'``.
    tile_key : str, default: "tiles"
        The key for the tile table.
    device : str, optional
        Which device to use for inference. If None, the default device is used.
    amp : bool, optional
        Whether to use automatic mixed precision.
    autocast_dtype : torch.dtype, optional
        The dtype for automatic mixed precision.
    batch_size : int, default: 32
        The batch size for inference.
    num_workers : int, default: 0
        The number of workers for data loading.
    pbar : bool, optional
        If the progress bar should be shown. If None, uses ``settings.pbar``.
    prefetch_factor : int, optional
        The number of batches loaded in advance by each worker.
        Only used when :code:`num_workers > 0`.
    compile : bool, optional
        Whether to compile the model with :func:`torch.compile`.
        Compilation is best-effort and is silently skipped for models
        that do not support it.
    compile_kws : dict, optional
        Keyword arguments passed to :func:`torch.compile`.
    postprocess : bool, default: False
        Contrast-stretch ROSIE's output into uint8 for display, like
        ``--postprocess_image`` in the ROSIE codebase: per channel, values up to
        the 90th percentile become 0 and the 99.9th percentile becomes 255.
        Off by default, as upstream: use the raw values for quantitative
        analysis. Only ROSIE has this post-processing. When processing a slide
        in spatial chunks, keep ``postprocess=False`` and normalize globally
        after merging.
    canvas : {"slide", "tiles"}, default: "slide"
        Spatial extent of the allocated output image. ``"slide"`` allocates a
        full-slide canvas; ``"tiles"`` allocates only the bounding box covered
        by ``tile_key`` and attaches a ``Scale`` + ``Translation`` transform so
        the image still aligns in global slide coordinates.
    checkpoint : str or Path, optional
        Directory path for saving and resuming run progress. When provided,
        intermediate outputs are persisted periodically so preempted or
        interrupted runs resume automatically on re-invocation. The directory
        is kept on completion (and backs the returned memmap image until
        ``wsi.write()`` persists it).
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
        The virtual stain image is added to the :bdg-danger:`images` slot
        of the WSIData object under the key ``'{model_name}_prediction'``,
        or one image per stain for a virtual stain model.

    Examples
    --------

    .. code-block:: python

        >>> import lazyslide as zs
        >>> wsi = zs.datasets.sample()
        >>> zs.tl.virtual_stain(wsi)
        >>> wsi.images["rosie_prediction"]

    """
    import torch
    from lazyslide_models import (
        MODEL_REGISTRY,
        DensePredictionModelProtocol,
        MarkerMapModelProtocol,
        TilePredictionModelProtocol,
        VirtualStainModelProtocol,
    )
    from lazyslide_models.style_transfer import ROSIE
    from torch.utils.data import DataLoader

    if canvas not in ("slide", "tiles"):
        raise ValueError(f"canvas must be 'slide' or 'tiles', got {canvas!r}.")

    device = _api.default_value("device", device)
    pbar = _api.default_value("pbar", pbar)
    tile_spec = wsi.tile_spec(tile_key)
    tiles_gdf = wsi.shapes[tile_key]
    if len(tiles_gdf) == 0:
        raise ValueError(f"Tile table '{tile_key}' is empty.")

    # Resolve model name vs model instance
    raw_model = model
    if isinstance(model, str):
        model_name = model
        staining_model = MODEL_REGISTRY[model]()
    else:
        staining_model = model
        model_name = getattr(model, "name", model.__class__.__name__).lower()

    # Dispatch on what the model returns, never on its name. Decided once here;
    # everything below follows from these answers.
    is_stain = isinstance(staining_model, VirtualStainModelProtocol)
    is_marker_map = not is_stain and isinstance(staining_model, MarkerMapModelProtocol)
    dense = is_stain or is_marker_map
    if not dense:
        if isinstance(staining_model, DensePredictionModelProtocol):
            # Dense, but with neither `channel_names` nor `stains` to label it.
            raise TypeError(
                f"{type(staining_model).__name__} is a dense model, but "
                f"virtual_stain can only store a marker map or a virtual stain: "
                f"it needs `channel_names` or `stains` to label the image."
            )
        if not isinstance(staining_model, TilePredictionModelProtocol):
            raise TypeError(
                f"virtual_stain needs a tile prediction, marker map or virtual "
                f"stain model, got {type(staining_model).__name__}."
            )
    if postprocess and not isinstance(staining_model, ROSIE):
        raise ValueError(
            f"postprocess is ROSIE's display contrast stretch; "
            f"{type(staining_model).__name__} has none."
        )

    if dense:
        n_channels = (
            3 * len(staining_model.stains)
            if is_stain
            else len(staining_model.channel_names)
        )

    if image_key is None:
        image_key = f"{model_name}_prediction"

    if is_stain:
        # Checked before inference so a clash costs nothing and writes nothing.
        stain_keys = [_image_key(image_key, stain) for stain in staining_model.stains]
        clashes = sorted({k for k in stain_keys if stain_keys.count(k) > 1})
        if clashes:
            raise ValueError(
                f"Stains {staining_model.stains} give the same image key "
                f"{clashes} once made safe for spatialdata, so one stain would "
                f"overwrite another."
            )

    ckpt_ctx = nullcontext(None)
    if checkpoint is not None:
        model_fp, unverified = fingerprint_model(raw_model, model_name=model_name)
        fp = {
            "tiles": fingerprint_tiles(wsi, tile_key),
            "model": model_fp,
            "dense": dense,
            "is_stain": is_stain,
            "canvas": canvas,
            "postprocess": bool(postprocess),
            "output_mpp": getattr(staining_model, "output_mpp", None)
            if dense
            else None,
            "n_channels": n_channels if dense else None,
        }
        ckpt_ctx = CheckpointManager(
            checkpoint,
            task="virtual_stain",
            fingerprint=fp,
            soft_fingerprint=fingerprint_amp(amp, autocast_dtype),
            unverified_warnings=unverified,
            mode=checkpoint_mode,
            interval=checkpoint_interval,
        )

    with ckpt_ctx as ckpt:
        if ckpt is not None and ckpt.is_completed:
            image, channel_names, scale, origin_yx = _load_completed_checkpoint(
                ckpt, is_stain
            )
        else:
            staining_model.to(device)
            staining_model = _api.maybe_compile(staining_model, compile, compile_kws)

            ds = wsi.ds.tile_images(
                transform=staining_model.get_transform(), tile_key=tile_key
            )
            n_tiles = len(ds)
            start_idx = ckpt.next_tile_idx if ckpt is not None else 0
            run_ds = resumable_subset(ds, start_idx) if start_idx < n_tiles else None
            loader_kws = _api.loader_kws(device, num_workers, prefetch_factor)
            non_blocking = loader_kws["pin_memory"]
            dl = (
                DataLoader(run_ds, batch_size=batch_size, shuffle=False, **loader_kws)
                if run_ds is not None
                else []
            )

            # A dense result (without checkpoint) is a memmap in this directory,
            # and the image stored in `wsi` keeps mapping it after we return.
            # POSIX lets a mapped file be deleted; Windows refuses, so
            # ignore_cleanup_errors prevents aborting virtual_stain there.
            tmpdir_ctx = (
                nullcontext(None)
                if ckpt is not None
                else tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            )
            with tmpdir_ctx as tmpdir:
                sig_ctx = ckpt.guard_signals() if ckpt is not None else nullcontext()
                with sig_ctx, default_pbar(disable=not pbar) as progress_bar:
                    task = progress_bar.add_task(
                        "Creating new stains", total=n_tiles, completed=start_idx
                    )

                    def predictions():
                        amp_ctx = _api.autocast(device, amp, autocast_dtype)
                        with amp_ctx, torch.inference_mode():
                            for batch in dl:
                                image_batch = batch["image"].to(
                                    device, non_blocking=non_blocking
                                )
                                yield batch, staining_model.predict(image_batch)
                                progress_bar.update(task, advance=len(batch["image"]))

                    if dense:
                        image, scale, origin_yx = _stitch_dense(
                            wsi,
                            tile_key,
                            tile_spec,
                            staining_model,
                            predictions(),
                            tmpdir,
                            n_channels,
                            canvas=canvas,
                            ckpt=ckpt,
                            start_idx=start_idx,
                            n_tiles=n_tiles,
                        )
                        channel_names = (
                            None if is_stain else list(staining_model.channel_names)
                        )
                    else:
                        image, channel_names, scale, origin_yx = _render_per_tile(
                            wsi,
                            tile_key,
                            tile_spec,
                            staining_model,
                            predictions(),
                            postprocess,
                            canvas=canvas,
                            ckpt=ckpt,
                            start_idx=start_idx,
                            n_tiles=n_tiles,
                        )
                    progress_bar.refresh()

                transform = _build_transform(scale, origin_yx)
                _store_virtual_stain(
                    wsi,
                    image,
                    image_key,
                    is_stain,
                    stain_keys if is_stain else None,
                    channel_names,
                    transform,
                )
                return

        transform = _build_transform(scale, origin_yx)
        _store_virtual_stain(
            wsi,
            image,
            image_key,
            is_stain,
            stain_keys if is_stain else None,
            channel_names,
            transform,
        )


def _build_transform(scale: tuple[float, float], origin_yx: tuple[float, float]):
    scale_tf = Scale(list(scale), axes=("y", "x"))
    if origin_yx[0] == 0.0 and origin_yx[1] == 0.0:
        return {"global": scale_tf}
    return {
        "global": Sequence(
            [scale_tf, Translation([origin_yx[0], origin_yx[1]], axes=("y", "x"))]
        )
    }


def _store_virtual_stain(
    wsi: WSIData,
    image: np.ndarray,
    image_key: str,
    is_stain: bool,
    stain_keys: list[str] | None,
    channel_names: list[str] | None,
    transform: dict,
) -> None:
    if is_stain:
        assert stain_keys is not None
        # RGB-major: channels 3i to 3i + 2 are stains[i].
        for i, key in enumerate(stain_keys):
            wsi.images[key] = Image2DModel.parse(
                data=image[..., 3 * i : 3 * i + 3].transpose(2, 0, 1),
                dims=["c", "y", "x"],
                c_coords=["r", "g", "b"],
                transformations=transform,
            )
    else:
        wsi.images[image_key] = Image2DModel.parse(
            data=image.transpose(2, 0, 1),
            dims=["c", "y", "x"],
            c_coords=channel_names,
            transformations=transform,
        )


def _load_completed_checkpoint(ckpt: CheckpointManager, is_stain: bool):
    meta = ckpt.meta
    final_path = ckpt.dir / meta["final_file"]
    image = np.load(final_path, mmap_mode="r")
    scale = tuple(meta["scale"])
    origin_yx = tuple(meta["origin_yx"])
    channel_names = None if is_stain else list(meta["channel_names"])
    return image, channel_names, scale, origin_yx


def _tile_bounds_extents(
    wsi: WSIData, tile_key: str
) -> tuple[float, float, float, float]:
    """Compute (minx, miny, maxx, maxy) over ``tile_key`` in bounded RAM."""
    geoms = np.asarray(wsi.shapes[tile_key].geometry)
    minx = np.inf
    miny = np.inf
    maxx = -np.inf
    maxy = -np.inf
    for start in range(0, len(geoms), _BOUNDS_CHUNK_SIZE):
        b = shapely.bounds(geoms[start : start + _BOUNDS_CHUNK_SIZE])
        minx = min(minx, float(b[:, 0].min()))
        miny = min(miny, float(b[:, 1].min()))
        maxx = max(maxx, float(b[:, 2].max()))
        maxy = max(maxy, float(b[:, 3].max()))
    return minx, miny, maxx, maxy


def _tile_grid_extents(
    wsi: WSIData, tile_key: str, tile_spec
) -> tuple[int, int, int, int]:
    """Compute (r_min, r_max, c_min, c_max) from tile origins in bounded RAM."""
    sy, sx = tile_spec.base_stride_height, tile_spec.base_stride_width
    geoms = np.asarray(wsi.shapes[tile_key].geometry)
    r_min = None
    r_max = None
    c_min = None
    c_max = None
    for start in range(0, len(geoms), _BOUNDS_CHUNK_SIZE):
        b = shapely.bounds(geoms[start : start + _BOUNDS_CHUNK_SIZE])
        xs = b[:, 0].astype(np.int64)
        ys = b[:, 1].astype(np.int64)
        rs, cs = ys // sy, xs // sx
        cur_rmin, cur_rmax = int(rs.min()), int(rs.max())
        cur_cmin, cur_cmax = int(cs.min()), int(cs.max())
        r_min = cur_rmin if r_min is None else min(r_min, cur_rmin)
        r_max = cur_rmax if r_max is None else max(r_max, cur_rmax)
        c_min = cur_cmin if c_min is None else min(c_min, cur_cmin)
        c_max = cur_cmax if c_max is None else max(c_max, cur_cmax)
    assert (
        r_min is not None
        and r_max is not None
        and c_min is not None
        and c_max is not None
    )
    return r_min, r_max, c_min, c_max


def _all_tile_grid_indices(
    wsi: WSIData, tile_key: str, tile_spec, r0: int, c0: int
) -> tuple[np.ndarray, np.ndarray]:
    """Derive all tile grid (row, col) indices deterministically from ``tile_key``."""
    sy, sx = tile_spec.base_stride_height, tile_spec.base_stride_width
    geoms = np.asarray(wsi.shapes[tile_key].geometry)
    n = len(geoms)
    rows = np.empty(n, dtype=np.int64)
    cols = np.empty(n, dtype=np.int64)
    for start in range(0, n, _BOUNDS_CHUNK_SIZE):
        end = min(start + _BOUNDS_CHUNK_SIZE, n)
        b = shapely.bounds(geoms[start:end])
        rows[start:end] = b[:, 1].astype(np.int64) // sy - r0
        cols[start:end] = b[:, 0].astype(np.int64) // sx - c0
    return rows, cols


def _tile_grid_index(ys, xs, tile_spec):
    """The pixel each tile maps to, in an image with one pixel per tile.

    Tiles sit exactly one stride apart, so integer division by the stride gives
    every tile a distinct pixel. Scaling by ``(H // stride) / H`` instead, as
    this used to, is slightly less than ``1 / stride``; the rounding error
    builds up across the slide and puts some tiles on the same pixel.
    """
    ys, xs = np.asarray(ys), np.asarray(xs)
    return ys // tile_spec.base_stride_height, xs // tile_spec.base_stride_width


def _render_per_tile(
    wsi,
    tile_key,
    tile_spec,
    model,
    predictions,
    postprocess,
    *,
    canvas: Literal["slide", "tiles"] = "slide",
    ckpt: CheckpointManager | None = None,
    start_idx: int = 0,
    n_tiles: int = 0,
):
    """One pixel per tile, optionally with ROSIE's display stretch."""
    sy, sx = tile_spec.base_stride_height, tile_spec.base_stride_width
    height, width = wsi.properties.shape[:2]

    if canvas == "tiles":
        r0, r_max, c0, c_max = _tile_grid_extents(wsi, tile_key, tile_spec)
        grid = (r_max - r0 + 1, c_max - c0 + 1)
        origin_yx = (float(r0 * sy), float(c0 * sx))
    else:
        r0, c0 = 0, 0
        grid = (-(-height // sy), -(-width // sx))  # ceil division
        origin_yx = (0.0, 0.0)

    raw_path = (ckpt.dir / "raw.npy") if ckpt is not None else None
    image = None
    channel_names = None

    if (
        ckpt is not None
        and start_idx > 0
        and raw_path is not None
        and raw_path.exists()
    ):
        channel_names = list(ckpt.meta["channel_names"])
        image = np.load(raw_path, mmap_mode="r+")

    processed = start_idx
    try:
        for batch, out in predictions:
            if image is None:
                channel_names = list(model.columns or out)
                for name in channel_names:
                    kind = np.asarray(out[name]).dtype.kind
                    if kind not in "biuf":
                        raise TypeError(
                            f"virtual_stain renders per-tile values as an image, so "
                            f"every column must be numeric; column {name!r} has "
                            f"dtype kind {kind!r}."
                        )
                shape = (*grid, len(channel_names))
                if raw_path is not None:
                    image = np.lib.format.open_memmap(
                        raw_path, mode="w+", dtype=np.float32, shape=shape
                    )
                else:
                    image = np.zeros(shape, dtype=np.float32)

            values = np.stack(
                [np.asarray(out[n], dtype=np.float32) for n in channel_names], -1
            )
            r, c = _tile_grid_index(batch["y"], batch["x"], tile_spec)
            image[r - r0, c - c0] = values
            processed += len(batch["y"])

            if ckpt is not None and (
                ckpt.interrupted_signal is not None or ckpt.should_flush()
            ):
                advise_dontneed(image, raw_path)
                ckpt.commit(
                    {
                        "next_tile_idx": processed,
                        "meta": {
                            "channel_names": channel_names,
                            "scale": [sy, sx],
                            "origin_yx": list(origin_yx),
                        },
                    }
                )
                ckpt.raise_if_interrupted()
    except KeyboardInterrupt:
        if ckpt is not None and image is not None and channel_names is not None:
            advise_dontneed(image, raw_path)
            ckpt.commit(
                {
                    "next_tile_idx": processed,
                    "meta": {
                        "channel_names": channel_names,
                        "scale": [sy, sx],
                        "origin_yx": list(origin_yx),
                    },
                }
            )
        raise

    if ckpt is not None and image is not None and channel_names is not None:
        advise_dontneed(image, raw_path)
        ckpt.commit(
            {
                "next_tile_idx": processed,
                "meta": {
                    "channel_names": channel_names,
                    "scale": [sy, sx],
                    "origin_yx": list(origin_yx),
                },
            }
        )

    assert image is not None and channel_names is not None

    if postprocess:
        rows, cols = _all_tile_grid_indices(wsi, tile_key, tile_spec, r0, c0)
        if ckpt is not None:
            # Never mutate raw.npy in-place so a crash mid-postprocess stays resumable.
            out_img = _rosie_postprocess(np.array(image, copy=True), rows, cols)
            final_path = ckpt.dir / "final.npy"
            _atomic_save_npy(final_path, out_img)
            _fsync_dir(ckpt.dir)
            image = np.load(final_path, mmap_mode="r")
            ckpt.mark_completed(
                {
                    "next_tile_idx": n_tiles,
                    "meta": {
                        "channel_names": channel_names,
                        "scale": [sy, sx],
                        "origin_yx": list(origin_yx),
                        "final_file": "final.npy",
                    },
                }
            )
        else:
            image = _rosie_postprocess(image, rows, cols)
    elif ckpt is not None:
        ckpt.mark_completed(
            {
                "next_tile_idx": n_tiles,
                "meta": {
                    "channel_names": channel_names,
                    "scale": [sy, sx],
                    "origin_yx": list(origin_yx),
                    "final_file": "raw.npy",
                },
            }
        )

    return image, channel_names, (sy, sx), origin_yx


def _rosie_postprocess(image, rows, cols):
    """ROSIE's display post-processing, from ``evaluate.py --postprocess_image``.

    Clips each channel to its 90th and 99.9th percentile over the tiles and
    stretches it into uint8, so all but the top decile is background. Upstream
    then box-blurs its per-pixel map; with one pixel per tile, a 3x3 median
    blur stands in. This belongs to ROSIE's output alone: applied to another
    model it would replace the predicted values with a per-slide stretch.
    """
    content = image[rows, cols]
    bg_threshold = np.percentile(content, 90, axis=0)
    max_threshold = np.percentile(content, 99.9, axis=0)
    # As upstream, drop the background cut when nothing lies above it. Never
    # raise it above the maximum, though: a negative maximum is its own
    # background, so that channel stays black instead of wrapping in uint8.
    bg_threshold = np.where(
        max_threshold > bg_threshold, bg_threshold, np.minimum(max_threshold, 0)
    )
    spread = max_threshold - bg_threshold
    # A channel with no spread left stays black instead of dividing by zero.
    spread = np.where(spread > 0, spread, 1)
    content = np.clip(content, bg_threshold, max_threshold)
    image[rows, cols] = (content - bg_threshold) * 255.0 / spread
    image = image.astype(np.uint8)
    for channel in range(image.shape[2]):
        image[:, :, channel] = cv2.medianBlur(image[:, :, channel], 3)
    return image


def _stitch_dense(
    wsi,
    tile_key,
    tile_spec,
    model,
    predictions,
    tmpdir,
    n_channels,
    *,
    canvas: Literal["slide", "tiles"] = "slide",
    ckpt: CheckpointManager | None = None,
    start_idx: int = 0,
    n_tiles: int = 0,
):
    """Stitch per-pixel tile predictions into one image, blending overlaps."""
    height, width = wsi.properties.shape[:2]
    if model.output_mpp is None:
        # The output lands on the input tile's own grid.
        scale = 1 / tile_spec.base_downsample
    else:
        if wsi.properties.mpp is None:
            raise ValueError(
                f"{type(model).__name__} sets output_mpp, which needs the slide's "
                f"mpp, but this slide does not record one."
            )
        scale = wsi.properties.mpp / model.output_mpp

    full_h, full_w = int(height * scale), int(width * scale)
    if canvas == "tiles":
        minx, miny, maxx, maxy = _tile_bounds_extents(wsi, tile_key)
        y0 = max(0, int(miny * scale))
        x0 = max(0, int(minx * scale))
        y1 = min(full_h, max(y0 + 1, int(np.ceil(maxy * scale))))
        x1 = min(full_w, max(x0 + 1, int(np.ceil(maxx * scale))))
        shape = (y1 - y0, x1 - x0)
        origin_yx = (float(y0 / scale), float(x0 / scale))
    else:
        y0, x0 = 0, 0
        shape = (full_h, full_w)
        origin_yx = (0.0, 0.0)

    out_scale = (1 / scale, 1 / scale)
    mask = None

    if ckpt is not None:
        acc = COWBlockAccumulator(
            ckpt.dir / "blocks",
            shape,
            n_channels,
            channels_last=True,
            active_blocks=ckpt.state.get("blocks"),
        )
        processed = start_idx

        def _flush_acc():
            next_seq = int(ckpt.state.get("block_seq", 0)) + 1
            new_active, superseded = acc.flush_dirty(next_seq)
            ckpt.commit(
                {
                    "next_tile_idx": processed,
                    "blocks": new_active,
                    "block_seq": next_seq,
                    "meta": {
                        "scale": list(out_scale),
                        "origin_yx": list(origin_yx),
                        "channel_names": (
                            None
                            if not hasattr(model, "channel_names")
                            else list(model.channel_names)
                        ),
                    },
                }
            )
            acc.commit_dirty(new_active, superseded)

        mutating_batch = False
        try:
            for batch, out in predictions:
                # float() first: numpy has no bfloat16, which autocast may produce.
                out = out.detach().float().cpu().numpy()
                if mask is None:
                    mask = _blend_mask(*out.shape[-2:])
                mutating_batch = True
                for i, tile in enumerate(out):
                    y = int(batch["y"][i] * scale) - y0
                    x = int(batch["x"][i] * scale) - x0
                    weighted = tile.transpose(1, 2, 0) * mask[..., np.newaxis]
                    acc.add_tile(y, x, weighted, mask)
                processed += len(out)
                mutating_batch = False

                if (
                    ckpt.interrupted_signal is not None
                    or acc.needs_memory_flush()
                    or ckpt.should_flush()
                ):
                    _flush_acc()
                    ckpt.raise_if_interrupted()
        except KeyboardInterrupt:
            if not mutating_batch:
                _flush_acc()
            raise

        if acc.has_dirty() or processed != ckpt.next_tile_idx:
            _flush_acc()

        final_path = ckpt.dir / "final.npy"
        image = acc.finalize_to_memmap(final_path)
        ckpt.mark_completed(
            {
                "next_tile_idx": n_tiles,
                "meta": {
                    "scale": list(out_scale),
                    "origin_yx": list(origin_yx),
                    "channel_names": (
                        None
                        if not hasattr(model, "channel_names")
                        else list(model.channel_names)
                    ),
                    "final_file": "final.npy",
                },
            }
        )
        return image, out_scale, origin_yx

    # Non-checkpoint path: both image and weight are memmap-backed, and
    # normalization is done row-chunk by row-chunk to avoid full-slide RAM spikes.
    image = np.memmap(
        f"{tmpdir}/image.npy",
        dtype=np.float32,
        mode="w+",
        shape=(*shape, n_channels),
    )
    weight = np.memmap(
        f"{tmpdir}/weight.npy",
        dtype=np.float32,
        mode="w+",
        shape=shape,
    )

    for batch, out in predictions:
        # float() first: numpy has no bfloat16, which autocast may produce.
        out = out.detach().float().cpu().numpy()
        if mask is None:
            mask = _blend_mask(*out.shape[-2:])
        for i, tile in enumerate(out):
            y = int(batch["y"][i] * scale) - y0
            x = int(batch["x"][i] * scale) - x0
            y_start = max(0, y)
            x_start = max(0, x)
            y2 = min(y + tile.shape[1], shape[0])
            x2 = min(x + tile.shape[2], shape[1])
            if y2 <= y_start or x2 <= x_start:
                continue
            ty0, tx0 = y_start - y, x_start - x
            ty1, tx1 = ty0 + (y2 - y_start), tx0 + (x2 - x_start)
            m = mask[ty0:ty1, tx0:tx1]
            image[y_start:y2, x_start:x2] += (
                tile[:, ty0:ty1, tx0:tx1].transpose(1, 2, 0) * m[..., None]
            )
            weight[y_start:y2, x_start:x2] += m

    row_chunk = 256
    for r_start in range(0, shape[0], row_chunk):
        r_end = min(r_start + row_chunk, shape[0])
        w_chunk = weight[r_start:r_end]
        covered = w_chunk > 0
        if covered.any():
            img_chunk = image[r_start:r_end]
            img_chunk[covered] /= w_chunk[covered, np.newaxis]
            image[r_start:r_end] = img_chunk

    return image, out_scale, origin_yx


def _blend_mask(height, width):
    """Weights that fall off linearly towards the tile edges, for blending."""
    mask = np.ones((height, width), dtype=np.float32)
    ramp_size = int(min(height, width) * 0.1)
    if ramp_size > 0:
        ramp = np.linspace(0.1, 1, ramp_size)
        mask[:ramp_size, :] *= ramp[:, np.newaxis]
        mask[-ramp_size:, :] *= ramp[::-1, np.newaxis]
        mask[:, :ramp_size] *= ramp[np.newaxis, :]
        mask[:, -ramp_size:] *= ramp[np.newaxis, ::-1]
    return mask


def _image_key(prefix, stain):
    """A spatialdata-safe element name; it rejects spaces such as in 'HER2 IHC'."""
    return f"{prefix}_{re.sub(r'[^0-9A-Za-z_.-]+', '_', stain)}"
