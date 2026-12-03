from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
from shapely import box
from wsidata import TileSpec, WSIData
from wsidata.io import add_features

from lazyslide import _api
from lazyslide._checkpoint import (
    CheckpointManager,
    advise_dontneed,
    fingerprint_amp,
    fingerprint_model,
    fingerprint_tiles,
    resumable_subset,
    validate_checkpoint_loader_kwargs,
)
from lazyslide._const import Key
from lazyslide._utils import default_pbar, deprecated_alias, find_stack_level
from lazyslide.preprocess._tiles import _add_tiles

if TYPE_CHECKING:
    import torch
    from lazyslide_models import DenseTokens, ImageModelProtocol


def load_models(model_name: str, dense=False, model_path=None, token=None, **kwargs):
    """Load a model with timm or torch.hub.load"""
    from lazyslide_models import MODEL_REGISTRY

    if model_name in MODEL_REGISTRY:
        model = MODEL_REGISTRY[model_name](model_path=model_path, token=token, **kwargs)
    else:
        from lazyslide_models import TimmModel, TimmViTModel

        if dense:
            model = TimmViTModel(model_name, token=token, **kwargs)
        else:
            model = TimmModel(model_name, token=token, **kwargs)

    return model, model_name


def to_numpy(t):
    if isinstance(t, np.ndarray):
        return t
    import torch

    if t.dtype == torch.bfloat16:
        return t.detach().float().cpu().numpy()
    return t.detach().cpu().numpy()


DEFAULT_POOL_MODE = {
    "h0-mini": "cls_patch_mean",
    "h-optimus-0": "cls_patch_mean",
    "h-optimus-1": "cls_patch_mean",
    "midnight": "cls_patch_mean",
    "virchow": "cls_patch_mean",
    "virchow2": "cls_patch_mean",
    "gigapath": "cls",
    "uni": "cls",
    "uni2": "cls",
}


# TODO: Add color normalization
def feature_extraction(
    wsi: WSIData,
    model: str | Callable | ImageModelProtocol = None,
    *,
    model_path: str | Path | None = None,
    model_name: str | None = None,
    jit: bool = False,
    token: str | None = None,
    load_kws: dict | None = None,
    transform: Callable | None = None,
    # For inference
    device: str | None = None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype | None = None,
    compile: bool | None = None,
    compile_kws: dict | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    pbar: bool | None = None,
    # For input
    tile_key: str = Key.tiles,
    dense: bool = False,
    pool_mode: Literal["cls", "cls_patch_mean"] | None = None,
    # For results
    key_added: str | None = None,
    return_features: bool = False,
    # For checkpointing
    checkpoint: str | Path | None = None,
    checkpoint_interval: float | None = None,
    checkpoint_mode: Literal["resume", "overwrite"] = "resume",
    **kwargs,
):
    """
    Extract :term:`features` from :term:`WSI` :term:`tiles <tile>` using a pre-trained :term:`vision models <vision model>`.

    To list all timm models:

    .. code-block:: python

        >>> import timm
        >>> timm.list_models(pretrained=True)

    To list all lazyslide built-in models:

    .. code-block:: python

        >>> from lazyslide_models import list_models
        >>> list_models()

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The whole-slide image object.
    model : str, callable, or ImageModelProtocol
        The model used for image :term:`feature extraction`.
        A list of built-in :term:`foundation models <foundation model>` can be found in :ref:`models-section`.
        Other models can be loaded from :term:`Hugging Face`, but only models with feature extraction head implemented.
    model_path : str or Path
        The path to the model file. Either model or model_path must be provided.
        If you don't have internet access, you can download the model file and load it from the local path.
        You can also load custom models from local files.
    model_name : str, optional
        If you provide your own model, you can specify the model name for the key_added.
        Or you can override the model name by providing a new model name.
    jit : bool, default: False
        Whether the model is a JIT model. If True, use torch.jit.load to load the model.
    token : str, optional
        The token for downloading the model from Hugging Face Hub for foundation models.
    load_kws : dict, optional
        Options to pass to the model creation function.
    transform : callable, optional
        The :term:`transform function` for the input image.
        If not provided, a default ImageNet transform function will be used.
    device : str, optional
        The device to use for inference. If not provided, the device will be automatically selected.
    amp : bool, optional
        Whether to use automatic mixed precision.
    autocast_dtype : torch.dtype, optional
        The dtype for automatic mixed precision.
    compile : bool, optional
        Whether to compile the model with :func:`torch.compile`.
        Compilation is best-effort and is silently skipped for models
        that do not support it.
    compile_kws : dict, optional
        Keyword arguments passed to :func:`torch.compile`.
    batch_size : int, default: 32
        The batch size for inference.
    num_workers : int, default: 0
        The number of workers for data loading.
    prefetch_factor : int, optional
        The number of batches loaded in advance by each worker.
        Only used when :code:`num_workers > 0`.
    pbar : bool, optional
        Whether to show progress bar.
    tile_key : str, default: 'tiles'
        The key of the tiles dataframe in the spatial data object.
    dense : bool, default: False
        Whether to extract dense features for ViT models.
    pool_mode : {'cls', 'cls_patch_mean'}, optional
        The pooling mode for dense features. Only works for ViT models,
        'cls' uses only CLS tokens, 'cls_patch_mean' uses CLS + mean patch tokens.
        If None, the models before v0.11.0 will keep it's old behavior.
    key_added : str, optional
        The key to store the extracted features.
    return_features : bool, default: False
        Whether to return the extracted features.
        If `dense=True`, will return a (features, dense_features)
    checkpoint : str or Path, optional
        Directory path for saving and resuming run progress. When provided,
        extracted features are flushed periodically to disk so interrupted runs
        resume automatically.
    checkpoint_interval : float, optional
        Minimum interval in seconds between checkpoint flushes. If None, uses
        ``settings.checkpoint_interval``. Set to ``0`` to flush every batch.
    checkpoint_mode : {"resume", "overwrite"}, default: "resume"
        How to handle an existing checkpoint at ``checkpoint``. ``"resume"``
        validates compatibility and continues from the last committed tile;
        ``"overwrite"`` discards previous checkpoint artifacts and starts fresh.

    Returns
    -------
    :class:`numpy.ndarray` or None
        If return_features is True, return the extracted features.

    .. note::
        The feature matrix will be added to :code:`{model_name}_{tile_key}`
        in :bdg-danger:`tables` slot of :term:`WSIData` object.

    Examples
    --------

    .. code-block:: python

        >>> import lazyslide as zs
        >>> wsi = zs.datasets.sample()
        >>> zs.pp.find_tissues(wsi)
        >>> zs.pp.tile_tissues(wsi, 256, mpp=0.5)
        >>> zs.tl.feature_extraction(wsi, "resnet50")
        >>> wsi.fetch.features_anndata("resnet50")

    """

    import torch
    from lazyslide_models import (
        ImageModelProtocol,
        ImageTextModelProtocol,
        ModelBaseProtocol,
        ViTModelProtocol,
    )
    from torch.utils.data import DataLoader

    device = _api.default_value("device", device)
    pbar = _api.default_value("pbar", pbar)

    if checkpoint is not None:
        validate_checkpoint_loader_kwargs(kwargs)

    load_kws = {} if load_kws is None else load_kws

    raw_model = model
    custom_transform = transform is not None
    # The model's own name picks its pooling default; `model_name` only names the
    # output, so renaming a model doesn't change how its features are pooled
    own_name = None
    if model is not None:
        if isinstance(model, str):
            model, own_name = load_models(
                dense=dense,
                model_name=model,
                model_path=model_path,
                token=token,
                **load_kws,
            )
            if model_name is None:
                model_name = own_name
        elif isinstance(model, ImageModelProtocol):
            own_name = model.name
            if model_name is None:
                model_name = own_name
        elif isinstance(model, Callable):
            # Callable models are used as given; nothing to derive here.
            pass
        else:
            raise ValueError("Model must be a model name or a model object.")
    else:
        if model_path is None:
            raise ValueError("Either model or model_path must be provided.")
        model_path = Path(model_path)
        if model_path.exists():
            load_kws.setdefault("weights_only", False)
            load_func = torch.load if not jit else torch.jit.load
            model = load_func(model_path, **load_kws)
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")
    # Deal with key_added
    if key_added is None:
        if model_name is not None:
            key_added = model_name
        elif isinstance(model, ImageModelProtocol):
            key_added = model.name
        elif hasattr(model, "__name__"):
            # A function: name it after itself, not "function"
            key_added = model.__name__
        else:
            key_added = model.__class__.__name__
        key_added = Key.feature(key_added, tile_key)

    n_tiles = len(wsi.shapes[tile_key])

    # Setup dense features tiles
    if dense:
        if isinstance(model, ImageTextModelProtocol):
            warnings.warn(
                "If you want to extract dense features for Multimodal models, do not set dense=True."
                "As the vision token in dense mode maybe fit for text-image query.",
                stacklevel=find_stack_level(),
            )
        if not isinstance(model, ViTModelProtocol):
            raise NotImplementedError(
                "Dense features are only supported for ViT models."
            )
        if n_tiles == 0:
            raise ValueError(f"Empty dataframe in the specified tile_key='{tile_key}'.")
        if pool_mode is None:
            pool_mode = DEFAULT_POOL_MODE.get(own_name, "cls")
        if pool_mode not in ["cls", "cls_patch_mean"]:
            raise ValueError(f"Invalid pool_mode: {pool_mode}")

    ckpt_ctx = nullcontext(None)
    if checkpoint is not None:
        model_fp, unverified = fingerprint_model(
            raw_model if raw_model is not None else model,
            model_name=model_name,
            model_path=model_path,
            extra={"jit": jit, "load_kws": load_kws},
        )
        if custom_transform:
            unverified.append(
                "Custom `transform` cannot be verified for changes on resume."
            )
        fp = {
            "tiles": fingerprint_tiles(wsi, tile_key),
            "model": model_fp,
            "dense": bool(dense),
            "pool_mode": pool_mode if dense else None,
            "custom_transform": custom_transform,
        }
        ckpt_ctx = CheckpointManager(
            checkpoint,
            task="feature_extraction",
            fingerprint=fp,
            soft_fingerprint=fingerprint_amp(amp, autocast_dtype),
            unverified_warnings=unverified,
            mode=checkpoint_mode,
            interval=checkpoint_interval,
        )

    with ckpt_ctx as ckpt:
        if ckpt is not None and ckpt.is_completed:
            feat_file = ckpt.dir / "features.npy"
            features = (
                np.array(np.load(feat_file, mmap_mode="r"))
                if feat_file.exists()
                else np.empty((0, 0), dtype=np.float32)
            )
            dense_features = (
                np.array(np.load(ckpt.dir / "dense_features.npy", mmap_mode="r"))
                if dense
                else None
            )
        else:
            start_idx = ckpt.next_tile_idx if ckpt is not None else 0
            if start_idx < n_tiles:
                with suppress(Exception):
                    model.to(device)
                model = _api.maybe_compile(model, compile, compile_kws)
                if transform is None and isinstance(model, ModelBaseProtocol):
                    transform = model.get_transform()
            feat_path = (ckpt.dir / "features.npy") if ckpt is not None else None
            dense_path = (
                (ckpt.dir / "dense_features.npy")
                if (ckpt is not None and dense)
                else None
            )

            feat_arr = None
            dense_arr = None
            n_patches = None
            if (
                ckpt is not None
                and start_idx > 0
                and feat_path is not None
                and feat_path.exists()
            ):
                feat_arr = np.load(feat_path, mmap_mode="r+")
                if dense and dense_path is not None and dense_path.exists():
                    dense_arr = np.load(dense_path, mmap_mode="r+")
                    n_patches = int(ckpt.meta["n_patches"])

            sig_ctx = ckpt.guard_signals() if ckpt is not None else nullcontext()
            with sig_ctx, default_pbar(disable=not pbar) as progress_bar:
                task = progress_bar.add_task(
                    "Extracting features", total=n_tiles, completed=start_idx
                )
                dataset = wsi.ds.tile_images(tile_key=tile_key, transform=transform)
                run_dataset = (
                    resumable_subset(dataset, start_idx)
                    if start_idx < n_tiles
                    else None
                )
                # User-supplied kwargs win over our defaults
                loader_kws = {
                    **_api.loader_kws(device, num_workers, prefetch_factor),
                    **kwargs,
                }
                if ckpt is not None:
                    loader_kws["shuffle"] = False
                non_blocking = loader_kws.get("pin_memory", False)
                loader = (
                    DataLoader(run_dataset, batch_size=batch_size, **loader_kws)
                    if run_dataset is not None
                    else []
                )
                # Extract features
                dense_features_list = []
                features_list = []
                processed = start_idx
                amp_ctx = _api.autocast(device, amp, autocast_dtype)
                try:
                    with amp_ctx, torch.inference_mode():
                        for batch in loader:
                            image = batch["image"].to(device, non_blocking=non_blocking)
                            bsz = len(image)
                            dense_np = None
                            if dense and isinstance(model, ViTModelProtocol):
                                dense_tokens: DenseTokens = model.encode_image_dense(
                                    image
                                )
                                patch_mean = dense_tokens.patch_tokens.mean(1)
                                cur_n_patches = int(dense_tokens.patch_tokens.shape[1])
                                # Keep (batch_size, n_patches, embed_dim) — flatten per-tile later to preserve order
                                dense_feature = dense_tokens.patch_tokens.reshape(
                                    -1, dense_tokens.patch_tokens.shape[-1]
                                )
                                if pool_mode == "cls":
                                    output = dense_tokens.cls_token
                                elif pool_mode == "cls_patch_mean":
                                    output = torch.cat(
                                        [dense_tokens.cls_token, patch_mean], dim=-1
                                    )
                                else:
                                    raise ValueError(f"Invalid pool_mode: {pool_mode}")
                                dense_np = to_numpy(dense_feature)
                            elif isinstance(model, ImageModelProtocol):
                                output = model.encode_image(image)
                            elif callable(model):
                                output = model(image)
                            else:
                                raise TypeError(
                                    f"Model {type(model)} is not callable and does not have encode_image method."
                                )
                            out_np = to_numpy(output)

                            if ckpt is not None:
                                out_f32 = np.asarray(out_np, dtype=np.float32)
                                if feat_arr is None:
                                    assert feat_path is not None
                                    feat_arr = np.lib.format.open_memmap(
                                        feat_path,
                                        mode="w+",
                                        dtype=np.float32,
                                        shape=(n_tiles, out_f32.shape[1]),
                                    )
                                feat_arr[processed : processed + bsz] = out_f32
                                if dense and dense_np is not None:
                                    dense_f32 = np.asarray(dense_np, dtype=np.float32)
                                    if dense_arr is None:
                                        assert dense_path is not None
                                        n_patches = cur_n_patches
                                        dense_arr = np.lib.format.open_memmap(
                                            dense_path,
                                            mode="w+",
                                            dtype=np.float32,
                                            shape=(
                                                n_tiles * n_patches,
                                                dense_f32.shape[1],
                                            ),
                                        )
                                    assert n_patches is not None
                                    dense_arr[
                                        processed * n_patches : (processed + bsz)
                                        * n_patches
                                    ] = dense_f32
                                processed += bsz
                                if (
                                    ckpt.interrupted_signal is not None
                                    or ckpt.should_flush()
                                ):
                                    advise_dontneed(feat_arr, feat_path)
                                    if dense_arr is not None:
                                        advise_dontneed(dense_arr, dense_path)
                                    meta = {}
                                    if n_patches is not None:
                                        meta["n_patches"] = n_patches
                                    ckpt.commit(
                                        {"next_tile_idx": processed, "meta": meta}
                                    )
                                    ckpt.raise_if_interrupted()
                            else:
                                features_list.append(out_np)
                                if dense and dense_np is not None:
                                    dense_features_list.append(dense_np)
                                processed += bsz

                            progress_bar.update(task, advance=bsz)
                            del batch  # Free up memory
                except KeyboardInterrupt:
                    if ckpt is not None and feat_arr is not None:
                        advise_dontneed(feat_arr, feat_path)
                        if dense_arr is not None:
                            advise_dontneed(dense_arr, dense_path)
                        meta = {}
                        if n_patches is not None:
                            meta["n_patches"] = n_patches
                        ckpt.commit({"next_tile_idx": processed, "meta": meta})
                    raise
                # The progress bar may not reach 100% if exit too early
                # Force update
                progress_bar.refresh()

            if ckpt is not None:
                if feat_arr is not None:
                    advise_dontneed(feat_arr, feat_path)
                if dense_arr is not None:
                    advise_dontneed(dense_arr, dense_path)
                meta = {}
                if n_patches is not None:
                    meta["n_patches"] = n_patches
                ckpt.mark_completed({"next_tile_idx": n_tiles, "meta": meta})
                features = (
                    np.array(feat_arr)
                    if feat_arr is not None
                    else np.empty((0, 0), dtype=np.float32)
                )
                dense_features = np.array(dense_arr) if dense_arr is not None else None
            else:
                features = np.vstack(features_list)
                dense_features = np.vstack(dense_features_list) if dense else None

    add_features(wsi, key=key_added, tile_key=tile_key, features=features)
    if dense:
        token_tiles, token_tiles_spec = subdivide_tiles(wsi, model.grid_size, tile_key)
        _add_tiles(wsi, token_tiles, token_tiles_spec, key_added=f"{tile_key}_dense")
        add_features(
            wsi,
            key=f"{key_added}_dense",
            tile_key=f"{tile_key}_dense",
            features=dense_features,
        )
    if return_features:
        if dense:
            return features, dense_features
        return features
    return None


def feature_aggregation(
    wsi: WSIData,
    feature_key: str,
    layer_key: str | None = None,
    encoder: str = "mean",
    tile_key: str = Key.tiles,
    agg_by: str | Sequence[str] | None = None,
    agg_key: str | None = None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype | None = None,
    device: str | None = None,
    *,
    compile: bool | None = None,
    compile_kws: dict | None = None,
    by: str | Sequence[str] | None = None,
):
    """
    Aggregate :term:`features` by groups.

    The :term:`feature aggregation` is done by applying an encoder to a group of features to acquire
    a 1d representation of the group. Notice that the final shape of the aggregated
    features might not be the same as the original features.

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The whole-slide image object.
    feature_key : str
        The key to indicate which feature to aggregate.
    layer_key : str, optional
        The key of the layer in the feature table.
    encoder : str, default: 'mean'
        How to aggregate the tile features:

        - A numpy reduction: 'mean', 'median', 'sum', 'std', 'var', ...
        - A slide encoder registry key (see :ref:`models-section`), e.g. 'prism',
          'titan' or 'madeleine'; 'chief' and 'gigapath' are short for their
          slide encoders. The features must come from the encoder's paired tile
          encoder (``vision_encoder`` on its model card, e.g. 'virchow' for
          'prism'), at the tile size and mpp that encoder expects.
    tile_key : str, default: 'tiles'
        The key of the tiles dataframe in the spatial data object.
    agg_by : str or list of str, default: None
        The level to aggregate the features.

        - By default will aggregate the features from all tiles in the slide.
        - Column name in tile dataframe: Aggregate the features by specific column.
          For example, to aggregate by tissue pieces, set agg_by='tissue_id'.
    agg_key : str, optional
        The key to store the aggregated features. If not provided, the key will be
        'agg_{agg_by}', or 'agg_slide' when aggregating the whole slide.
    amp : bool, optional
        Whether to use automatic mixed precision. Only used by model-based encoders.
    autocast_dtype : torch.dtype, optional
        The dtype for automatic mixed precision.
    device : str, optional
        The device to use for inference. If not provided, the device will be automatically selected.
    compile : bool, optional
        Whether to compile the encoder with :func:`torch.compile`.
        Compilation is best-effort and is silently skipped for models
        that do not support it. Only used by model-based encoders.
    compile_kws : dict, optional
        Keyword arguments passed to :func:`torch.compile`.
    by : str or list of str, optional
        .. deprecated:: 0.13.0
            Use ``agg_by`` instead; ``by`` will be removed in 0.14.0.

    Returns
    -------
    None

    .. note::

        The aggregation features and operation will be recorded in the :bdg-warning:`uns` slot of features AnnData.
        The aggregated features will only be added to the :bdg-warning:`varm` slot if
        their shape is the same as the original features.

    Examples
    --------
    .. code-block:: python

        >>> import lazyslide as zs
        >>> wsi = zs.datasets.sample(with_data=False)
        >>> zs.pp.find_tissues(wsi)
        >>> zs.pp.tile_tissues(wsi, 256, mpp=0.5)
        >>> zs.tl.feature_extraction(wsi, "resnet50")
        >>> zs.tl.feature_aggregation(wsi, feature_key="resnet50", agg_by="tissue_id")
        >>> wsi.tables['resnet50_tiles'].uns['agg_ops']['agg_tissue_id']

    """
    agg_by = deprecated_alias("by", by, "agg_by", agg_by)
    device = _api.default_value("device", device)

    tiles_table = wsi.shapes[tile_key]
    tile_spec = wsi.tile_spec(tile_key)
    coords = tiles_table.bounds[["minx", "miny"]]
    feature_key = wsi._check_feature_key(feature_key, tile_key)
    if layer_key is None:
        features = wsi.tables[feature_key].X
    else:
        features = wsi.tables[feature_key].layers[layer_key]

    agg_info = {"encoder": encoder, "tile_key": tile_key}

    if agg_by is None:
        if agg_key is None:
            agg_key = "agg_slide"
        slide_reprs = _encode_slide(
            features,
            encoder,
            coords,
            device=device,
            amp=amp,
            autocast_dtype=autocast_dtype,
            compile=compile,
            compile_kws=compile_kws,
            tile_spec=tile_spec,
        )
        agg_fs = slide_reprs["features"]
        for k, v in slide_reprs.items():
            if k != "features":
                agg_info[k] = v
    else:
        if isinstance(agg_by, str):
            agg_by = [agg_by]
        if agg_key is None:
            agg_key = f"agg_{'_'.join(agg_by)}"
        agg_fs = []
        agg_latents = []
        agg_annos = []
        for annos, x in tiles_table.groupby(agg_by):
            slide_reprs = _encode_slide(
                features[x.index],
                encoder,
                coords.loc[x.index],
                device=device,
                amp=amp,
                autocast_dtype=autocast_dtype,
                compile=compile,
                compile_kws=compile_kws,
                tile_spec=tile_spec,
            )
            agg_fs.append(slide_reprs["features"])
            if "latents" in slide_reprs:
                agg_latents.append(slide_reprs["latents"])
            agg_annos.append(list(annos))
        agg_fs = np.vstack(agg_fs)

        agg_info["keys"] = agg_by
        agg_info["values"] = agg_annos
        if len(agg_latents) > 0:
            agg_latents = np.vstack(agg_latents)
            agg_info["latents"] = agg_latents

    # The aggregated features should have the same number of columns as the original features
    # Otherwise, we have to write it to uns
    feature_table = wsi.tables[feature_key]
    agg_info["features"] = agg_fs
    if agg_fs.shape[1] == features.shape[1]:
        # Add the aggregated features to varm slot of the feature table
        feature_table.varm[agg_key] = agg_fs.T

    # Add the aggregation operation to the uns slot
    agg_ops = feature_table.uns.get("agg_ops", {})
    agg_ops[agg_key] = agg_info
    feature_table.uns["agg_ops"] = agg_ops


def _encode_slide(
    features,
    encoder,
    coords=None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype | None = None,
    compile: bool | None = None,
    compile_kws: dict | None = None,
    device=None,
    tile_spec=None,
):
    """
    Encode slide features using various methods.

    Parameters
    ----------
    features : numpy.ndarray
        Feature matrix with shape (n_tiles, n_features)
    encoder : str
        Encoding method to use
    coords : pandas.DataFrame, optional
        Tile coordinates with columns 'minx' and 'miny'
    device : str, optional
        Device to use for PyTorch operations
    tile_spec : object, optional
        Tile specification object with base_stride_width attribute

    Returns
    -------
    dict
        Dictionary with 'features' key containing the encoded features
        and optionally other keys like 'latents'
    """
    import torch
    from lazyslide_models import MODEL_REGISTRY, list_models
    from lazyslide_models.multimodal import Titan
    from lazyslide_models.vision import Moozy

    result_dict = {"features": None}

    # Simple statistical aggregation methods
    # Model-based encoding methods
    slide_encoders = set(list_models("slide_encoder"))
    slide_encoders.update(("chief", "gigapath"))
    if encoder in slide_encoders:
        # Convert features and coordinates to PyTorch tensors
        fs = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
        cs = torch.tensor(coords.values, dtype=torch.long).unsqueeze(0).to(device)
        amp_ctx = _api.autocast(device, amp, autocast_dtype)
        with amp_ctx, torch.inference_mode():
            if encoder in {"chief", "chief-slide-encoder"}:
                key = "chief-slide-encoder"
            elif encoder in {"gigapath", "gigapath-slide-encoder"}:
                key = "gigapath-slide-encoder"
            else:
                key = encoder
            model_cls = MODEL_REGISTRY[key]
            # TITAN grids the tiles by their level-0 spacing and MOOZY measures
            # ALiBi distances in it. With overlapping tiles that is the stride,
            # not the tile width. Both take one spacing for x and y.
            kws = {}
            if tile_spec is not None and issubclass(model_cls, (Titan, Moozy)):
                stride = tile_spec.base_stride_width
                if tile_spec.base_stride_height != stride:
                    raise ValueError(
                        f"{model_cls.__name__} takes one tile spacing for both "
                        f"axes, but the level-0 stride is {stride} x "
                        f"{tile_spec.base_stride_height} px. Tile with equal x "
                        f"and y strides."
                    )
                if issubclass(model_cls, Titan):
                    kws["base_tile_size"] = stride
                else:
                    kws["patch_sizes"] = stride
            model = model_cls()
            model.to(device)
            model = _api.maybe_compile(model, compile, compile_kws)
            slide_reprs = model.encode_slide(fs, cs, **kws)
            agg_features = slide_reprs["embeddings"]
            if isinstance(agg_features, torch.Tensor):
                agg_features = agg_features.detach().cpu().numpy()
            if "latents" in slide_reprs:
                latents = slide_reprs["latents"]
                if isinstance(latents, torch.Tensor):
                    latents = latents.detach().cpu().numpy()
                result_dict["latents"] = latents

    # Unknown encoder
    else:
        func = getattr(np, encoder, None)
        if callable(func):
            # Use numpy function for aggregation
            agg_features = func(features, axis=0)
        else:
            raise ValueError(f"Unknown slide encoding method: {encoder}")

    # Ensure the features have the right shape (batch, features)
    if agg_features.ndim == 1:
        agg_features = agg_features.reshape(1, -1)
    if isinstance(agg_features, torch.Tensor):
        agg_features = agg_features.detach().cpu().numpy()

    result_dict["features"] = agg_features
    return result_dict


def subdivide_tiles(
    wsi: WSIData,
    subdivisions: int | tuple[int, int],
    tile_key: str = Key.tiles,
) -> tuple[gpd.GeoDataFrame, TileSpec]:
    """
    Subdivide tiles into smaller tiles.

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The whole-slide image object.
    subdivisions : int or tuple of int
        The number of subdivisions in each dimension.
        If int, the same number of subdivisions will be used for both width and height.
        If tuple, (nw, nh) subdivisions will be used.
    tile_key : str, default: 'tiles'
        The key of the tiles dataframe in the spatial data object.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, TileSpec]
        A tuple containing the subdivided tiles as a GeoDataFrame and the
        corresponding TileSpec for the generated sub-tiles.

    """
    if isinstance(subdivisions, int):
        nw = nh = subdivisions
    else:
        nw, nh = subdivisions

    tiles_table = wsi.shapes[tile_key]
    tile_spec = wsi.tile_spec(tile_key)

    # Use the actual geometry bounds to get base-level coordinate dimensions.
    # tile_spec.width/height are in pixel space at the requested mpp, which may
    # differ from the slide base coordinate space when the tile is downsampled.
    if len(tiles_table) == 0:
        raise ValueError(f"Empty dataframe in the specified tile_key='{tile_key}'.")
    sample_bounds = tiles_table.iloc[0].geometry.bounds  # (minx, miny, maxx, maxy)
    base_tile_w = sample_bounds[2] - sample_bounds[0]
    base_tile_h = sample_bounds[3] - sample_bounds[1]
    new_width = base_tile_w / nw
    new_height = base_tile_h / nh

    new_tiles = []
    original_tile_ids = []
    original_tissue_ids = []
    has_tile_id = "tile_id" in tiles_table.columns
    has_tissue_id = "tissue_id" in tiles_table.columns

    for idx, row in tiles_table.iterrows():
        bounds = row.geometry.bounds  # (minx, miny, maxx, maxy)
        minx, miny, _maxx, _maxy = bounds

        tile_id = row["tile_id"] if has_tile_id else idx
        tissue_id = row["tissue_id"] if has_tissue_id else None

        # Loop order must match timm's patch token order.
        # timm flattens (B, embed, grid_H, grid_W) as flatten(2).transpose(1,2),
        # giving token index k = row * grid_W + col, where row is the y-direction
        # (outer) and col is the x-direction (inner).
        # So j (y) must be the outer loop and i (x) the inner loop.
        for j in range(nh):
            for i in range(nw):
                sub_minx = minx + i * new_width
                sub_miny = miny + j * new_height
                sub_maxx = sub_minx + new_width
                sub_maxy = sub_miny + new_height

                new_tiles.append(box(sub_minx, sub_miny, sub_maxx, sub_maxy))
                if has_tile_id:
                    original_tile_ids.append(tile_id)
                if has_tissue_id:
                    original_tissue_ids.append(tissue_id)

    gdf_data = {
        "tile_id": np.arange(len(new_tiles)),
    }
    if has_tile_id:
        gdf_data["original_tile_id"] = original_tile_ids
    if has_tissue_id:
        gdf_data["tissue_id"] = original_tissue_ids

    new_tiles_gdf = gpd.GeoDataFrame(
        gdf_data,
        geometry=new_tiles,
    )
    column_order = ["tile_id"]
    if has_tile_id:
        column_order.append("original_tile_id")
    if has_tissue_id:
        column_order.append("tissue_id")
    column_order.append("geometry")
    new_tiles_gdf = new_tiles_gdf[column_order]

    # tile_px should be the sub-tile pixel size, not the full parent tile size.
    sub_tile_w = int(tile_spec.width // nw)
    sub_tile_h = int(tile_spec.height // nh)
    new_tile_spec = TileSpec.from_wsidata(
        wsi,
        tile_px=(sub_tile_w, sub_tile_h),
        stride_px=(sub_tile_w, sub_tile_h),
        mpp=tile_spec.mpp,
        tissue_name=tile_spec.tissue_name,
    )

    return new_tiles_gdf, new_tile_spec
