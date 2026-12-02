from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd
from wsidata import WSIData
from wsidata.io import update_shapes_data

from lazyslide import _api
from lazyslide._checkpoint import (
    CheckpointManager,
    _atomic_write_parquet,
    fingerprint_amp,
    fingerprint_model,
    fingerprint_tiles,
    resumable_subset,
)
from lazyslide._const import Key
from lazyslide._utils import default_pbar

if TYPE_CHECKING:
    import torch
    from lazyslide_models import TilePredictionModelProtocol


def _write_parquet_chunk(chunks_dir: Path, seq: int, df: pd.DataFrame) -> str:
    name = f"chunk_{seq:06d}.parquet"
    _atomic_write_parquet(df.reset_index(drop=True), chunks_dir / name)
    return name


def _concat_parquet_chunks(chunks_dir: Path, chunk_names: list[str]) -> pd.DataFrame:
    if not chunk_names:
        return pd.DataFrame()
    frames = [pd.read_parquet(chunks_dir / name) for name in chunk_names]
    return pd.concat(frames, ignore_index=True)


def tile_prediction(
    wsi: WSIData,
    model: str | TilePredictionModelProtocol,
    transform=None,
    batch_size: int = 16,
    num_workers: int = 0,
    tile_key: str = Key.tiles,
    amp: bool | None = None,
    autocast_dtype: torch.dtype = None,
    device: str | None = None,
    pbar: bool | None = None,
    *,
    prefetch_factor: int | None = None,
    compile: bool | None = None,
    compile_kws: dict | None = None,
    checkpoint: str | Path | None = None,
    checkpoint_interval: float | None = None,
    checkpoint_mode: Literal["resume", "overwrite"] = "resume",
):
    """
    Predict :term:`tiles <tile>` using a :term:`tile prediction model`.

    A list of available models can be listed with:

    .. code-block:: python

        from lazyslide_models import list_models

        list_models(task="tile_prediction")


    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The WSIData object to work on.
    model : str or TilePredictionModelProtocol
        The tile prediction model to use: a model registry key (see
        :ref:`models-section`), including the CV features like "brightness",
        or a model instance.
    transform : callable, optional
        A :term:`transform function` to apply to the tiles before prediction. If None, the model's default transform is used.
    batch_size : int, default: 16
        The batch size for the DataLoader.
    num_workers : int, default: 0
        Number of worker threads for the DataLoader.
    tile_key : str, default: "tiles"
        The key in the WSIData object where the tiles are stored.
    amp : bool, optional
        Whether to use automatic mixed precision.
    autocast_dtype : torch.dtype, optional
        The dtype for automatic mixed precision.
    device : str, optional
        The device to run the model on.
    pbar : bool, optional
        Whether to show a progress bar during prediction.
        If None, uses ``settings.pbar``.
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
        prediction chunks are flushed periodically to disk so interrupted runs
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
    None
        The predictions are added to the WSIData object.

    """
    import torch
    from torch.utils.data import DataLoader

    device = _api.default_value("device", device)
    pbar = _api.default_value("pbar", pbar)

    raw_model = model
    custom_transform = transform is not None
    is_cv_features = False
    if isinstance(model, str):
        from lazyslide_models import MODEL_REGISTRY
        from lazyslide_models.tile_prediction import CV_FEATURES

        if model == "spider":
            raise ValueError(
                "For spider model, please specify the variants, e.g. 'spider-breast'."
            )

        if model in CV_FEATURES:
            model = CV_FEATURES[model]()
            is_cv_features = True
        else:
            model = MODEL_REGISTRY[model]()

    ckpt_ctx = nullcontext(None)
    if checkpoint is not None:
        model_fp, unverified = fingerprint_model(raw_model)
        if custom_transform:
            unverified.append(
                "Custom `transform` cannot be verified for changes on resume."
            )
        fp = {
            "tiles": fingerprint_tiles(wsi, tile_key),
            "model": model_fp,
            "custom_transform": custom_transform,
        }
        ckpt_ctx = CheckpointManager(
            checkpoint,
            task="tile_prediction",
            fingerprint=fp,
            soft_fingerprint=fingerprint_amp(amp, autocast_dtype),
            unverified_warnings=unverified,
            mode=checkpoint_mode,
            interval=checkpoint_interval,
        )

    with ckpt_ctx as ckpt:
        if ckpt is not None and ckpt.is_completed:
            results = _concat_parquet_chunks(
                ckpt.dir / "chunks", list(ckpt.state.get("chunks", []))
            )
        else:
            model.to(device=device)
            model = _api.maybe_compile(model, compile, compile_kws)

            if transform is None:
                transform = model.get_transform()
            ds = wsi.ds.tile_images(tile_key=tile_key, transform=transform)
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

            results_buf: list[pd.DataFrame] = []
            chunk_names: list[str] = (
                list(ckpt.state.get("chunks", [])) if ckpt is not None else []
            )
            chunk_seq = int(ckpt.state.get("chunk_seq", 0)) if ckpt is not None else 0
            processed = start_idx

            def _flush_chunks():
                nonlocal chunk_seq, processed
                if ckpt is None or not results_buf:
                    return
                chunk_df = pd.concat(results_buf, ignore_index=True)
                chunk_seq += 1
                name = _write_parquet_chunk(ckpt.dir / "chunks", chunk_seq, chunk_df)
                chunk_names.append(name)
                results_buf.clear()
                processed += len(chunk_df)
                ckpt.commit(
                    {
                        "next_tile_idx": processed,
                        "chunks": chunk_names,
                        "chunk_seq": chunk_seq,
                    }
                )

            sig_ctx = ckpt.guard_signals() if ckpt is not None else nullcontext()
            with sig_ctx, default_pbar(disable=not pbar) as progress_bar:
                task = progress_bar.add_task(
                    f"Predicting tiles with {model.__class__.__name__}",
                    total=n_tiles,
                    completed=start_idx,
                )

                amp_ctx = _api.autocast(device, amp, autocast_dtype)
                try:
                    with amp_ctx, torch.inference_mode():
                        for batch in dl:
                            images = batch["image"]
                            if not is_cv_features:
                                images = images.to(device, non_blocking=non_blocking)
                            output = model.predict(images)
                            results_buf.append(pd.DataFrame(output))
                            progress_bar.update(task, advance=len(images))
                            if ckpt is not None and (
                                ckpt.interrupted_signal is not None
                                or ckpt.should_flush()
                            ):
                                _flush_chunks()
                                ckpt.raise_if_interrupted()
                except KeyboardInterrupt:
                    _flush_chunks()
                    raise
                progress_bar.refresh()

            if ckpt is not None:
                _flush_chunks()
                ckpt.mark_completed(
                    {
                        "next_tile_idx": n_tiles,
                        "chunks": chunk_names,
                        "chunk_seq": chunk_seq,
                    }
                )
                results = _concat_parquet_chunks(ckpt.dir / "chunks", chunk_names)
            else:
                results = pd.concat(results_buf).reset_index(drop=True)

    # Add the predictions to the WSIData object
    update_shapes_data(wsi, tile_key, results)
