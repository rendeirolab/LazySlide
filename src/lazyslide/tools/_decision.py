from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from wsidata import WSIData
from wsidata.io import add_table, update_shapes_data

from lazyslide import _api
from lazyslide._checkpoint import (
    CheckpointManager,
    _atomic_save_npz,
    _json_safe,
    fingerprint_amp,
    fingerprint_model,
    fingerprint_tiles,
)
from lazyslide._const import Key
from lazyslide._utils import default_pbar

if TYPE_CHECKING:
    import torch
    from lazyslide_models import DecisionModelProtocol, DecisionResult, Question


def _resolve_questions(
    model: DecisionModelProtocol,
    *,
    question: str | Question | None,
    options: Sequence[str] | Mapping[str, str] | None,
    allow_other: bool,
    questions: Sequence[Question] | Mapping[str, Question] | None,
    key_added: str | None,
) -> dict[str, Question]:
    """Normalize single-question shorthand or multi-question panel and validate."""
    from lazyslide_models import Choice, DecisionModel, Question, YesNo

    if question is None and questions is None:
        raise ValueError("Pass either `question` or `questions`.")
    if question is not None and questions is not None:
        raise ValueError("Pass either `question` or `questions`, not both.")

    if questions is not None:
        if options is not None or allow_other:
            raise ValueError(
                "`options` and `allow_other` can only be used with `question`, "
                "not `questions`."
            )
        raw_questions: Question | Sequence[Question] | Mapping[str, Question] = (
            questions
        )
    elif isinstance(question, str):
        if options is not None:
            raw_questions = Choice(
                question, options, allow_other=allow_other, name=key_added
            )
        else:
            if allow_other:
                raise ValueError(
                    "`allow_other=True` requires `options` to be specified."
                )
            raw_questions = YesNo(question, name=key_added)
    elif isinstance(question, Question):
        if options is not None or allow_other:
            raise ValueError(
                "`options` and `allow_other` cannot be combined with a "
                "`Question` instance."
            )
        if key_added is not None and question.name is None:
            raw_questions = {key_added: question}
        else:
            raw_questions = question
    else:
        raise TypeError(
            f"`question` must be a str or Question, got {type(question).__name__}."
        )

    validator = getattr(model, "validate_questions", None)
    if callable(validator):
        return validator(raw_questions)
    return DecisionModel.validate_questions(model, raw_questions)  # type: ignore[arg-type]


def _default_options(question: Question) -> tuple[str, ...] | None:
    """Infer declared option IDs for a question (used when all tiles are masked)."""
    from lazyslide_models import Choice, Score, YesNo

    if isinstance(question, Choice):
        return tuple(question.normalized_options(include_other=True).keys())
    if isinstance(question, YesNo):
        return ("yes", "no")
    if isinstance(question, Score):
        return question.option_ids
    return None


def _fingerprint_tile_mask(mask: np.ndarray | None) -> dict[str, Any] | None:
    """Return a deterministic fingerprint for a 1-D boolean tile mask."""
    if mask is None:
        return None
    arr = np.ascontiguousarray(mask, dtype=np.bool_)
    return {
        "n_active": int(arr.sum()),
        "blake2b": hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest(),
    }


def _has_opaque_value(val: Any) -> bool:
    """Return True if ``val`` contains objects not natively represented in JSON."""
    if val is None or isinstance(val, (bool, int, float, str, Path, np.generic)):
        return False
    if isinstance(val, (list, tuple)):
        return any(_has_opaque_value(x) for x in val)
    if isinstance(val, dict):
        return any(_has_opaque_value(v) for v in val.values())
    return True


def _fingerprint_model_kwargs(
    model_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Return a JSON-safe fingerprint for ``model_kwargs`` plus unverified warnings."""
    fp: dict[str, Any] = {}
    unverified: list[str] = []
    for k in sorted(model_kwargs):
        v = model_kwargs[k]
        fp[k] = _json_safe(v)
        if _has_opaque_value(v):
            unverified.append(
                f"Non-JSON-serializable model_kwargs[{k!r}] cannot be fully "
                "verified for changes on resume."
            )
    return fp, unverified


def _fingerprint_questions(
    named_questions: Mapping[str, Question],
) -> list[list[Any]]:
    """Return an order-preserving fingerprint for ``named_questions``."""
    entries: list[list[Any]] = []
    for q_name, q in named_questions.items():
        q_dict = dict(q.to_dict())
        # Preserve option ordering (CheckpointManager's _json_safe sorts dict keys).
        opts = q_dict.get("options")
        if isinstance(opts, Mapping):
            q_dict["options"] = [[k, v] for k, v in opts.items()]
        entries.append([q_name, q_dict])
    return entries


def _write_decision_chunk(
    chunks_dir: Path,
    seq: int,
    question_names: list[str],
    chunk_results: dict[str, DecisionResult],
) -> str:
    """Atomically write one flushed batch of per-question DecisionResults to ``.npz``."""
    arrays: dict[str, np.ndarray] = {}
    for qi, q_name in enumerate(question_names):
        res = chunk_results[q_name]
        is_string_dtype = res.values.dtype.kind == "T"
        if res.values.dtype == object or is_string_dtype:
            vals_list = [
                x.item() if isinstance(x, np.generic) else x
                for x in res.values.tolist()
            ]
            arrays[f"q{qi}_values_json"] = np.array(json.dumps(vals_list))
            if is_string_dtype:
                arrays[f"q{qi}_values_string_dtype"] = np.array(True)
        else:
            arrays[f"q{qi}_values"] = np.asarray(res.values)
        if res.probs is not None:
            arrays[f"q{qi}_probs"] = np.asarray(res.probs)
        if res.confidence is not None:
            arrays[f"q{qi}_confidence"] = np.asarray(res.confidence)
        if res.logits is not None:
            arrays[f"q{qi}_logits"] = np.asarray(res.logits)
        if res.options is not None:
            arrays[f"q{qi}_options_json"] = np.array(json.dumps(list(res.options)))
    name = f"chunk_{seq:06d}.npz"
    _atomic_save_npz(chunks_dir / name, arrays)
    return name


def _load_decision_chunks(
    chunks_dir: Path,
    chunk_names: list[str],
    question_names: list[str],
) -> dict[str, DecisionResult]:
    """Load and concatenate all committed ``.npz`` decision chunks."""
    from lazyslide_models import DecisionResult

    if not chunk_names:
        return {}
    per_question: dict[str, list[DecisionResult]] = {
        q_name: [] for q_name in question_names
    }
    for name in chunk_names:
        with np.load(chunks_dir / name, allow_pickle=False) as npz:
            files = set(npz.files)
            for qi, q_name in enumerate(question_names):
                if f"q{qi}_values_json" in files:
                    raw_vals = json.loads(str(npz[f"q{qi}_values_json"].item()))
                    if (
                        f"q{qi}_values_string_dtype" in files
                        and hasattr(np, "dtypes")
                        and hasattr(np.dtypes, "StringDType")
                    ):
                        values = np.array(raw_vals, dtype=np.dtypes.StringDType())
                    else:
                        values = np.empty(len(raw_vals), dtype=object)
                        values[:] = raw_vals
                else:
                    values = npz[f"q{qi}_values"]
                probs = npz[f"q{qi}_probs"] if f"q{qi}_probs" in files else None
                confidence = (
                    npz[f"q{qi}_confidence"] if f"q{qi}_confidence" in files else None
                )
                logits = npz[f"q{qi}_logits"] if f"q{qi}_logits" in files else None
                options = (
                    tuple(json.loads(str(npz[f"q{qi}_options_json"].item())))
                    if f"q{qi}_options_json" in files
                    else None
                )
                per_question[q_name].append(
                    DecisionResult(
                        values=values,
                        probs=probs,
                        confidence=confidence,
                        options=options,
                        logits=logits,
                    )
                )
    return {
        q_name: DecisionResult.concat(chunks) for q_name, chunks in per_question.items()
    }


def tile_decision(
    wsi: WSIData,
    model: str | DecisionModelProtocol,
    *,
    question: str | Question | None = None,
    options: Sequence[str] | Mapping[str, str] | None = None,
    allow_other: bool = False,
    questions: Sequence[Question] | Mapping[str, Question] | None = None,
    tile_key: str = Key.tiles,
    tile_mask: Sequence[bool] | np.ndarray | pd.Series | None = None,
    key_added: str | None = None,
    transform: Callable | None = None,
    batch_size: int = 16,
    num_workers: int = 0,
    device: str | None = None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype | None = None,
    pbar: bool | None = None,
    checkpoint: str | Path | None = None,
    checkpoint_interval: float | None = None,
    checkpoint_mode: Literal["resume", "overwrite"] = "resume",
    **model_kwargs: Any,
) -> None:
    """Evaluate structured decision questions over :term:`tiles <tile>`.

    Supports a progressive API from single-question shorthand (no question
    imports needed) to multi-question panels using ``Choice``, ``YesNo``, and
    ``Score`` imported directly from ``lazyslide_models``.

    A list of available decision models can be listed with:

    .. code-block:: python

        from lazyslide_models import list_models

        list_models(task="decision")

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The whole-slide image object containing tiles.
    model : str or DecisionModelProtocol
        The decision model to use: a model registry key (e.g. ``"pathjev-p"``)
        or a :class:`DecisionModel <lazyslide_models.DecisionModel>` /
        :class:`DecisionModelProtocol <lazyslide_models.DecisionModelProtocol>`
        instance with ``input_type == "image"``.
    question : str or Question, optional
        Single-question shorthand (mutually exclusive with ``questions``).
        When a ``str`` is passed with ``options``, it is treated as a
        ``Choice`` question; when ``options`` is omitted, it is inferred as a
        ``YesNo`` question.
    options : sequence of str or mapping of str to str, optional
        Candidate options for a single string ``question``, either as labels
        or ``{option_id: description}``.
    allow_other : bool, default: False
        When ``True``, appends a reserved ``"other"`` catch-all option to a
        single string ``question`` with ``options``.
    questions : sequence of Question or mapping of str to Question, optional
        Multi-question panel (mutually exclusive with ``question``), evaluated
        in a single forward pass per tile batch. Import ``Choice``, ``YesNo``,
        and ``Score`` from ``lazyslide_models``.
    tile_key : str, default: "tiles"
        The key in ``wsi.shapes`` where the tiles are stored.
    tile_mask : sequence of bool, optional
        Boolean mask aligned with ``wsi[tile_key]`` for selective/cascaded
        inference. Only ``True`` tiles are evaluated; skipped tiles receive
        ``NaN`` / missing values in outputs.
    key_added : str, optional
        Name for the stored probability table in ``wsi.tables`` (defaults to
        ``"{model_name}_{tile_key}_decisions"``). For single-question
        shorthand, also names the summary columns on ``wsi[tile_key]``.
    transform : callable, optional
        Transform applied to each tile image before inference. If ``None``,
        uses ``model.get_transform()``.
    batch_size : int, default: 16
        Number of tiles per batch for the DataLoader.
    num_workers : int, default: 0
        Number of worker processes for the DataLoader.
    device : str, optional
        Device on which to run inference. Defaults to ``settings.device``.
    amp : bool, optional
        Whether to use automatic mixed precision. If ``None``, uses
        ``settings.amp``.
    autocast_dtype : torch.dtype, optional
        Data type used for automatic mixed precision.
    pbar : bool, optional
        Whether to display a progress bar. If ``None``, uses ``settings.pbar``.
    checkpoint : str or Path, optional
        Directory path for saving and resuming run progress. When provided,
        decision chunks are flushed periodically to disk so interrupted runs
        resume automatically.
    checkpoint_interval : float, optional
        Minimum interval in seconds between checkpoint flushes. If ``None``,
        uses ``settings.checkpoint_interval``. Set to ``0`` to flush every
        batch.
    checkpoint_mode : {"resume", "overwrite"}, default: "resume"
        How to handle an existing checkpoint at ``checkpoint``. ``"resume"``
        validates compatibility and continues from the last committed tile;
        ``"overwrite"`` discards previous checkpoint artifacts and starts
        fresh.
    **model_kwargs : Any
        Additional keyword arguments forwarded to ``model.decide(...)``
        (e.g. ``modality="H&E histopathology"``).

    Returns
    -------
    None
        Mutates ``wsi`` in place:

        1. Summary columns added to ``wsi[tile_key]``:
           - ``Choice`` question ``<q>``: ``<q>_label`` (categorical) and
             ``<q>_prob`` (float32 top-label confidence).
           - ``YesNo`` question ``<q>``: ``<q>`` (float32 :math:`P(\\text{yes})`).
           - ``Score`` question ``<q>``: ``<q>`` (float32 expected/predicted score).
        2. Full probability table stored in ``wsi.tables[table_key]``:
           - ``X``: dense float32 matrix of per-option probabilities with
             columns ``"<q>:<option>"``.
           - ``obs``: aligned to ``wsi[tile_key]`` (with ``tile_id``,
             ``library_id``, and ``tissue_id`` if present).
           - ``var``: ``question``, ``option``, and ``primitive`` metadata per
             column.
           - ``uns["decisions"]``: exact prompts, option descriptions,
             ``allow_other``, and model provenance (JSON/HDF5-safe).

    Examples
    --------
    Single-question shorthand (no question class imports needed):

    .. code-block:: python

        >>> import lazyslide as zs
        >>> # Categorical choice
        >>> zs.tl.tile_decision(
        ...     wsi,
        ...     model="pathjev-p",
        ...     question="Which Gleason pattern predominates in this prostate tissue?",
        ...     options=["benign", "gp3", "gp4", "gp5"],
        ...     key_added="gleason",
        ... )
        >>> zs.pl.tiles(wsi, color="gleason_label")
        >>> # Binary yes/no (omit options to auto-infer YesNo)
        >>> zs.tl.tile_decision(
        ...     wsi,
        ...     model="pathjev-p",
        ...     question="Is tumor necrosis present in this tile?",
        ...     key_added="necrosis",
        ... )
        >>> zs.pl.tiles(wsi, color="necrosis")  # plots P(yes) directly

    Rich option descriptions with an ``"other"`` catch-all:

    .. code-block:: python

        >>> zs.tl.tile_decision(
        ...     wsi,
        ...     model="pathjev-p",
        ...     question="Which Gleason pattern predominates?",
        ...     options={
        ...         "benign": "benign (non-cancerous) prostate tissue",
        ...         "gp3": "Gleason pattern 3 carcinoma",
        ...         "gp4": "Gleason pattern 4 carcinoma",
        ...         "gp5": "Gleason pattern 5 carcinoma",
        ...     },
        ...     allow_other=True,
        ...     key_added="gleason",
        ... )

    Multi-question single-prefill panel (import primitives from ``lazyslide_models``):

    .. code-block:: python

        >>> from lazyslide_models import Choice, Score, YesNo
        >>> zs.tl.tile_decision(
        ...     wsi,
        ...     model="pathjev-p",
        ...     questions={
        ...         "tissue": Choice(
        ...             "What tissue type is shown?",
        ...             ["tumor", "stroma", "normal"],
        ...             allow_other=True,
        ...         ),
        ...         "necrosis": YesNo("Is necrosis present?"),
        ...         "til_grade": Score(
        ...             "Rate lymphocytic infiltration.",
        ...             {0: "none", 1: "mild", 2: "moderate", 3: "dense"},
        ...         ),
        ...     },
        ...     key_added="pathjev_panel",
        ... )

    Cascaded / selective inference using ``tile_mask``:

    .. code-block:: python

        >>> zs.tl.tile_decision(
        ...     wsi,
        ...     model="pathjev-p",
        ...     question="Which Gleason pattern predominates?",
        ...     options=["gp3", "gp4", "gp5"],
        ...     tile_mask=wsi["tiles"]["tissue_label"] == "tumor",
        ...     key_added="gleason",
        ... )
    """
    import torch
    from anndata import AnnData
    from lazyslide_models import (
        MODEL_REGISTRY,
        Choice,
        DecisionModelProtocol,
        DecisionResult,
        Score,
        YesNo,
    )
    from torch.utils.data import DataLoader, Subset

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    device = _api.default_value("device", device)
    pbar = _api.default_value("pbar", pbar)

    raw_model = model
    custom_transform = transform is not None

    model_name = model if isinstance(model, str) else getattr(model, "name", None)
    if isinstance(model, str):
        model_cls = MODEL_REGISTRY[model]
        init_kws: dict[str, Any] = {}
        sig = inspect.signature(model_cls.__init__)
        if "device" in sig.parameters:
            init_kws["device"] = str(device)
        model = model_cls(**init_kws)

    if not isinstance(model, DecisionModelProtocol):
        raise TypeError(
            "model must be a registered DecisionModel key or implement "
            "DecisionModelProtocol."
        )

    input_type = getattr(model, "input_type", "image")
    if input_type != "image":
        raise ValueError(
            f"tile_decision requires a DecisionModel with input_type='image', "
            f"got {input_type!r}."
        )

    if model_name is None:
        model_name = model.__class__.__name__

    named_questions = _resolve_questions(
        model,
        question=question,
        options=options,
        allow_other=allow_other,
        questions=questions,
        key_added=key_added,
    )
    question_names = list(named_questions.keys())

    tile_tb = wsi[tile_key]
    n_tiles = len(tile_tb)
    if n_tiles == 0:
        raise ValueError(f"Cannot run tile_decision on empty tile table '{tile_key}'.")

    if tile_mask is not None:
        mask: np.ndarray | None = np.asarray(tile_mask, dtype=bool)
        if mask.ndim != 1 or len(mask) != n_tiles:
            raise ValueError(
                f"tile_mask must be a 1-D boolean sequence of length {n_tiles}, "
                f"got shape {tuple(mask.shape)}."
            )
        active_idx = np.flatnonzero(mask)
    else:
        mask = None
        active_idx = np.arange(n_tiles, dtype=np.intp)

    n_active = len(active_idx)

    ckpt_ctx = nullcontext(None)
    if checkpoint is not None:
        model_fp, unverified = fingerprint_model(raw_model)
        if custom_transform:
            unverified.append(
                "Custom `transform` cannot be verified for changes on resume."
            )
        kwargs_fp, kwargs_unverified = _fingerprint_model_kwargs(model_kwargs)
        unverified.extend(kwargs_unverified)
        fp = {
            "tiles": fingerprint_tiles(wsi, tile_key),
            "tile_mask": _fingerprint_tile_mask(mask),
            "model": model_fp,
            "questions": _fingerprint_questions(named_questions),
            "custom_transform": custom_transform,
            "model_kwargs": kwargs_fp,
        }
        ckpt_ctx = CheckpointManager(
            checkpoint,
            task="tile_decision",
            fingerprint=fp,
            soft_fingerprint=fingerprint_amp(amp, autocast_dtype),
            unverified_warnings=unverified,
            mode=checkpoint_mode,
            interval=checkpoint_interval,
        )

    combined: dict[str, DecisionResult] = {}

    with ckpt_ctx as ckpt:
        if ckpt is not None and ckpt.is_completed:
            combined = _load_decision_chunks(
                ckpt.dir / "chunks",
                list(ckpt.state.get("chunks", [])),
                question_names,
            )
        elif n_active == 0:
            if ckpt is not None:
                ckpt.mark_completed({"next_tile_idx": 0, "chunks": [], "chunk_seq": 0})
        else:
            start_idx = ckpt.next_tile_idx if ckpt is not None else 0
            chunk_names: list[str] = (
                list(ckpt.state.get("chunks", [])) if ckpt is not None else []
            )
            chunk_seq = int(ckpt.state.get("chunk_seq", 0)) if ckpt is not None else 0
            processed = start_idx

            batch_buf: list[Mapping[str, DecisionResult]] = []

            def _flush_chunks() -> None:
                nonlocal chunk_seq, processed
                if ckpt is None or not batch_buf:
                    return
                chunk_results = {
                    q_name: DecisionResult.concat([b[q_name] for b in batch_buf])
                    for q_name in question_names
                }
                chunk_len = len(chunk_results[question_names[0]].values)
                chunk_seq += 1
                name = _write_decision_chunk(
                    ckpt.dir / "chunks", chunk_seq, question_names, chunk_results
                )
                chunk_names.append(name)
                batch_buf.clear()
                processed += chunk_len
                ckpt.commit(
                    {
                        "next_tile_idx": processed,
                        "chunks": chunk_names,
                        "chunk_seq": chunk_seq,
                    }
                )

            if start_idx < n_active:
                model.to(device)
                if transform is None:
                    transform = model.get_transform()
                ds = wsi.ds.tile_images(tile_key=tile_key, transform=transform)
                if len(ds) == 0:
                    raise ValueError(
                        f"Cannot run tile_decision on empty tile table '{tile_key}'."
                    )
                if mask is None and start_idx == 0:
                    run_ds: Any = ds
                else:
                    run_ds = Subset(ds, active_idx[start_idx:].tolist())

                loader_kws = _api.loader_kws(device, num_workers)
                non_blocking = loader_kws["pin_memory"]
                dl = DataLoader(
                    run_ds, batch_size=batch_size, shuffle=False, **loader_kws
                )

                expected_keys = set(question_names)
                sig_ctx = ckpt.guard_signals() if ckpt is not None else nullcontext()
                with sig_ctx, default_pbar(disable=not pbar) as progress_bar:
                    task = progress_bar.add_task(
                        f"Running tile decisions with {model_name}",
                        total=n_active,
                        completed=start_idx,
                    )
                    amp_ctx = _api.autocast(device, amp, autocast_dtype)
                    try:
                        with amp_ctx, torch.inference_mode():
                            for batch in dl:
                                images = batch["image"]
                                batch_len = len(images)
                                if isinstance(images, torch.Tensor):
                                    images = images.to(
                                        device, non_blocking=non_blocking
                                    )
                                output = model.decide(
                                    images, named_questions, **model_kwargs
                                )
                                if not isinstance(output, Mapping):
                                    raise TypeError(
                                        "model.decide must return a mapping of question name "
                                        f"to DecisionResult, got {type(output).__name__}."
                                    )
                                if set(output.keys()) != expected_keys:
                                    raise ValueError(
                                        "model.decide returned unexpected question keys: "
                                        f"expected {sorted(expected_keys)}, "
                                        f"got {sorted(output.keys())}."
                                    )
                                for q_name in question_names:
                                    res = output[q_name]
                                    if not isinstance(res, DecisionResult):
                                        raise TypeError(
                                            f"Expected DecisionResult for question {q_name!r}, "
                                            f"got {type(res).__name__}."
                                        )
                                    if len(res.values) != batch_len:
                                        raise ValueError(
                                            f"DecisionResult for question {q_name!r} has "
                                            f"{len(res.values)} rows for a batch of {batch_len}."
                                        )
                                batch_buf.append(output)
                                progress_bar.update(task, advance=batch_len)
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
                        "next_tile_idx": n_active,
                        "chunks": chunk_names,
                        "chunk_seq": chunk_seq,
                    }
                )
                combined = _load_decision_chunks(
                    ckpt.dir / "chunks", chunk_names, question_names
                )
            else:
                combined = {
                    q_name: DecisionResult.concat([b[q_name] for b in batch_buf])
                    for q_name in question_names
                }

    # 1. Build summary columns for wsi[tile_key] and probability blocks for AnnData.X
    summary_cols: dict[str, Any] = {}
    prob_blocks: list[np.ndarray] = []
    var_rows: list[dict[str, str]] = []
    var_names: list[str] = []
    obsm_logits: dict[str, pd.DataFrame | np.ndarray] = {}
    recorded_options: dict[str, list[str]] = {}

    if "tile_id" in tile_tb.columns:
        tile_id = tile_tb["tile_id"].values
    else:
        tile_id = np.arange(n_tiles)

    obs_index = pd.Index(tile_tb.index.astype(str))

    for q_name, q in named_questions.items():
        res = combined.get(q_name)
        opts = res.options if res is not None else _default_options(q)
        if opts is not None:
            recorded_options[q_name] = list(opts)

        # Summary columns on wsi[tile_key]
        if isinstance(q, Choice):
            full_labels = np.full(n_tiles, None, dtype=object)
            full_prob = np.full(n_tiles, np.nan, dtype=np.float32)
            if res is not None:
                full_labels[active_idx] = res.values
                if res.confidence is not None:
                    full_prob[active_idx] = np.asarray(res.confidence, dtype=np.float32)
                elif res.probs is not None:
                    full_prob[active_idx] = np.asarray(
                        res.probs.max(axis=-1), dtype=np.float32
                    )
            if opts is not None:
                summary_cols[f"{q_name}_label"] = pd.Categorical(
                    full_labels, categories=list(opts)
                )
            else:
                summary_cols[f"{q_name}_label"] = full_labels
            summary_cols[f"{q_name}_prob"] = full_prob

        elif isinstance(q, YesNo):
            full_p_yes = np.full(n_tiles, np.nan, dtype=np.float32)
            if res is not None:
                if res.probs is not None:
                    yes_idx = (
                        opts.index("yes") if (opts is not None and "yes" in opts) else 0
                    )
                    full_p_yes[active_idx] = np.asarray(
                        res.probs[:, yes_idx], dtype=np.float32
                    )
                else:
                    full_p_yes[active_idx] = np.asarray(res.values, dtype=np.float32)
            summary_cols[q_name] = full_p_yes

        elif isinstance(q, Score):
            full_score = np.full(n_tiles, np.nan, dtype=np.float32)
            if res is not None:
                full_score[active_idx] = np.asarray(res.values, dtype=np.float32)
            summary_cols[q_name] = full_score

        else:
            full_vals = np.full(n_tiles, None, dtype=object)
            if res is not None:
                full_vals[active_idx] = res.values
            summary_cols[q_name] = full_vals

        # Probability matrix columns for AnnData.X
        if res is not None and res.probs is not None:
            probs = np.asarray(res.probs, dtype=np.float32)
            k = probs.shape[1]
            col_opts = (
                list(opts)
                if (opts is not None and len(opts) == k)
                else [str(i) for i in range(k)]
            )
            full_probs = np.full((n_tiles, k), np.nan, dtype=np.float32)
            full_probs[active_idx] = probs
            prob_blocks.append(full_probs)
            for opt in col_opts:
                var_names.append(f"{q_name}:{opt}")
                var_rows.append(
                    {
                        "question": q_name,
                        "option": opt,
                        "primitive": q.primitive.value,
                    }
                )
        elif res is None and opts is not None:
            # All tiles masked out: preserve schema with NaN matrix
            k = len(opts)
            prob_blocks.append(np.full((n_tiles, k), np.nan, dtype=np.float32))
            for opt in opts:
                var_names.append(f"{q_name}:{opt}")
                var_rows.append(
                    {
                        "question": q_name,
                        "option": opt,
                        "primitive": q.primitive.value,
                    }
                )

        # Optional logits preserved in obsm when returned by the model
        if res is not None and res.logits is not None:
            logits = np.asarray(res.logits, dtype=np.float32)
            if logits.ndim == 1:
                full_logits = np.full(n_tiles, np.nan, dtype=np.float32)
                full_logits[active_idx] = logits
                obsm_logits[f"{q_name}_logits"] = full_logits
            else:
                full_logits = np.full(
                    (n_tiles, logits.shape[1]), np.nan, dtype=np.float32
                )
                full_logits[active_idx] = logits
                if opts is not None and logits.shape[1] == len(opts):
                    obsm_logits[f"{q_name}_logits"] = pd.DataFrame(
                        full_logits, index=obs_index, columns=list(opts)
                    )
                else:
                    obsm_logits[f"{q_name}_logits"] = full_logits

    summary_df = pd.DataFrame(summary_cols, index=tile_tb.index)
    update_shapes_data(wsi, tile_key, summary_df)

    # 2. Build full probability table in wsi.tables[table_key]
    if prob_blocks:
        prob_matrix = np.concatenate(prob_blocks, axis=1)
        var = pd.DataFrame(var_rows, index=pd.Index(var_names))
    else:
        prob_matrix = np.empty((n_tiles, 0), dtype=np.float32)
        var = pd.DataFrame(columns=["question", "option", "primitive"])

    obs_data: dict[str, Any] = {
        "tile_id": tile_id,
        "library_id": pd.Categorical([tile_key] * n_tiles),
    }
    if "tissue_id" in tile_tb.columns:
        obs_data["tissue_id"] = tile_tb["tissue_id"].values
    obs = pd.DataFrame(obs_data, index=obs_index)

    uns: dict[str, Any] = {
        "decisions": {
            "model": str(model_name),
            "tile_key": tile_key,
            "questions": {q_name: q.to_dict() for q_name, q in named_questions.items()},
            "options": recorded_options,
        }
    }

    adata = AnnData(X=prob_matrix, obs=obs, var=var, obsm=obsm_logits or None, uns=uns)
    table_key = key_added or f"{model_name}_{tile_key}_decisions"
    add_table(
        wsi,
        table_key,
        adata,
        region=tile_key,
        region_key="library_id",
        instance_key="tile_id",
    )
