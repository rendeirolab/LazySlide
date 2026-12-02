from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from wsidata import WSIData
from wsidata.io import add_table

from lazyslide import _api
from lazyslide._const import Key
from lazyslide._utils import default_pbar

if TYPE_CHECKING:
    import torch
    from lazyslide_models import DecisionModelProtocol, Question

_RESERVED_OBS_COLUMNS = frozenset({"tile_id", "library_id"})


def _validate_questions(
    model: DecisionModelProtocol,
    questions: Question | Sequence[Question] | Mapping[str, Question],
) -> dict[str, Question]:
    """Normalize and validate questions using the model's validator."""
    from lazyslide_models import DecisionModel

    validator = getattr(model, "validate_questions", None)
    if callable(validator):
        return validator(questions)
    return DecisionModel.validate_questions(model, questions)  # type: ignore[arg-type]


def _format_values_column(question: Question, res: Any) -> Any:
    """Format primary decision values into an AnnData/plotting-friendly column."""
    from lazyslide_models import Choice, Score, YesNo

    if isinstance(question, Choice):
        if res.options is not None:
            return pd.Categorical(res.values, categories=list(res.options))
        return pd.Series(res.values, dtype=object)
    if isinstance(question, YesNo):
        return np.asarray(res.values, dtype=bool)
    if isinstance(question, Score):
        return np.asarray(res.values, dtype=np.float32)
    return res.values


def _format_obsm_matrix(
    arr: np.ndarray,
    options: tuple[str, ...] | None,
    index: pd.Index,
) -> pd.DataFrame | np.ndarray:
    """Attach option labels as DataFrame columns when shape matches."""
    arr = np.asarray(arr, dtype=np.float32)
    if options is not None and arr.ndim == 2 and arr.shape[1] == len(options):
        return pd.DataFrame(arr, index=index, columns=list(options))
    return arr


def tile_decision(
    wsi: WSIData,
    model: str | DecisionModelProtocol,
    questions: Question | Sequence[Question] | Mapping[str, Question],
    *,
    tile_key: str = Key.tiles,
    key_added: str | None = None,
    transform: Callable | None = None,
    batch_size: int = 16,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    device: str | None = None,
    amp: bool | None = None,
    autocast_dtype: torch.dtype | None = None,
    compile: bool | None = None,
    compile_kws: dict[str, Any] | None = None,
    pbar: bool | None = None,
    load_kws: dict[str, Any] | None = None,
    decide_kws: dict[str, Any] | None = None,
    store_probs: bool = True,
    store_confidence: bool = True,
    store_logits: bool = True,
) -> None:
    """Evaluate structured decision questions over :term:`tiles <tile>`.

    Runs a single-pass :class:`DecisionModel <lazyslide_models.DecisionModel>`
    (such as ``"pathjev-p"``) over tile images and stores per-question decisions,
    confidence scores, probability distributions, optional logits, and question
    metadata in an :class:`AnnData <anndata.AnnData>` table under
    ``wsi.tables[key_added]``.

    Question primitives (``Choice``, ``YesNo``, ``Score``) are imported directly
    from ``lazyslide_models``.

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
    questions : Question, sequence of Question, or mapping of str to Question
        One or more typed questions (``Choice``, ``YesNo``, ``Score`` from
        ``lazyslide_models``), validated via ``model.validate_questions``.
    tile_key : str, default: "tiles"
        The key in ``wsi.shapes`` where the tiles are stored.
    key_added : str, optional
        Table key under ``wsi.tables`` where results are stored. Defaults to
        ``"{model_name}_{tile_key}"``.
    transform : callable, optional
        Transform applied to each tile image before inference. If ``None``,
        uses ``model.get_transform()``.
    batch_size : int, default: 16
        Number of tiles per batch for the DataLoader.
    num_workers : int, default: 0
        Number of worker processes for the DataLoader.
    prefetch_factor : int, optional
        Number of batches loaded in advance by each worker. Only used when
        ``num_workers > 0``.
    device : str, optional
        Device on which to run inference. Defaults to ``settings.device``.
    amp : bool, optional
        Whether to use automatic mixed precision.
    autocast_dtype : torch.dtype, optional
        Data type used for automatic mixed precision.
    compile : bool, optional
        Whether to compile the model with :func:`torch.compile`.
        Compilation is best-effort and silently skipped for models that do not
        support it.
    compile_kws : dict, optional
        Keyword arguments passed to :func:`torch.compile`.
    pbar : bool, optional
        Whether to display a progress bar. If ``None``, uses ``settings.pbar``.
    load_kws : dict, optional
        Keyword arguments passed to the model constructor when ``model`` is a
        registry key.
    decide_kws : dict, optional
        Additional keyword arguments forwarded to ``model.decide(...)``
        (e.g. ``{"modality": "H&E histopathology"}``).
    store_probs : bool, default: True
        Store per-question probability matrices in ``adata.obsm[f"{name}_probs"]``.
    store_confidence : bool, default: True
        Store per-question confidence scores in ``adata.obs[f"{name}_confidence"]``.
    store_logits : bool, default: True
        Store per-question logits in ``adata.obsm[f"{name}_logits"]`` when
        provided by the model.

    Returns
    -------
    None
        Results are stored in ``wsi.tables[key_added]`` as an
        :class:`AnnData <anndata.AnnData>` table linked to ``tile_key``:

        - ``obs[name]``: primary decisions (``Categorical`` for ``Choice``,
          ``bool`` for ``YesNo``, ``float32`` for ``Score``).
        - ``obs[f"{name}_confidence"]``: top-label probabilities (when available
          and ``store_confidence=True``).
        - ``obsm[f"{name}_probs"]``: probability DataFrame (columns = option IDs)
          or array (when available and ``store_probs=True``).
        - ``obsm[f"{name}_logits"]``: logits DataFrame or array (when available
          and ``store_logits=True``).
        - ``uns["questions"]``: JSON/HDF5-safe question specifications
          (``q.to_dict()``).
        - ``uns["options"]``: per-question option ID lists (when applicable).
        - ``uns["model"]`` and ``uns["tile_key"]``: provenance metadata.
    """
    import torch
    from anndata import AnnData
    from lazyslide_models import (
        MODEL_REGISTRY,
        DecisionModelProtocol,
        DecisionResult,
    )
    from torch.utils.data import DataLoader

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    device = _api.default_value("device", device)
    pbar = _api.default_value("pbar", pbar)

    model_name = model if isinstance(model, str) else getattr(model, "name", None)
    if isinstance(model, str):
        model_cls = MODEL_REGISTRY[model]
        init_kws = dict(load_kws or {})
        if "device" not in init_kws:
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

    named_questions = _validate_questions(model, questions)
    for q_name in named_questions:
        if q_name in _RESERVED_OBS_COLUMNS:
            raise ValueError(
                f"Question name {q_name!r} is reserved for WSIData table indexing."
            )
    if store_confidence:
        for q_name in named_questions:
            conf_col = f"{q_name}_confidence"
            if conf_col in named_questions:
                raise ValueError(
                    f"Confidence column {conf_col!r} collides with question name "
                    f"{conf_col!r}."
                )

    model.to(device)
    model = _api.maybe_compile(model, compile, compile_kws)

    if transform is None:
        transform = model.get_transform()

    ds = wsi.ds.tile_images(tile_key=tile_key, transform=transform)
    n_tiles = len(ds)
    if n_tiles == 0:
        raise ValueError(f"Cannot run tile_decision on empty tile table '{tile_key}'.")

    loader_kws = _api.loader_kws(device, num_workers, prefetch_factor)
    non_blocking = loader_kws["pin_memory"]
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, **loader_kws)

    call_kws = dict(decide_kws or {})
    expected_keys = set(named_questions.keys())
    per_question_batches: dict[str, list[DecisionResult]] = {
        q_name: [] for q_name in named_questions
    }

    with default_pbar(disable=not pbar) as progress_bar:
        task = progress_bar.add_task(
            f"Running tile decisions with {model_name}", total=n_tiles
        )
        amp_ctx = _api.autocast(device, amp, autocast_dtype)
        with amp_ctx, torch.inference_mode():
            for batch in dl:
                images = batch["image"]
                batch_len = len(images)
                if isinstance(images, torch.Tensor):
                    images = images.to(device, non_blocking=non_blocking)
                output = model.decide(images, named_questions, **call_kws)
                if not isinstance(output, Mapping):
                    raise TypeError(
                        "model.decide must return a mapping of question name "
                        f"to DecisionResult, got {type(output).__name__}."
                    )
                if set(output.keys()) != expected_keys:
                    raise ValueError(
                        "model.decide returned unexpected question keys: "
                        f"expected {sorted(expected_keys)}, got {sorted(output.keys())}."
                    )
                for q_name, res in output.items():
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
                    per_question_batches[q_name].append(res)
                progress_bar.update(task, advance=batch_len)
        progress_bar.refresh()

    combined: dict[str, DecisionResult] = {
        q_name: DecisionResult.concat(batches)
        for q_name, batches in per_question_batches.items()
    }

    tile_tb = wsi[tile_key]
    if "tile_id" in tile_tb.columns:
        tile_id = tile_tb["tile_id"].values
    else:
        tile_id = np.arange(n_tiles)

    obs_index = pd.Index(tile_id.astype(str))
    obs_data: dict[str, Any] = {
        "tile_id": tile_id,
        "library_id": pd.Categorical([tile_key] * n_tiles),
    }
    obsm: dict[str, pd.DataFrame | np.ndarray] = {}

    for q_name, question in named_questions.items():
        res = combined[q_name]
        obs_data[q_name] = _format_values_column(question, res)
        if store_confidence and res.confidence is not None:
            obs_data[f"{q_name}_confidence"] = np.asarray(
                res.confidence, dtype=np.float32
            )
        if store_probs and res.probs is not None:
            obsm[f"{q_name}_probs"] = _format_obsm_matrix(
                res.probs, res.options, obs_index
            )
        if store_logits and res.logits is not None:
            obsm[f"{q_name}_logits"] = _format_obsm_matrix(
                res.logits, res.options, obs_index
            )

    obs = pd.DataFrame(obs_data, index=obs_index)
    uns: dict[str, Any] = {
        "model": str(model_name),
        "tile_key": tile_key,
        "questions": {q_name: q.to_dict() for q_name, q in named_questions.items()},
        "options": {
            q_name: list(res.options)
            for q_name, res in combined.items()
            if res.options is not None
        },
    }

    adata = AnnData(obs=obs, obsm=obsm, uns=uns)
    key_added = key_added or Key.feature(str(model_name), tile_key)
    add_table(
        wsi,
        key_added,
        adata,
        region=tile_key,
        region_key="library_id",
        instance_key="tile_id",
    )
