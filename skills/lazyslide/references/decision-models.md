# Decision Models (`zs.tl.tile_decision`)

Decision models (e.g. `pathjev-p`) answer structured clinical questions per tile—categorical choices, binary yes/no queries, and ordinal rubric scores—with calibrated probabilities in a single forward pass.

## Discovering Decision Models

```python
from lazyslide_models import list_models

list_models("decision")
```

## 1. Single-Question Shorthand

Pass `question` directly without importing question classes. Providing `options` runs a categorical `Choice`; omitting `options` infers a binary `YesNo`:

```python
import lazyslide as zs

# Categorical Choice
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Which Gleason pattern predominates in this prostate tissue?",
    options=["benign", "gp3", "gp4", "gp5"],
    key_added="gleason",
)
zs.pl.tiles(wsi, color="gleason_label")

# Binary YesNo (omit options)
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Is tumor necrosis present in this tile?",
    key_added="necrosis",
)
zs.pl.tiles(wsi, color="necrosis")  # plots P(yes) directly
```

## 2. Rich Option Descriptions & `"other"` Catch-All

Pass a `{option_id: "clinical description"}` mapping when short IDs benefit from richer prompts, and set `allow_other=True` to add a reserved `"other"` (none-of-these) option:

```python
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Which Gleason pattern predominates?",
    options={
        "benign": "benign (non-cancerous) prostate tissue",
        "gp3": "Gleason pattern 3 carcinoma",
        "gp4": "Gleason pattern 4 carcinoma",
        "gp5": "Gleason pattern 5 carcinoma",
    },
    allow_other=True,
    key_added="gleason",
)
```

## 3. Multi-Question Single-Prefill Panels

Batching multiple questions in one `zs.tl.tile_decision` call shares the visual prefill pass across all questions:

```python
from lazyslide_models import Choice, Score, YesNo

zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    questions={
        "tissue": Choice(
            "What tissue type is shown?",
            ["tumor", "stroma", "normal"],
            allow_other=True,
        ),
        "necrosis": YesNo("Is necrosis present?"),
        "til_grade": Score(
            "Rate lymphocytic infiltration.",
            {0: "none", 1: "mild", 2: "moderate", 3: "dense"},
        ),
    },
    key_added="pathjev_panel",
    batch_size=16,
    device="cuda",
    amp=True,
    checkpoint="pathjev.ckpt",
    checkpoint_mode="resume",
)
```

## 4. Cascaded / Selective Inference with `tile_mask`

On large slides, run a second-stage query only on tiles matching a boolean mask. Only `True` tiles are read and evaluated; skipped tiles receive `NaN` / missing values:

```python
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Which Gleason pattern predominates?",
    options=["gp3", "gp4", "gp5"],
    tile_mask=wsi["tiles"]["tissue_label"] == "tumor",
    key_added="gleason",
)
```

## Output Schema

`zs.tl.tile_decision` mutates `wsi` in place and writes to two locations:

1. **Summary columns on `wsi.shapes[tile_key]`** (ready for `zs.pl.tiles(wsi, color=...)` and boolean filtering):
   - `Choice` `<q>`: `<q>_label` (categorical) and `<q>_prob` (float32 top-label confidence)
   - `YesNo` `<q>`: `<q>` (float32 $P(\text{yes})$)
   - `Score` `<q>`: `<q>` (float32 expected/predicted score)
2. **Full probability `AnnData` in `wsi.tables[table_key]`** (`key_added`, or default `f"{model}_{tile_key}_decisions"`):
   - `X`: dense float32 matrix of per-option probabilities with columns `"<q>:<option>"` (e.g. `gleason:gp3`, `necrosis:yes`)
   - `obs`: aligned to `wsi.shapes[tile_key]` (`tile_id`, `library_id`, and `tissue_id` if present)
   - `var`: per-column `question`, `option`, and `primitive` metadata
   - `uns["decisions"]`: JSON/HDF5-safe provenance (model key, `tile_key`, prompts, option descriptions, `allow_other`)
