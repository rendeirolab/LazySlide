# Models and features

## How do I list models for a task?

```python
from lazyslide_models import list_models

vision_models = list_models("vision")
cell_models = list_models("segmentation")
multimodal_models = list_models("multimodal")
```

Use the [Model Zoo](../avail_models) to compare access and model classes, then inspect the individual API page for its input assumptions.

## How do I choose a feature extractor?

Start from the intended downstream task, tissue domain, input MPP, compute budget, and licensing constraints. Validate the pipeline with a small public model before moving to a gated foundation model. See [Choosing a model](../concepts/choosing-models).

```python
zs.tl.feature_extraction(wsi, model="resnet50")
```

## How do I select CPU, CUDA, or Apple MPS?

Pass the device explicitly when reproducibility matters:

```python
zs.tl.feature_extraction(wsi, "uni", device="cuda")
zs.tl.feature_extraction(wsi, "resnet50", device="cpu")
zs.tl.feature_extraction(wsi, "uni", device="mps")
```

Automatic selection is convenient for exploration but can make runtime behavior vary between machines.

## How do I reduce memory use?

Reduce `batch_size` first. Then consider fewer workers, mixed precision on supported hardware, a smaller model, fewer tiles, or a coarser MPP where scientifically appropriate.

```python
zs.tl.feature_extraction(
    wsi,
    "uni",
    device="cuda",
    batch_size=8,
    num_workers=2,
    amp=True,
)
```

Increasing `num_workers` can improve input throughput but also increases host-memory use. Tune it separately from batch size.

## Where are extracted features stored?

The default table key is `{model_name}_{tile_key}`. With model `uni` and tile key `tiles`, it is normally `uni_tiles`:

```python
zs.tl.feature_extraction(wsi, "uni")
features = wsi.tables["uni_tiles"]
print(features.shape)
```

LazySlide accepts the short model name in many `feature_key` arguments and resolves the tile suffix. Use the full table key while inspecting storage.

## How do I control the output key?

```python
zs.tl.feature_extraction(
    wsi,
    model="uni",
    tile_key="tiles_20x",
    key_added="uni_experiment_a",
)
```

`key_added` is used exactly as given, so the features above are stored in `wsi.tables["uni_experiment_a"]`. The tile key is added as a suffix only to the default key (`uni_tiles_20x` here), so put the tile set in your own key if you extract features for several. Use descriptive keys in pipelines that compare model or preprocessing variants.

## How do I extract dense patch-token features?

Dense extraction is available only for compatible ViT models:

```python
zs.tl.feature_extraction(wsi, model="uni", dense=True)
```

This creates tile-level features plus a denser tile grid associated with patch tokens. It uses substantially more storage than one vector per input tile.

## How do I control ViT pooling?

```python
zs.tl.feature_extraction(
    wsi,
    model="uni",
    dense=True,
    pool_mode="cls_patch_mean",
)
```

- `cls` uses the CLS token.
- `cls_patch_mean` concatenates the CLS token and the mean patch token.

Pooling changes feature dimensionality and semantics. Record it as part of the analysis specification.

## How do I extract features for cells?

Use the cell shape key as the image-region key:

```python
zs.tl.feature_extraction(wsi, model="uni", tile_key="cells")
```

Compatible ViT cell-segmentation models can produce segmentation and per-cell features together:

```python
zs.seg.cells(wsi, model="histoplus", extract_features=True)
```

The combined workflow stores cells under `cells` and their features under `cells_features`.

## How do I aggregate features by tissue or slide?

```python
# One representation per tissue piece
zs.tl.feature_aggregation(
    wsi,
    feature_key="uni",
    agg_by="tissue_id",
)

# One representation for the complete slide
zs.tl.feature_aggregation(wsi, feature_key="uni", encoder="mean")
```

Aggregation metadata and results are stored inside the feature `AnnData`; they are not a new shape layer. See the {func}`lazyslide.tl.feature_aggregation` API for learned slide encoders and exact output locations.

## How do I predict spatial gene expression from H&E?

[DeepSpot-M](https://github.com/ratschlab/DeepSpotM) predicts transcriptome-wide spatial gene expression directly from H&E tiles. It is a `tile_prediction` model, so it runs through {func}`lazyslide.tl.tile_prediction` on a 224 px, ~20x tile grid and writes one column per gene onto the tile table:

```python
import lazyslide as zs
from lazyslide_models.tile_prediction import DeepSpotM

zs.pp.find_tissues(wsi)
zs.pp.tile_tissues(wsi, tile_px=224, mpp=0.5)

# A marker panel is fast and lean: only these gene queries are computed,
# and each becomes a column on the tile shapes.
zs.tl.tile_prediction(wsi, DeepSpotM(genes=["BRAF", "CD37", "COL1A1"]))

# Read the predictions and overlay one gene on the tissue
print(wsi.shapes["tiles"][["BRAF", "CD37", "COL1A1"]].head())
zs.pl.tiles(wsi, color="BRAF")
```

Pass the registry key to predict the full ~19k-gene panel instead of a marker list:

```python
zs.tl.tile_prediction(wsi, "deepspotm")
```

The full panel is transcriptome-wide but adds ~19k columns to the tile table, so prefer a marker panel for routine analysis and interactive visualization.

The weights are gated and non-commercial: request access on the [model page](https://huggingface.co/ratschlab/DeepSpotM) and authenticate with `hf auth login` before first use. See [Choosing a model](../concepts/choosing-models) for licensing guidance.

## How do I run structured tile decisions (choice, yes/no, scoring)?

Decision models (such as `pathjev-p`) answer structured questions—categorical choices, yes/no queries, and ordinal rubric scores—with calibrated probabilities in a single forward pass per tile. List available decision models with:

```python
from lazyslide_models import list_models

list_models(task="decision")
```

{func}`lazyslide.tl.tile_decision` provides a progressive API depending on how much control you need.

### 1. Single-question shorthand

For quick queries, pass `question` directly—no question classes need to be imported. Passing `options` runs a categorical `Choice`; omitting `options` automatically infers a binary `YesNo`:

```python
import lazyslide as zs

# Categorical choice
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Which Gleason pattern predominates in this prostate tissue?",
    options=["benign", "gp3", "gp4", "gp5"],
    key_added="gleason",
)
zs.pl.tiles(wsi, color="gleason_label")

# Binary yes/no (omit options to auto-infer YesNo)
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Is tumor necrosis present in this tile?",
    key_added="necrosis",
)
zs.pl.tiles(wsi, color="necrosis")  # plots P(yes) directly
```

### 2. Rich option descriptions and `"other"` catch-all

Pass a `{option_id: description}` mapping when short IDs benefit from richer clinical descriptions, and set `allow_other=True` to include a reserved `"other"` (none-of-these) option:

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

### 3. Multi-question single-prefill panels

Evaluating multiple questions together in one call shares the visual prefill pass across all questions. Import `Choice`, `YesNo`, and `Score` directly from `lazyslide_models`:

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
)
```

### 4. Cascaded / selective inference with `tile_mask`

On large WSIs, restrict a second-stage query to a subset of tiles using `tile_mask`. Only `True` tiles are read and evaluated; skipped tiles receive `NaN` / missing values:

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

### Where results are stored

`zs.tl.tile_decision` mutates `wsi` in place and writes to two places:

1. **Summary columns on `wsi[tile_key]`** (ready for `zs.pl.tiles(wsi, color=...)` and boolean filtering):
   - `Choice` question `<q>`: `<q>_label` (categorical) and `<q>_prob` (float32 top-label confidence).
   - `YesNo` question `<q>`: `<q>` (float32 $P(\text{yes})$).
   - `Score` question `<q>`: `<q>` (float32 expected/predicted score).
2. **Full probability table in `wsi.tables[table_key]`** (`AnnData`, keyed by `key_added` or `f"{model_name}_{tile_key}_decisions"`):
   - `X`: dense float32 matrix of per-option probabilities with columns `"<q>:<option>"` (e.g., `gleason:benign`, `gleason:gp3`, `necrosis:yes`).
   - `obs`: aligned to `wsi[tile_key]` (`tile_id`, `library_id`, and `tissue_id` if present).
   - `var`: per-column `question`, `option`, and `primitive` metadata.
   - `uns["decisions"]`: JSON/HDF5-safe provenance containing the model key, `tile_key`, exact prompts, option descriptions, and `allow_other` settings.

