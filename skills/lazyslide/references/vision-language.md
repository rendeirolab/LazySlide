# Vision-Language Models & Structured Tile Decisions

## Text-Image Similarity (Zero-Shot Tile Scoring / Search)

Use a multimodal model (`plip`, `conch`, `musk`, `titan`, etc. — check `list_models("multimodal")`):

```python
import lazyslide as zs

# 1. Extract tile embeddings with the multimodal vision encoder
zs.tl.feature_extraction(wsi, model="plip", tile_key="tiles")

# 2. Embed text prompts
terms = ["tumor epithelium", "stroma", "necrosis", "lymphocytes"]
text_emb = zs.tl.text_embedding(terms, model="plip", device="cuda")

# 3. Compute per-tile similarity
zs.tl.text_image_similarity(
    wsi,
    text_emb,
    model="plip",
    tile_key="tiles",
    softmax=True,  # set False for raw cosine similarities
    key_added="plip_sim",
)

zs.pl.tiles(wsi, feature_key="plip_sim", color="tumor epithelium")
```

## Slide-Level Zero-Shot Classification & Captioning

Requires slide-level aggregated features from a compatible multimodal slide encoder (e.g. `prism`, `titan`):

```python
# Zero-shot slide classification
zs.tl.zero_shot_score(
    wsi,
    prompts=["benign tissue", "invasive carcinoma"],
    feature_key="...",
    model="prism",
    device="cuda",
)

# Slide captioning
captions = zs.tl.slide_caption(
    wsi,
    prompt=["Describe the histopathological findings in this slide."],
    feature_key="...",
    model="prism",
    max_length=100,
    device="cuda",
)
```

## Structured Tile Decisions (`zs.tl.tile_decision`)

Decision models (e.g. `pathjev-p`; discover via `list_models("decision")`) answer categorical choices, binary yes/no questions, and ordinal rubric scores with calibrated probabilities in a single forward pass per tile.

### 1. Single-question shorthand

```python
# Categorical Choice (when options is provided)
zs.tl.tile_decision(
    wsi,
    model="pathjev-p",
    question="Which Gleason pattern predominates in this prostate tissue?",
    options=["benign", "gp3", "gp4", "gp5"],
    allow_other=True,  # optional catch-all "other" class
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
zs.pl.tiles(wsi, color="necrosis")  # plots P(yes)
```

`options` also accepts a `{option_id: "clinical description"}` dict for richer prompting.

### 2. Multi-question panels (shared visual prefill)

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
    checkpoint="pathjev.ckpt",
)
```

### 3. Selective / cascaded inference with `tile_mask`

Run expensive second-stage questions only on tiles that passed an earlier filter (skipped tiles get `NaN`):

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

### Output schema of `tile_decision`

Mutates `wsi` in place and writes to two locations:
1. **Summary columns on `wsi.shapes[tile_key]`**:
   - `Choice` `<q>`: `<q>_label` (categorical) and `<q>_prob` (float32 top-label confidence)
   - `YesNo` `<q>`: `<q>` (float32 $P(\text{yes})$)
   - `Score` `<q>`: `<q>` (float32 expected score)
2. **Full probability `AnnData` in `wsi.tables[key_added]`** (or `f"{model}_{tile_key}_decisions"`):
   - `X`: float32 probabilities with columns `"<q>:<option>"`
   - `obs`: aligned to `wsi.shapes[tile_key]`
   - `var`: `question`, `option`, `primitive`
   - `uns["decisions"]`: full prompt and option provenance
