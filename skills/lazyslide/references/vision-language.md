# Vision-Language Models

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

For structured tile decision models (`zs.tl.tile_decision` with `Choice`, `YesNo`, and `Score`), see [decision-models.md](decision-models.md).
