# Models, Feature Extraction, Prediction & Virtual Staining

## Discovering Models

All models live in `lazyslide_models` (do not import `lazyslide.models`):

```python
from lazyslide_models import MODEL_REGISTRY, list_models

list_models()                   # all registered models
list_models("vision")           # tile feature extractors (UNI, Virchow, GigaPath, H-optimus, ...)
list_models("multimodal")       # vision-language models (CONCH, PLIP, TITAN, MUSK, ...)
list_models("segmentation")     # cell, tissue, artifact, semantic models
list_models("tile_prediction")  # tile-level predictors (DeepSpot-M, CV features, ...)
list_models("decision")         # structured decision models (pathjev-p, ...)
list_models("slide_encoder")    # slide-level aggregators (TITAN, Prism, GigaPath, CHIEF, ...)
```

Any `timm` model with a feature extraction head is also accepted by `zs.tl.feature_extraction` (e.g. `model="resnet50"`).

### Gated Models & Offline HPC Nodes

- Many pathology foundation models are gated on Hugging Face. Request access on the model's HF page, then authenticate once:
  ```bash
  hf auth login --token YOUR_TOKEN
  ```
- On offline HPC compute nodes: pre-download weights on a login node (`hf download <repo>` or `huggingface_hub.snapshot_download("<repo>")`), ensure `HF_HOME` points to that cache, and set `HF_HUB_OFFLINE=1`.

## Feature Extraction

```python
zs.tl.feature_extraction(
    wsi,
    model="uni",              # registry key, timm name, or ImageModel instance
    tile_key="tiles",
    batch_size=32,
    num_workers=0,            # increase carefully; raises host RAM
    device="cuda",            # "cuda", "mps", "cpu", or None (auto)
    amp=True,                 # mixed precision on supported GPUs
    dense=False,              # True for ViT patch-token dense features (large storage!)
    pool_mode=None,           # "cls" or "cls_patch_mean" for compatible ViTs
    key_added=None,           # default: f"{model}_{tile_key}" (e.g. "uni_tiles")
    checkpoint=None,          # path to resumable checkpoint file/dir
    checkpoint_interval=None, # seconds between checkpoint flushes
    checkpoint_mode="resume", # "resume" or "overwrite"
)
```

- **Default key**: `wsi.tables["{model}_{tile_key}"]`. If you pass `key_added="uni_20x"`, it is stored literally at `wsi.tables["uni_20x"]` (no suffix added).
- **Per-cell features**: Pass `tile_key="cells"` to extract tile/crop features for segmented cells, or use `zs.seg.cells(..., extract_features=True)` for ViT cell models like `histoplus`.
- **Custom models**: Subclass `lazyslide_models.base.ImageModel` implementing `get_transform()` and `@torch.inference_mode() def encode_image(self, image)` and pass the instance directly to `model=...`.

## Feature Aggregation (Slide / Tissue Level)

```python
# Mean-pool to one vector per slide (stored inside the feature AnnData)
zs.tl.feature_aggregation(wsi, feature_key="uni", encoder="mean", tile_key="tiles")

# Aggregate per tissue piece
zs.tl.feature_aggregation(wsi, feature_key="uni", encoder="mean", agg_by="tissue_id")

# Learned slide encoder (e.g. "titan", "prism", "gigapath", "chief")
zs.tl.feature_aggregation(wsi, feature_key="uni", encoder="titan", device="cuda")
```

Results are stored inside the feature `AnnData` (default `agg_slide` or `agg_{agg_by}`), not as a new shape layer.

## Tile Prediction & Feature Prediction

**Image-to-prediction per tile** (`zs.tl.tile_prediction` writes columns onto `wsi.shapes[tile_key]`):

```python
# Example: DeepSpot-M spatial gene expression from H&E (224 px, ~0.5 mpp)
from lazyslide_models.tile_prediction import DeepSpotM

zs.tl.tile_prediction(
    wsi,
    DeepSpotM(genes=["BRAF", "CD37", "COL1A1"]),  # prefer marker panel over full ~19k genes
    tile_key="tiles",
    batch_size=16,
    checkpoint="deepspot.ckpt",
)
zs.pl.tiles(wsi, color="BRAF")
```

**Embedding-to-prediction** (`zs.tl.feature_prediction` predicts from pre-extracted features into `wsi.tables`):

```python
zs.tl.feature_prediction(
    wsi,
    model="...",
    feature_key="uni",
    tile_key="tiles",
    batch_size=1024,
)
```

## Virtual Staining & Image Generation

```python
# Virtual staining -> writes raster image to wsi.images[image_key]
zs.tl.virtual_stain(
    wsi,
    model="rosie",
    tile_key="tiles",
    canvas="tiles",            # "slide" (full slide extent) or "tiles" (tight tile bounding box)
    batch_size=32,
    checkpoint="stain.ckpt",
)

# Synthetic tile generation -> returns list[PIL.Image.Image]
imgs = zs.tl.image_generation(wsi, model="cytosyn", prompt_tiles=slice(0, 4), num_images_per_tiles=2, seed=0)
```

## Memory & Performance Tuning

1. Reduce `batch_size` first (e.g. `32` → `8`).
2. Keep `num_workers` low (`0`–`2`) when host RAM is tight.
3. Enable `amp=True` on CUDA.
4. Use `checkpoint="..."` so interrupted Slurm/GPU jobs resume cleanly without recomputing completed tiles.
