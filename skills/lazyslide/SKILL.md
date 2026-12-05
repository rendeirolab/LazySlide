---
name: lazyslide
description: >-
  Analyze whole-slide images (WSIs) in digital and computational pathology using LazySlide
  (`import lazyslide as zs`). Use when opening histology slides (SVS, NDPI, MRXS, DICOM, CZI,
  TIFF), detecting tissues, tiling at a target MPP/magnification, extracting pathology foundation
  model features (UNI, Virchow, Prov-GigaPath, H-optimus, CONCH, PLIP, TITAN, timm), segmenting
  cells/tissues/artifacts, running vision-language zero-shot scoring, slide captioning, or
  structured tile decisions (`zs.tl.tile_decision`), computing spatial domains or virtual stains,
  importing/exporting QuPath/GeoJSON/NDPA annotations, or integrating WSI results with scverse
  (SpatialData, AnnData, scanpy, squidpy).
---

# LazySlide

LazySlide (`import lazyslide as zs`) is a Python framework for whole-slide image (WSI) analysis built on `wsidata` and `SpatialData` (`scverse`).

## Mental Model

- **Container**: `wsi = zs.open_wsi(path, store="out.zarr")` returns a `WSIData` (`SpatialData` subclass). Raw slide pixels stay in the source WSI; derived results live in:
  - `wsi.shapes` — GeoDataFrames in level-0 pixel coordinates (`tissues`, `tiles`, `cells`, `annotations`, etc.)
  - `wsi.tables` — `AnnData` matrices (`{model}_{tile_key}`, `cells_features`, decision probability tables)
  - `wsi.images` — raster outputs (virtual stains, masks)
  - `wsi.attrs` — tile specifications and metadata
- **In-place mutation**: Almost all `zs.pp.*`, `zs.tl.*`, `zs.seg.*`, and `zs.io.*` calls mutate `wsi` in place and return `None` (pass `key_added=...` to customize output keys).
- **Persistence**: Opening with `store="analysis.zarr"` and calling `wsi.write(overwrite=True)` saves derived shapes/tables/images. The `.zarr` store does **not** copy the raw WSI — keep the source slide path valid when reopening.
- **Model registry**: Models live in the separate `lazyslide_models` package (do **not** import `lazyslide.models`, which is deprecated).

## Agent Workflow Discipline

Follow these habits before writing or running expensive WSI pipelines:

1. **Inspect before assuming**:
   ```python
   print(wsi.properties)  # dimensions, mpp, bounds
   print(wsi.fetch.pyramids())  # available pyramid levels
   print("shapes:", list(wsi.shapes))
   print("tables:", list(wsi.tables))
   ```
   Never guess MPP from filenames. If `wsi.properties.mpp` is missing or invalid, ask the user for the true scanner MPP and pass `slide_mpp=...` to `zs.pp.tile_tissues`.
2. **Discover installed models programmatically** instead of guessing registry names:
   ```python
   from lazyslide_models import list_models

   list_models()  # all models
   list_models(
       "vision"
   )  # also: "multimodal", "segmentation", "tile_prediction", "decision", "slide_encoder"
   ```
3. **Smoke-test fast**: Validate new pipelines on `zs.datasets.sample()` (or `gtex_artery()`, `gtex_small_intestine()`, `lung_carcinoma()`) with a small open model (e.g. `model="resnet50"`) before running gated foundation models on a full cohort.
4. **Visually verify QC**: Save headless PNGs of `zs.pl.tissue(wsi)` and `zs.pl.tiles(wsi)` and inspect them when possible to catch bad tissue masks, missing tiles, or misaligned annotations.
5. **Use checkpointing for long GPU jobs**: `feature_extraction`, `tile_prediction`, `tile_decision`, `virtual_stain`, and `seg.*` support `checkpoint="path/to/ckpt"` (with `checkpoint_mode="resume"`).

## Canonical Minimal Pipeline

```python
import lazyslide as zs

wsi = zs.open_wsi("slide.svs", store="slide.zarr")  # or zs.datasets.sample()

zs.pp.find_tissues(wsi, level=-1)
zs.pp.tile_tissues(wsi, tile_px=256, mpp=0.5)
zs.tl.feature_extraction(wsi, model="resnet50", batch_size=32)

# Stored at wsi.tables["resnet50_tiles"]
adata = wsi.tables["resnet50_tiles"]

zs.pl.tiles(wsi, feature_key="resnet50", color=["0", "1"])
wsi.write(overwrite=True)
```

## Task Routing & References

Load only the reference file(s) needed for the current task:

| Task | Key APIs | Reference |
|---|---|---|
| Open slides, tissue detection, tiling, MPP, tile graphs, batch cohorts | `zs.open_wsi`, `zs.pp.find_tissues`, `zs.pp.tile_tissues`, `zs.pp.tile_graph`, `zs.tl.tissue_props`, `zs.agg_wsi` | [references/preprocessing.md](references/preprocessing.md) |
| Model zoo, feature extraction, aggregation, tile/feature prediction, checkpointing, gated HF models | `lazyslide_models.list_models`, `zs.tl.feature_extraction`, `zs.tl.feature_aggregation`, `zs.tl.tile_prediction`, `zs.tl.feature_prediction` | [references/features-and-models.md](references/features-and-models.md) |
| Virtual staining (H&E → multiplex markers / virtual RGB stains) & synthetic tile generation | `zs.tl.virtual_stain`, `zs.tl.image_generation` | [references/virtual-staining.md](references/virtual-staining.md) |
| Structured decision models (Choice, YesNo, Score, multi-question panels, cascaded `tile_mask`) | `zs.tl.tile_decision` | [references/decision-models.md](references/decision-models.md) |
| Cell, tissue, semantic, artifact, and zero-shot segmentation; QuPath/GeoJSON/NDPA I/O; metrics | `zs.seg.cells`, `zs.seg.cell_types`, `zs.seg.tissue`, `zs.seg.semantic`, `zs.seg.artifact`, `zs.seg.zero_shot`, `zs.io.*`, `zs.metrics.*` | [references/segmentation.md](references/segmentation.md) |
| Vision-language zero-shot tile/slide scoring, text search, slide captioning | `zs.tl.text_embedding`, `zs.tl.text_image_similarity`, `zs.tl.zero_shot_score`, `zs.tl.slide_caption` | [references/vision-language.md](references/vision-language.md) |
| Spatial features/domains, RNA linking, SpatialData layout, scanpy/squidpy handoff | `zs.tl.spatial_features`, `zs.tl.spatial_domain`, `zs.tl.tile_shaper`, `zs.tl.RNALinker` | [references/spatial-and-scverse.md](references/spatial-and-scverse.md) |
| Plotting, headless visual QC PNGs, common errors & troubleshooting | `zs.pl.tissue`, `zs.pl.tiles`, `zs.pl.annotations`, `zs.pl.WSIViewer` | [references/plotting-and-qc.md](references/plotting-and-qc.md) |

## Common Traps

- **Deprecated module**: Use `from lazyslide_models import list_models, MODEL_REGISTRY`, not `lazyslide.models`.
- **Feature key naming**: Default output of `feature_extraction(wsi, "uni", tile_key="tiles")` is `wsi.tables["uni_tiles"]`. Many downstream APIs accept short `feature_key="uni"` and append `_{tile_key}`, but passing `key_added="my_key"` stores **literally** `"my_key"` (no automatic suffix).
- **Tile/feature row mismatch**: Never filter or overwrite `wsi.shapes["tiles"]` after extracting features for it; rows are aligned by index. Create a new `tile_key` instead.
- **`overlap` vs `stride_px`**: Specify one or the other in `zs.pp.tile_tissues`, never both.
- **Reproducibility of `find_tissues`**: `level="auto"` picks a pyramid level based on available RAM; pass an explicit `level` (e.g. `level=-1`) for deterministic pipelines.
- **Optional dependencies**: Extra model deps (`transformers`, `open-clip-torch`, `einops`) live in `pip install "lazyslide[models]"`; scanpy/igraph live in `pip install "lazyslide[all]"`.
- **Gated HuggingFace models**: Models like UNI, Virchow, Prov-GigaPath, CONCH, DeepSpot-M require requesting access on Hugging Face and running `hf auth login` (or setting `HF_HUB_OFFLINE=1` with a pre-populated `HF_HOME` cache on HPC compute nodes).
- **Apple Silicon (MPS)**: Set `PYTORCH_ENABLE_MPS_FALLBACK=1` if an op is unsupported on MPS, or pass `device="cpu"` explicitly.
