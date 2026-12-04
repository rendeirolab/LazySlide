# Segmentation, Annotations I/O & Metrics

## Tissue Segmentation (Learned)

Use when threshold-based `zs.pp.find_tissues` struggles with pale staining or artifacts:

```python
zs.seg.tissue(
    wsi,
    model="pathprofiler",
    threshold=0.5,
    min_area=0.001,
    detect_holes=True,
    key_added="tissues",
)
```

## Cell Segmentation & Cell Typing

Prepare tiles at the model's expected resolution (commonly 512 px @ 0.5 mpp for 20× or 0.25 mpp for 40×):

```python
zs.pp.tile_tissues(wsi, tile_px=512, mpp=0.5)

# Cell instance segmentation -> wsi.shapes["cells"]
zs.seg.cells(
    wsi,
    model="instanseg",         # e.g. "instanseg", "cellpose", "histoplus", "nulite"
    tile_key="tiles",
    batch_size=4,
    overlap_ownership=False,   # set True when using overlapping tiles to reduce duplicates
    extract_features=False,    # True on compatible ViTs (e.g. histoplus) -> wsi.tables["cells_features"]
    low_memory=False,          # True to lower RAM when extracting per-cell features
    checkpoint=None,
    key_added="cells",
)

# Cell-type segmentation -> wsi.shapes["cell_types"]
zs.seg.cell_types(wsi, model="nulite", tile_key="tiles", key_added="cell_types")
```

- `nulite` and `histoplus` support 20× and 40× modes and infer magnification from the tile spec when possible (or pass `magnification=...`).
- For OOM during cell segmentation: set `batch_size=1, num_workers=0, low_memory=True`.

## Semantic & Artifact Segmentation

Use overlapping tiles (`overlap=0.25`) so Gaussian blending (`mode="gaussian"`) avoids visible tile-grid seams:

```python
zs.pp.tile_tissues(wsi, tile_px=512, mpp=1.5, overlap=0.25, key_added="seg_tiles")

zs.seg.semantic(
    wsi,
    model=model,
    tile_key="seg_tiles",
    mode="gaussian",
    threshold=0.5,
    ignore_index=0,
    class_names=["background", "tumor", "stroma"],
    key_added="anatomical_structures",
)

# Artifact QC segmentation (default: GrandQC) -> wsi.shapes["artifacts"]
zs.seg.artifact(
    wsi,
    tile_key="seg_tiles",
    model="grandqc",
    variant="7x",
    threshold=0.8,
    key_added="artifacts",
)
```

## Zero-Shot Segmentation

Segment regions matching text prompts using a similarity table + SAM:

```python
zs.seg.zero_shot(
    wsi,
    prompts=["tumor", "lymphocytes"],
    table_key="...",           # similarity/feature table key
    tile_key="tiles",
    tissue_key="tissues",
    threshold="otsu",
    model="sam",
    key_added="zero_shot_segmentation",
)
```

## Importing & Exporting Annotations (QuPath, GeoJSON, NDPA)

```python
# Load GeoJSON / GeoDataFrame -> wsi.shapes["annotations"]
zs.io.load_annotations(
    wsi,
    "annotations.geojson",
    in_bounds=False,           # toggle if coordinates use bounded-image origin vs level-0 slide origin
    join_with="tissues",
    json_flatten="classification",
    key_added="annotations",
)

# Read Hamamatsu NDPA XML to GeoDataFrame
gdf = zs.io.read_ndpa(wsi, "slide.ndpi.ndpa")

# Export back to QuPath-compatible GeoJSON
zs.io.export_annotations(
    wsi,
    key="cells",
    classes="cell_type",
    format="qupath",
    file="cells_qupath.geojson",
)
```

If imported annotations appear shifted or mirrored, check `in_bounds=True` vs `False` against known tissue landmarks.

## Segmentation Metrics

`zs.metrics` provides semantic and instance evaluation utilities (ensure prediction and ground-truth masks share identical resolution, extent, and class mapping):

- Semantic: `zs.metrics.dice`, `zs.metrics.mean_iou`, `zs.metrics.precision`, `zs.metrics.recall`, `zs.metrics.f1_score`, `zs.metrics.accuracy`, `zs.metrics.sensitivity`, `zs.metrics.specificity`, `zs.metrics.get_semantic_stats`
- Instance / Panoptic: `zs.metrics.pq`, `zs.metrics.get_instance_stats`, `zs.metrics.SegmentationStats`
- Ranking: `zs.metrics.topk_score`
