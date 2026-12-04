# Preprocessing, Tiling, Storage & Cohorts

## Opening Slides & Persistence

```python
import lazyslide as zs

# Read-only / in-memory
wsi = zs.open_wsi("path/to/slide.svs")

# With persistent Zarr backing store (shapes, tables, images, attrs)
wsi = zs.open_wsi("path/to/slide.svs", store="path/to/slide.zarr")
# ... run steps ...
wsi.write(overwrite=True)
```

Inspect metadata before running any resolution-dependent step:

```python
print(wsi.properties)        # width, height, mpp, bounds, n_level
print(wsi.fetch.pyramids())  # level dimensions and downsamples
```

Built-in sample slides for smoke tests (downloaded & cached automatically):
- `zs.datasets.sample(with_data=True)`
- `zs.datasets.gtex_artery(with_data=True)`
- `zs.datasets.gtex_small_intestine(with_data=True)`
- `zs.datasets.lung_carcinoma(with_data=True)`

## Tissue Detection

Fast image-processing baseline (`wsi.shapes["tissues"]` by default):

```python
zs.pp.find_tissues(
    wsi,
    level=-1,                 # explicit level for reproducibility (default "auto")
    method="otsu",            # "otsu" or "entropy"
    min_tissue_area=0.001,    # fraction of slide area
    min_hole_area=1e-5,
    detect_holes=True,
    filter_artifacts=True,
    key_added="tissues",
)
```

If Otsu misses pale tissue or includes background, compare `method="entropy"` or learned segmentation (`zs.seg.tissue(wsi, model="pathprofiler", key_added="tissues_pp")`) under separate keys and inspect visually.

Compute geometric tissue statistics onto `wsi.shapes[tissue_key]`:

```python
zs.tl.tissue_props(wsi, tissue_key="tissues")
```

## Resolution, MPP & Tiling

Physical field of view is `tile_px * mpp` microns. Common nominal conventions (always verify against `wsi.properties.mpp`):

| Nominal magnification | Approx. MPP (µm/px) |
|---:|---:|
| 10× | 1.0 |
| 20× | 0.5 |
| 40× | 0.25 |

```python
zs.pp.tile_tissues(
    wsi,
    tile_px=256,              # int or (width, height)
    mpp=0.5,                  # target resolution
    slide_mpp=None,           # ONLY set if slide metadata lacks MPP and true MPP is known
    overlap=None,             # e.g. 0.25 for 25% overlap (do NOT combine with stride_px)
    stride_px=None,           # alternative to overlap
    edge=False,               # include partial edge tiles
    background_filter=True,
    background_fraction=0.3,  # max allowed background fraction
    tissue_key="tissues",     # set None to tile whole slide
    key_added="tiles",
)
```

- Always match `tile_px` and `mpp` to the downstream model's training resolution (e.g., 224 px @ 0.5 mpp for many 20× ViTs; 512 px @ 0.5 mpp for cell segmentation).
- If `tile_tissues` produces zero tiles, test `background_filter=False` to check whether tissue geometry or background filtering is responsible.

## Tile Spatial Graph

Build a neighbor graph over tiles (stored in `wsi.tables[table_key]` or graph metadata, used by `zs.tl.spatial_features` / `zs.tl.spatial_domain`):

```python
zs.pp.tile_graph(
    wsi,
    n_neighs=6,
    n_rings=1,
    delaunay=False,
    tile_key="tiles",
    table_key=None,
)
```

## Multi-Slide / Cohort Workflows

Process each slide independently with its own `.zarr` store and explicit output keys:

```python
from pathlib import Path
import lazyslide as zs

def process_slide(slide: Path, out_dir: Path) -> Path:
    store = out_dir / f"{slide.stem}.zarr"
    wsi = zs.open_wsi(slide, store=store)
    if "resnet50_tiles" in wsi.tables:
        return store  # already completed
    zs.pp.find_tissues(wsi, level=-1)
    zs.pp.tile_tissues(wsi, tile_px=256, mpp=0.5)
    zs.tl.feature_extraction(wsi, model="resnet50", batch_size=32)
    zs.tl.feature_aggregation(wsi, feature_key="resnet50", encoder="mean")
    wsi.write(overwrite=True)
    return store
```

- When parallelizing (Dask, Slurm, `multiprocessing`), pass **file paths**, never open `WSIData` objects across workers.
- Use `zs.agg_wsi(...)` (re-exported from `wsidata`) when aggregating across multiple slides into a cohort-level object.
