# Plotting, Headless Visual QC & Troubleshooting

## Headless Visual QC Pattern (Recommended for Agents)

When running on a server/HPC or verifying a pipeline autonomously, render plots with the `Agg` backend and save PNGs so you (or the user) can visually inspect masks, tiles, and predictions:

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lazyslide as zs

fig, ax = plt.subplots(figsize=(6, 6))
zs.pl.tissue(wsi, tissue_key="tissues", show_contours=True, show_id=True, ax=ax)
fig.savefig("qc_tissue.png", dpi=150, bbox_inches="tight")
plt.close(fig)
```

## Plotting APIs

### Tissue Overview
```python
zs.pl.tissue(wsi, tissue_key="tissues", tissue_id=None, zoom=None)
```

### Tiles (Shapes, Tile Columns, or Feature Tables)
```python
# Tile grid only
zs.pl.tiles(wsi, tile_key="tiles", linewidth=0.5)

# Color by a column on wsi.shapes["tiles"] (omit feature_key)
zs.pl.tiles(wsi, color="tissue_id", palette="tab10")

# Color by feature dimensions in wsi.tables["uni_tiles"]
zs.pl.tiles(wsi, feature_key="uni", color=["0", "1"], cmap="viridis")

# Zoom to a single tissue or level-0 bounding box (xmin, xmax, ymin, ymax)
zs.pl.tiles(wsi, tissue_id=0, color="domain")
zs.pl.tiles(wsi, zoom=(10_000, 20_000, 5_000, 15_000), color="domain")
```

### Annotations & Segmentation Polygons
```python
zs.pl.annotations(wsi, key="cells", color="cell_type", fill=True, alpha=0.6)
```

### Publication-Quality Export
Match `target_dpi` to `fig.savefig(..., dpi=...)` so the underlying WSI image is fetched at matching resolution:

```python
fig, ax = plt.subplots(figsize=(6, 6))
zs.pl.tiles(wsi, feature_key="uni", color="0", target_dpi=300, ax=ax)
fig.savefig("figure.png", dpi=300, bbox_inches="tight")
plt.close(fig)
```

## Troubleshooting Quick Reference

| Symptom | First check & fix |
|---|---|
| **Slide won't open** | Test `zs.open_wsi(path)` alone; check format reader support (OpenSlide, tifffile, BioFormats, cuCIM) and file permissions/truncation. |
| **Missing or zero MPP** | Inspect `wsi.properties`. Do not guess from filename; obtain true MPP from scanner metadata and pass `slide_mpp=...` to `zs.pp.tile_tissues`. |
| **Zero tissues or zero tiles** | Plot `zs.pl.tissue(wsi)` to check masks. Try `method="entropy"`, lower `min_tissue_area`, or test `zs.pp.tile_tissues(..., background_filter=False)`. |
| **Model download / 401 / 403** | Gated HF model: request access on HF, run `hf auth login`, check `HF_HOME`. Offline node: pre-download on login node and set `HF_HUB_OFFLINE=1`. |
| **CUDA / RAM OOM** | Lower `batch_size`, set `num_workers=0`, enable `amp=True`, or pass `low_memory=True` in `zs.seg.cells`. Restart Python after CUDA OOM. |
| **KeyError on feature/shape** | Print `list(wsi.shapes)` and `list(wsi.tables)`. Remember default feature key is `{model}_{tile_key}`, whereas `key_added` is literal. |
| **Feature/tile row mismatch** | Tile table was modified after extraction. Re-extract features or restore the original tile table; never slice arrays to force lengths to match. |
| **Annotations shifted/mirrored** | Toggle `in_bounds=True` / `False` in `zs.io.load_annotations` or `zs.pl.annotations` and verify level-0 coordinates. |
| **Blank plot** | Plot shapes without `color` first; verify `tile_key`, `feature_key`, `tissue_id`, `zoom`, and `vmin`/`vmax`. |
| **Non-reproducible tissues** | Pass explicit `level=-1` (not `"auto"`) to `zs.pp.find_tissues`. |
