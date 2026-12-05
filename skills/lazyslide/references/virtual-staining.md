# Virtual Staining

`zs.tl.virtual_stain` translates H&E tiles into multiplexed marker images or virtual RGB stains and stores the result as SpatialData raster image(s) in `wsi.images`.

## Discovering Virtual Staining Models

```python
from lazyslide_models import list_models

list_models("style_transfer")
list_models("tile_prediction")
```

## Three Output Modes (Determined by Model Kind)

What `zs.tl.virtual_stain` produces depends on the model protocol, not its string name:

1. **Tile prediction model** (e.g. `"rosie"`): predicts one value per marker per tile → stores a coarse multi-channel `float32` image (1 pixel per tile) at `wsi.images[image_key]` with marker names on the channel axis.
2. **Marker map model** (e.g. GigaTIME): predicts per-pixel marker intensities → stitches tiles into one multi-channel image, blending overlapping regions.
3. **Virtual stain model**: predicts one or more RGB stains per pixel → stores each stain as its own RGB image under `wsi.images[f"{image_key}_{stain}"]`.

## Basic Usage

```python
import lazyslide as zs

zs.pp.find_tissues(wsi, level=-1)
zs.pp.tile_tissues(wsi, tile_px=256, mpp=0.5)

zs.tl.virtual_stain(
    wsi,
    model="rosie",
    image_key="rosie_markers",
    tile_key="tiles",
    canvas="tiles",  # "tiles" (tight tile bbox, low RAM) or "slide" (full slide extent)
    postprocess=False,  # keep False for quantitative analysis; True for ROSIE uint8 display stretch
    batch_size=32,
    device="cuda",
    amp=True,
    checkpoint="rosie.ckpt",
    checkpoint_mode="resume",
)

# Inspect generated image(s) and channel names
print(list(wsi.images))
img = wsi.images["rosie_markers"]
print(img.coords["c"].values)
```

## Key Options & Gotchas

- **`canvas="tiles"` vs `canvas="slide"`**: `"slide"` (default) allocates a full-slide canvas, which can be huge for sparse tissue biopsies. Use `canvas="tiles"` to allocate only the bounding box covered by `tile_key`; LazySlide attaches a `Scale` + `Translation` transform so it still aligns in global level-0 slide coordinates.
- **`postprocess` (ROSIE only)**: `postprocess=True` contrast-stretches each channel into `uint8` (90th percentile → 0, 99.9th → 255) for visualization. Keep `postprocess=False` for quantitative analysis or when processing chunks to normalize globally afterward.
- **Checkpointing & persistence**: When `checkpoint` is set, the checkpoint directory backs the memmap image until `wsi.write(overwrite=True)` persists it to the `.zarr` store — do not delete the checkpoint directory before calling `wsi.write()`.
- **Synthetic tile generation**: For generating synthetic histology tiles rather than whole-slide virtual stains, use `zs.tl.image_generation(wsi, model="cytosyn", prompt_tiles=slice(0, 4), num_images_per_tiles=2, seed=0)`, which returns a `list[PIL.Image.Image]`.
