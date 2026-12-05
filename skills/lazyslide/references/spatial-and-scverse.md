# Spatial Analysis, scverse Integration & Data Layout

## SpatialData Container Layout

`WSIData` is a `SpatialData` subclass. Always inspect keys explicitly before accessing them:

```python
print("shapes:", list(wsi.shapes))
print("tables:", list(wsi.tables))
print("images:", list(wsi.images))
print("attrs:", list(wsi.attrs))
```

Default output locations:

| Operation | Default Key | Collection |
|---|---|---|
| `zs.pp.find_tissues` | `tissues` | `wsi.shapes` |
| `zs.pp.tile_tissues` | `tiles` | `wsi.shapes` |
| `zs.seg.tissue` | `tissues` | `wsi.shapes` |
| `zs.seg.cells` | `cells` | `wsi.shapes` |
| `zs.seg.cells(..., extract_features=True)` | `cells_features` | `wsi.tables` |
| `zs.seg.cell_types` | `cell_types` | `wsi.shapes` |
| `zs.seg.semantic` | `anatomical_structures` | `wsi.shapes` |
| `zs.seg.artifact` | `artifacts` | `wsi.shapes` |
| `zs.io.load_annotations` | `annotations` | `wsi.shapes` |
| `zs.tl.feature_extraction` | `{model}_{tile_key}` | `wsi.tables` |
| `zs.tl.feature_aggregation` | `agg_slide` / `agg_{agg_by}` | inside feature `AnnData` |
| `zs.tl.tile_shaper` | `domain_shapes` | `wsi.shapes` |

## Spatial Smoothing & Spatial Domains

Build a tile graph, optionally smooth features spatially, cluster into spatial domains, and convert domains into polygons:

```python
import lazyslide as zs

zs.pp.tile_graph(wsi, n_neighs=6, tile_key="tiles")

# Spatially smoothed features -> stored in adata.layers["spatial_features"]
zs.tl.spatial_features(
    wsi,
    feature_key="uni",
    method="smoothing",
    tile_key="tiles",
    layer_key="spatial_features",
)

# Leiden clustering into spatial domains -> column "domain" on wsi.shapes["tiles"]
zs.tl.spatial_domain(
    wsi,
    feature_key="uni",
    tile_key="tiles",
    layer_key="spatial_features",
    resolution=0.3,
    key_added="domain",
)

# Dissolve tile domains into GeoDataFrame polygons -> wsi.shapes["domain_shapes"]
zs.tl.tile_shaper(wsi, groupby="domain", tile_key="tiles", key_added="domain_shapes")
```

Requires `scanpy` and `igraph` (`pip install "lazyslide[all]"`).

## Direct Scanpy / AnnData Handoff

Feature tables in `wsi.tables` are standard `AnnData` objects:

```python
import scanpy as sc

adata = wsi.tables["uni_tiles"]
sc.pp.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
sc.tl.leiden(adata, key_added="cluster")

# Copy cluster labels back onto tile shapes for spatial plotting
wsi.shapes["tiles"]["cluster"] = adata.obs["cluster"].values
zs.pl.tiles(wsi, color="cluster")
```

Never truncate or reorder `wsi.shapes["tiles"]` independently of `adata.obs` — keep row alignment intact.

## Linking Morphology to Transcriptomics (`RNALinker`)

`zs.tl.RNALinker(agg_features, others, gene_name=None)` links aggregated slide/tissue morphological features with bulk or spatial RNA expression tables (see `zs.tl.RNALinker` docstring for exact input shapes and methods).
