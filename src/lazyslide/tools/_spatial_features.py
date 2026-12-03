import numpy as np
from scipy import sparse
from wsidata import WSIData

from lazyslide._const import Key


def spatial_features(
    wsi: WSIData,
    feature_key: str,
    method: str = "smoothing",
    tile_key: str = Key.tiles,
    graph_key: str | None = None,
    layer_key: str = "spatial_features",
):
    """
    Integrate :term:`spatial tile graph` context with :term:`vision model` :term:`features` using :term:`spatial feature smoothing`.

    Parameters
    ----------
    wsi : :class:`WSIData <wsidata.WSIData>`
        The WSIData object.
    feature_key : str
        The feature key.
    method : str, default: 'smoothing'
        The method used for :term:`spatial feature smoothing`. Currently, only 'smoothing' is supported.
    tile_key : str, default: 'tiles'
        The key of the tiles in the :bdg-danger:`shapes` slot.
    graph_key : str, optional
        The graph key. If None, defaults to '{tile_key}_graph'.
    layer_key : str, default: 'spatial_features'
        The key for the output layer in the feature table.

    Returns
    -------
    None
        The transformed feature will be added to the :code:`spatial_features` layer of the feature AnnData.

    Examples
    --------

    .. code-block:: python

        >>> import lazyslide as zs
        >>> wsi = zs.datasets.sample()
        >>> zs.pp.find_tissues(wsi)
        >>> zs.pp.tile_tissues(wsi, 256, mpp=0.5)
        >>> zs.tl.feature_extraction(wsi, "resnet50")
        >>> zs.pp.tile_graph(wsi)
        >>> zs.tl.spatial_features(wsi, "resnet50")
        >>> wsi["resnet50_tiles"].layers["spatial_features"]

    """
    if method != "smoothing":
        raise ValueError(
            f"Unknown method '{method}'. Only 'smoothing' is currently supported."
        )

    # Get the spatial connectivity
    try:
        if graph_key is None:
            graph_key = f"{tile_key}_graph"
        A = wsi.tables[graph_key].obsp["spatial_connectivities"]
    except KeyError:
        raise ValueError(
            "The tile graph is needed to transform feature with spatial smoothing. Please run `pp.tile_graph` first."
        )
    feature_key = wsi._check_feature_key(feature_key, tile_key)
    feature_X = wsi.tables[feature_key].X

    if sparse.issparse(A):
        A = A + sparse.diags(1.0 - A.diagonal(), format="csr")
        norms = np.asarray(np.abs(A).sum(axis=1)).ravel()
        inv_norms = np.divide(
            1.0, norms, out=np.zeros_like(norms, dtype=float), where=norms != 0
        )
        A_norm = sparse.diags(inv_norms) @ A
    else:
        A = np.array(A, dtype=float, copy=True)
        np.fill_diagonal(A, 1.0)
        norms = np.sum(np.abs(A), axis=1, keepdims=True)
        A_norm = np.divide(A, norms, out=np.zeros_like(A), where=norms != 0)

    A_spatial = A_norm @ feature_X
    if sparse.issparse(A_spatial):
        A_spatial = A_spatial.toarray()
    wsi.tables[feature_key].layers[layer_key] = np.asarray(A_spatial)
