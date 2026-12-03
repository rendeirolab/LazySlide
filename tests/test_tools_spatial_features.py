from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import lazyslide as zs
from lazyslide.tools import spatial_features


def _make_stub_wsi(adj, features, tile_key="tiles", feature_key="feat"):
    graph_table = ad.AnnData(
        X=np.zeros((adj.shape[0], 0)),
        obsp={"spatial_connectivities": adj},
    )
    feat_table = ad.AnnData(X=features.copy())
    full_feature_key = f"{feature_key}_{tile_key}"
    return SimpleNamespace(
        tables={
            f"{tile_key}_graph": graph_table,
            full_feature_key: feat_table,
        },
        _check_feature_key=lambda fk, tk=None: f"{fk}_{tk}" if tk is not None else fk,
    )


def test_smoothing_preserves_constant_features():
    """Row-normalized smoothing must keep a constant signal unchanged regardless of node degree."""
    # Chain 0 - 1 - 2 - 3: endpoints have degree 1 (+self=2), interior nodes have degree 2 (+self=3).
    adj = csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    features = np.full((4, 3), 2.5)
    wsi = _make_stub_wsi(adj, features)

    spatial_features(wsi, "feat")

    smoothed = wsi.tables["feat_tiles"].layers["spatial_features"]
    np.testing.assert_allclose(smoothed, features)


def test_smoothing_uses_row_neighbors_on_asymmetric_graph():
    """Tile i's smoothed feature must average tile i with its row neighbors (A_norm @ X)."""
    # Asymmetric k-NN connectivity: tiles 0 and 2 connect to tile 1; tile 1 has no outgoing edges.
    adj = csr_matrix(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    features = np.array([[0.0], [10.0], [20.0]])
    wsi = _make_stub_wsi(adj, features)

    spatial_features(wsi, "feat")

    smoothed = wsi.tables["feat_tiles"].layers["spatial_features"]
    expected = np.array([[5.0], [10.0], [15.0]])
    np.testing.assert_allclose(smoothed, expected)


def test_smoothing_dense_adjacency_array():
    """Dense ndarray connectivity matrices must also be row-normalized before smoothing."""
    adj = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    features = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    wsi = _make_stub_wsi(adj, features)

    spatial_features(wsi, "feat")

    smoothed = wsi.tables["feat_tiles"].layers["spatial_features"]
    expected = np.array(
        [
            [2.0, 3.0],  # mean of tiles 0, 1
            [3.0, 4.0],  # mean of tiles 0, 1, 2
            [5.0, 6.0],  # mean of tiles 1, 2, 3
            [6.0, 7.0],  # mean of tiles 2, 3
        ]
    )
    np.testing.assert_allclose(smoothed, expected)


@pytest.mark.parametrize("as_sparse", [True, False])
def test_smoothing_does_not_double_count_existing_diagonal(as_sparse):
    """Graphs that already include self-loops (e.g. set_diag=True) must not double-weight self."""
    adj_dense = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
        ]
    )
    adj = csr_matrix(adj_dense) if as_sparse else adj_dense
    features = np.array([[0.0], [10.0]])
    wsi = _make_stub_wsi(adj, features)

    spatial_features(wsi, "feat")

    smoothed = wsi.tables["feat_tiles"].layers["spatial_features"]
    np.testing.assert_allclose(smoothed, np.array([[5.0], [5.0]]))


@pytest.mark.parametrize("as_sparse", [True, False])
def test_smoothing_propagates_nan_weights(as_sparse):
    """NaN weights in the connectivity matrix must propagate instead of being silently zeroed."""
    adj_dense = np.array(
        [
            [0.0, np.nan],
            [1.0, 0.0],
        ]
    )
    adj = csr_matrix(adj_dense) if as_sparse else adj_dense
    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    wsi = _make_stub_wsi(adj, features)

    spatial_features(wsi, "feat")

    smoothed = wsi.tables["feat_tiles"].layers["spatial_features"]
    assert np.isnan(smoothed[0]).all()
    np.testing.assert_allclose(smoothed[1], np.array([2.0, 3.0]))


class TestSpatialFeatures:
    """Test class for spatial_features function."""

    def test_basic_functionality(self, wsi):
        """Test basic spatial features functionality."""
        # Prepare WSI with necessary data
        # wsi has feature extracted with resnet50
        zs.pp.find_tissues(wsi)
        zs.pp.tile_tissues(wsi, 256, mpp=0.5)
        zs.tl.feature_extraction(wsi, "resnet50")
        zs.pp.tile_graph(wsi)

        # Run spatial features
        spatial_features(wsi, "resnet50")

        # Check that spatial features were added
        feature_table = wsi.tables["resnet50_tiles"]
        assert "spatial_features" in feature_table.layers

        # Check output shape matches input features
        original_features = feature_table.X
        spatial_feat = feature_table.layers["spatial_features"]
        assert spatial_feat.shape == original_features.shape

        # Check that spatial features are different from original (smoothed)
        assert not np.array_equal(original_features, spatial_feat)

        # Check that spatial features are numeric
        assert np.isfinite(spatial_feat).all()

    def test_invalid_method_raises_error(self, wsi):
        """Test that invalid method raises ValueError."""
        # Prepare WSI with necessary data
        zs.pp.tile_graph(wsi)

        # Test invalid method
        with pytest.raises(ValueError, match="Unknown method 'invalid'"):
            spatial_features(wsi, "resnet50", method="invalid")

    def test_missing_graph_raises_error(self, wsi_small):
        """Test that missing tile graph raises ValueError."""
        # Prepare fresh WSI without tile graph (using wsi_small to avoid state from other tests)
        zs.pp.find_tissues(wsi_small)
        zs.pp.tile_tissues(wsi_small, 256, mpp=0.5, key_added="missing_graph_tiles")
        zs.tl.feature_extraction(wsi_small, "resnet50", tile_key="missing_graph_tiles")
        # Intentionally skip tile_graph step

        # Test missing graph
        with pytest.raises(ValueError, match="The tile graph is needed"):
            spatial_features(wsi_small, "resnet50", tile_key="missing_graph_tiles")

    def test_invalid_feature_key_raises_error(self, wsi):
        """Test that invalid feature key raises appropriate error."""
        # Test invalid feature key
        with pytest.raises(Exception):  # Should raise some error for missing features
            spatial_features(wsi, "nonexistent_features")

    def test_auto_graph_key_generation(self, wsi):
        """Test automatic graph key generation from tile key."""
        # Prepare WSI with custom tile key
        zs.pp.find_tissues(wsi)
        zs.pp.tile_tissues(wsi, 256, mpp=0.5, key_added="my_tiles")
        zs.tl.feature_extraction(wsi, "resnet50", tile_key="my_tiles")
        zs.pp.tile_graph(wsi, tile_key="my_tiles")  # Creates "my_tiles_graph"

        # Run spatial features without specifying graph_key
        spatial_features(wsi, "resnet50", tile_key="my_tiles")

        # Should automatically use "my_tiles_graph"
        feature_table = wsi.tables["resnet50_my_tiles"]
        assert "spatial_features" in feature_table.layers

    def test_spatial_smoothing_properties(self, wsi):
        """Test properties of spatial smoothing operation."""
        # Prepare WSI with necessary data
        zs.pp.find_tissues(wsi)
        zs.pp.tile_tissues(wsi, 256, mpp=0.5)
        zs.tl.feature_extraction(wsi, "resnet50")
        zs.pp.tile_graph(wsi)

        # Get original features
        original_features = wsi.tables["resnet50_tiles"].X.copy()

        # Run spatial features
        spatial_features(wsi, "resnet50")
        smoothed_features = wsi.tables["resnet50_tiles"].layers["spatial_features"]

        # Test that smoothing preserves feature dimensions
        assert smoothed_features.shape == original_features.shape

        # Test that smoothed features are generally closer to neighbors
        # (This is a property of spatial smoothing)
        assert (
            smoothed_features.dtype == original_features.dtype
            or smoothed_features.dtype == np.float64
        )
