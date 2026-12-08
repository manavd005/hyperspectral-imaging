"""
Tests for Leakage-Free PCA Dimensionality Reduction (Task 5).
"""

import numpy as np
import pytest

from src.features.dimensionality import LeakageFreePCATransformer, PCAMode
from src.features.feature_matrix import FeatureMatrix
from src.features.spectral_features import FeatureMetadata


def _make_sample_feature_matrix(n_samples: int = 40, seed: int = 7) -> FeatureMatrix:
    rng = np.random.default_rng(seed)
    latent1 = rng.normal(0.0, 2.0, size=n_samples)
    latent2 = rng.normal(0.0, 1.0, size=n_samples)
    X = np.column_stack(
        [
            latent1 + 0.05 * rng.normal(size=n_samples),
            2.0 * latent1 + 0.05 * rng.normal(size=n_samples),
            latent2 + 0.05 * rng.normal(size=n_samples),
            -1.5 * latent2 + 0.05 * rng.normal(size=n_samples),
            0.01 * rng.normal(size=n_samples),
        ]
    )
    names = ["f1", "f2", "f3", "f4", "f5"]
    meta = [FeatureMetadata(name=n, category="test", unit="unit") for n in names]
    coords = np.column_stack([np.arange(n_samples), np.zeros(n_samples, dtype=np.int64)])
    return FeatureMatrix(
        X=X,
        feature_names=names,
        feature_metadata=meta,
        unavailable_features=[],
        coordinates=coords,
        pixel_indices=np.arange(n_samples),
    )


def test_pca_modes_component_selection_and_explained_variance():
    """Verify NONE, N_COMPONENTS, and VARIANCE_TARGET modes and separate raw features."""
    fm = _make_sample_feature_matrix(n_samples=50)
    raw_copy = np.copy(fm.X)

    # 1. No PCA
    t_none = LeakageFreePCATransformer(mode=PCAMode.NONE)
    res_none = t_none.fit_feature_matrix(fm).transform_feature_matrix(fm)
    assert res_none.is_applied is False
    assert res_none.transformed_data is None
    assert res_none.n_components_selected == 0

    # 2. Fixed number of components
    t_k2 = LeakageFreePCATransformer(mode=PCAMode.N_COMPONENTS, n_components=2)
    res_k2 = t_k2.fit_feature_matrix(fm).transform_feature_matrix(fm)
    assert res_k2.is_applied is True
    assert res_k2.transformed_data is not None
    assert res_k2.transformed_data.shape == (50, 2)
    assert res_k2.component_names == ["PC1", "PC2"]
    assert len(res_k2.full_explained_variance_ratio) == 5
    np.testing.assert_allclose(res_k2.full_cumulative_explained_variance[-1], 1.0, atol=1e-6)

    # 3. Variance target (95%)
    t_var = LeakageFreePCATransformer(mode=PCAMode.VARIANCE_TARGET, variance_target=0.95)
    res_var = t_var.fit_feature_matrix(fm).transform_feature_matrix(fm)
    assert res_var.is_applied is True
    assert res_var.cumulative_explained_variance[-1] >= 0.95
    assert res_var.n_components_selected < 5

    # Raw engineered features must remain completely unmodified
    np.testing.assert_array_equal(fm.X, raw_copy)


def test_pca_training_only_fitting_prevents_test_data_leakage():
    """Verify imputer, scaler, and PCA parameters depend ONLY on training data."""
    rng = np.random.default_rng(123)
    X_train = rng.normal(loc=1.0, scale=0.5, size=(30, 4))
    # Inject a NaN in training data to exercise training-only imputation
    X_train[0, 1] = np.nan

    # Two vastly different test sets (extreme shift & scale + NaNs)
    X_test_a = rng.normal(loc=1.0, scale=0.5, size=(15, 4))
    X_test_b = rng.normal(loc=500.0, scale=100.0, size=(15, 4))
    X_test_b[2, 1] = np.nan
    X_test_b[3, 0] = np.inf

    # Calling transform before fit must raise RuntimeError
    unfitted = LeakageFreePCATransformer(mode=PCAMode.N_COMPONENTS, n_components=2)
    with pytest.raises(RuntimeError):
        unfitted.transform(X_test_a)

    # Fit strictly on X_train
    tx_train_only = LeakageFreePCATransformer(mode=PCAMode.N_COMPONENTS, n_components=2, standardize=True)
    tx_train_only.fit(X_train)

    imp_before = tx_train_only.imputer_statistics_.copy()
    mean_before = tx_train_only.scaler_mean_.copy()
    scale_before = tx_train_only.scaler_scale_.copy()
    pca_mean_before = tx_train_only.pca_mean_.copy()
    comps_before = tx_train_only.pca_components_.copy()

    # Transform extreme test set B: fitted parameters MUST NOT change
    Z_test_b = tx_train_only.transform(X_test_b)
    assert Z_test_b is not None and Z_test_b.shape == (15, 2)
    assert np.all(np.isfinite(Z_test_b))

    np.testing.assert_array_equal(tx_train_only.imputer_statistics_, imp_before)
    np.testing.assert_array_equal(tx_train_only.scaler_mean_, mean_before)
    np.testing.assert_array_equal(tx_train_only.scaler_scale_, scale_before)
    np.testing.assert_array_equal(tx_train_only.pca_mean_, pca_mean_before)
    np.testing.assert_array_equal(tx_train_only.pca_components_, comps_before)

    # Verify fitting on combined train+test leaks test distribution and alters parameters
    tx_leaked = LeakageFreePCATransformer(mode=PCAMode.N_COMPONENTS, n_components=2, standardize=True)
    tx_leaked.fit(np.vstack([X_train, X_test_b]))
    assert not np.allclose(tx_leaked.scaler_mean_, mean_before)
    assert not np.allclose(tx_leaked.scaler_scale_, scale_before)


def test_pca_all_missing_feature_column_handled_consistently():
    """Verify an all-missing training column is explicitly recorded without dimension mismatch."""
    fm = _make_sample_feature_matrix(n_samples=30, seed=99)
    X_train = fm.X[:20].copy()
    X_test_with_nan = fm.X[20:].copy()
    X_test_with_vals = fm.X[20:].copy()

    # Make column 2 ("f3") completely missing in training data
    X_train[:, 2] = np.nan
    X_train[0, 2] = np.inf

    # Test sets differ wildly in column 2
    X_test_with_nan[:, 2] = np.nan
    X_test_with_vals[:, 2] = 9999.0

    tx = LeakageFreePCATransformer(mode=PCAMode.N_COMPONENTS, n_components=2, standardize=True)
    tx.fit(X_train, feature_names=fm.feature_names)

    # Dimensions & feature names preserved
    assert tx.n_features_in_ == 5
    assert tx.feature_names_in_ == fm.feature_names
    assert tx.excluded_all_missing_features_ == ["f3"]
    assert "f3" in tx.excluded_all_missing_reasons_
    assert tx.pca_components_.shape == (2, 5)
    assert np.all(tx.pca_components_[:, 2] == 0.0)
    assert np.isnan(tx.imputer_statistics_[2])
    assert np.isnan(tx.scaler_mean_[2])

    # Input dimension consistency enforced on transform
    with pytest.raises(ValueError, match="Feature count mismatch"):
        tx.transform(X_test_with_nan[:, [0, 1, 3, 4]])

    # Transform remains dimensionally consistent and invariant to all-missing column values
    z_nan = tx.transform(X_test_with_nan)
    z_val = tx.transform(X_test_with_vals)
    assert z_nan.shape == (10, 2)
    assert np.all(np.isfinite(z_nan))
    np.testing.assert_allclose(z_nan, z_val)

    # FeatureMatrix wrapper preserves metadata and records excluded all-missing feature
    fm_train = fm.select_features(fm.feature_names)
    fm_train.X[:, 2] = np.nan
    pca_res = tx.transform_feature_matrix(fm_train)
    assert pca_res.feature_names == fm.feature_names
    assert pca_res.components_loadings.shape == (2, 5)
    assert pca_res.excluded_all_missing_features == ["f3"]
    assert "Group-aware" in pca_res.leakage_notice or "group-aware" in pca_res.leakage_notice

    # All columns completely missing should still fail cleanly
    with pytest.raises(ValueError, match="all feature columns"):
        LeakageFreePCATransformer(mode=PCAMode.N_COMPONENTS, n_components=1).fit(
            np.full((10, 3), np.nan)
        )
