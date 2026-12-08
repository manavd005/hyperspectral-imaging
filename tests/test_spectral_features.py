"""
Tests for Spectral Features (Summary Stats, Non-Uniform Derivatives) and Red-Edge Features.
"""

import numpy as np
import pytest

from src.features.red_edge import compute_red_edge_slope, compute_reip, extract_red_edge_features
from src.features.spectral_features import (
    compute_first_derivative_features,
    compute_second_derivative_features,
    compute_spectral_summary_features,
    extract_spectral_features,
)


def test_spectral_summary_features_and_nan_inf_handling():
    """Verify per-pixel summary stats handle finite, NaN, Inf, and all-NaN pixels safely."""
    spectra = np.array(
        [
            [0.1, 0.2, 0.5, 0.4],
            [0.2, np.nan, np.inf, 0.6],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    wls = [450.0, 550.0, 650.0, 800.0]
    res = compute_spectral_summary_features(spectra, wls)

    assert res.feature_names == ["spec_mean", "spec_std", "spec_min", "spec_max", "spec_range"]
    assert res.data.shape == (3, 5)
    # Pixel 0: mean=0.3, min=0.1, max=0.5, range=0.4
    np.testing.assert_allclose(res.data[0, 0], 0.3)
    np.testing.assert_allclose(res.data[0, 2], 0.1)
    np.testing.assert_allclose(res.data[0, 3], 0.5)
    np.testing.assert_allclose(res.data[0, 4], 0.4)

    # Pixel 1: finite bands are [0.2, 0.6] -> mean=0.4, min=0.2, max=0.6, range=0.4
    np.testing.assert_allclose(res.data[1, 0], 0.4)
    np.testing.assert_allclose(res.data[1, 2], 0.2)
    np.testing.assert_allclose(res.data[1, 3], 0.6)
    np.testing.assert_allclose(res.data[1, 4], 0.4)

    # Pixel 2: all invalid -> all NaN (no silent 0 replacement)
    assert np.all(np.isnan(res.data[2]))


def test_derivatives_with_non_uniform_wavelengths():
    """Verify 1st and 2nd derivatives use exact non-uniform Δλ spacing."""
    # Non-uniform wavelengths: gaps are 10, 40, 25, 100 nm
    wls = np.array([500.0, 510.0, 550.0, 575.0, 675.0], dtype=np.float64)

    # Pixel 0: Linear R(λ) = 0.002 * λ - 0.5  -> d1 = 0.002 everywhere, d2 = 0.0 everywhere
    # Pixel 1: Quadratic R(λ) = 1e-4 * λ^2 - 0.05 * λ + 8 -> d2 = 2e-4 everywhere
    r0 = 0.002 * wls - 0.5
    r1 = 1e-4 * (wls ** 2) - 0.05 * wls + 8.0
    spectra = np.vstack([r0, r1])

    d1_res = compute_first_derivative_features(spectra, wls)
    assert d1_res.data.shape == (2, 4)
    np.testing.assert_allclose(d1_res.data[0], 0.002, rtol=1e-9)

    # Check individual interval derivative for quadratic on non-uniform spacing
    expected_d1_p1 = np.diff(r1) / np.diff(wls)
    np.testing.assert_allclose(d1_res.data[1], expected_d1_p1, rtol=1e-9)

    d2_res = compute_second_derivative_features(spectra, wls)
    assert d2_res.data.shape == (2, 3)
    np.testing.assert_allclose(d2_res.data[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(d2_res.data[1], 2e-4, rtol=1e-9)

    # Verify metadata tracks exact source wavelengths
    assert d1_res.metadata[1].source_wavelengths_nm == [510.0, 550.0]
    assert d2_res.metadata[0].source_wavelengths_nm == [500.0, 510.0, 550.0]


def test_derivatives_unavailable_when_wavelengths_missing():
    """Verify derivatives are marked unavailable if wavelength metadata is absent."""
    spectra = np.ones((4, 5), dtype=np.float64)
    res = extract_spectral_features(
        spectra,
        wavelengths=None,
        include_summary_stats=True,
        include_first_derivative=True,
        include_second_derivative=True,
    )
    assert res.data.shape == (4, 5)  # Only summary stats
    unavail_names = [u.name for u in res.unavailable_features]
    assert "spectral_first_derivative" in unavail_names
    assert "spectral_second_derivative" in unavail_names


def test_red_edge_slope_and_reip_coverage_checks():
    """Verify red-edge slope and REIP gating on coarse vs dense non-uniform spectra."""
    # Case 1: Coarse 7-band sample wavelengths [450, 500, 550, 650, 705, 750, 800]
    sample_wls = np.array([450.0, 500.0, 550.0, 650.0, 705.0, 750.0, 800.0])
    spectra_coarse = np.array([[0.05, 0.06, 0.12, 0.06, 0.25, 0.55, 0.60]])

    re_coarse = extract_red_edge_features(spectra_coarse, sample_wls)
    assert re_coarse.feature_names == ["red_edge_slope"]
    assert re_coarse.data.shape == (1, 1)
    assert np.isfinite(re_coarse.data[0, 0])
    assert any(u.name == "reip_nm" and not u.is_available for u in re_coarse.unavailable_features)

    # Case 2: Missing red-edge altogether (e.g. only blue/green/NIR 450, 550, 800)
    no_re_wls = np.array([450.0, 550.0, 800.0])
    re_missing = extract_red_edge_features(np.array([[0.05, 0.12, 0.60]]), no_re_wls)
    assert re_missing.data.shape == (1, 0)
    assert {u.name for u in re_missing.unavailable_features} == {"red_edge_slope", "reip_nm"}

    # Case 3: Dense non-uniform hyperspectral coverage across red-edge
    # Logistic/sigmoid transition centered exactly at 718.0 nm
    dense_wls = np.array([665.0, 678.0, 690.0, 702.0, 712.0, 724.0, 736.0, 748.0, 760.0])
    sigmoid_spec = 0.05 + 0.50 / (1.0 + np.exp(-(dense_wls - 718.0) / 8.0))
    re_dense = extract_red_edge_features(sigmoid_spec.reshape(1, -1), dense_wls)
    assert re_dense.feature_names == ["red_edge_slope", "reip_nm"]
    assert len(re_dense.unavailable_features) == 0
    reip_val = re_dense.data[0, 1]
    assert 714.0 <= reip_val <= 722.0


def test_radiometric_units_reflect_status_and_normalization():
    """Verify units and descriptions never claim reflectance on unknown, raw DN, or normalized cubes."""
    from src.data.image_loader import create_synthetic_cube
    from src.features.feature_matrix import FeatureEngineeringConfig, build_feature_matrix
    from src.preprocessing import NormalizationMethod, PreprocessingConfig, PreprocessingPipeline, RadiometricStatus
    from src.vegetation import calculate_index_suite, create_vegetation_mask, extract_vegetation_pixels

    wls = [450.0, 500.0, 550.0, 650.0, 705.0, 750.0, 800.0]

    # 1. Unknown radiometric status
    cube_unk = create_synthetic_cube(height=12, width=12, wavelengths=wls)
    cube_unk.radiometric_status = "Unknown"
    idx_unk = calculate_index_suite(cube_unk, tolerance_nm=20.0)
    mask_unk = create_vegetation_mask(cube_unk, ndvi_result=idx_unk["NDVI"], threshold=0.35)
    fm_unk = build_feature_matrix(cube_unk, vegetation_mask=mask_unk.active_mask, index_results=idx_unk)
    meta_unk = {m.name: m for m in fm_unk.feature_metadata}
    assert "uncalibrated" in meta_unk["spec_mean"].unit
    assert "uncalibrated" in meta_unk["d1_450_500nm"].unit
    assert "not calibrated reflectance" in meta_unk["d1_450_500nm"].description
    assert "not calibrated reflectance" in meta_unk["red_edge_slope"].description

    # 2. Raw/Digital Number status
    cube_dn = create_synthetic_cube(height=12, width=12, wavelengths=wls)
    cube_dn.radiometric_status = "Raw/Digital Number"
    fm_dn = build_feature_matrix(cube_dn, vegetation_mask=mask_unk.active_mask, index_results=idx_unk)
    meta_dn = {m.name: m for m in fm_dn.feature_metadata}
    assert meta_dn["spec_mean"].unit == "DN"
    assert meta_dn["d1_450_500nm"].unit == "DN/nm"
    assert meta_dn["red_edge_slope"].unit == "DN/nm"
    assert "not calibrated reflectance" in meta_dn["red_edge_slope"].description

    # 3. True unnormalized Reflectance status
    cube_ref = create_synthetic_cube(height=12, width=12, wavelengths=wls)
    cube_ref.radiometric_status = "Reflectance"
    fm_ref = build_feature_matrix(
        cube_ref,
        vegetation_mask=mask_unk.active_mask,
        index_results=idx_unk,
        config=FeatureEngineeringConfig(include_second_derivative=True),
    )
    meta_ref = {m.name: m for m in fm_ref.feature_metadata}
    assert meta_ref["spec_mean"].unit == "reflectance"
    assert meta_ref["d1_450_500nm"].unit == "reflectance/nm"
    assert meta_ref["d2_500nm"].unit == "reflectance/nm^2"
    assert meta_ref["red_edge_slope"].unit == "reflectance/nm"

    # 4. Normalized cube must NOT claim physical reflectance units even if preprocessed
    pipe_res = PreprocessingPipeline(
        PreprocessingConfig(
            normalization_method=NormalizationMethod.MIN_MAX,
            radiometric_status=RadiometricStatus.REFLECTANCE,
        )
    ).run(cube_ref)
    sp_norm, co_norm = extract_vegetation_pixels(pipe_res.processed_cube, mask_unk.active_mask)
    fm_norm = build_feature_matrix(
        pipe_res.processed_cube,
        vegetation_spectra=sp_norm,
        vegetation_coords=co_norm,
        vegetation_mask=mask_unk.active_mask,
        index_results=idx_unk,
        preprocessing_provenance=pipe_res.summary(),
    )
    meta_norm = {m.name: m for m in fm_norm.feature_metadata}
    assert "normalized" in meta_norm["spec_mean"].unit
    assert "normalized value/nm" == meta_norm["d1_450_500nm"].unit
    assert "not calibrated reflectance" in meta_norm["d1_450_500nm"].description
