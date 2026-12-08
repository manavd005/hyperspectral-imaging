"""
Tests for Feature Matrix Construction, Coordinate/Cube Preservation, and Quality Validation.
"""

import numpy as np
import pytest

from src.data.cube import HyperspectralCube
from src.data.image_loader import create_synthetic_cube, load_multiband_tiff
from src.features.feature_matrix import (
    FeatureEngineeringConfig,
    FeatureMatrix,
    build_feature_matrix,
)
from src.features.spectral_features import FeatureMetadata
from src.features.validation import validate_feature_matrix
from src.vegetation import calculate_index_suite, create_vegetation_mask, extract_vegetation_pixels


def test_feature_matrix_dimensions_coordinates_and_metadata():
    """Verify matrix shape, coordinate exclusion from X, pixel mapping, and metadata."""
    cube = create_synthetic_cube(
        height=24,
        width=24,
        wavelengths=[450.0, 500.0, 550.0, 650.0, 705.0, 750.0, 800.0],
    )
    orig_cube_copy = np.copy(cube.cube)
    orig_wls_copy = np.copy(cube.wavelengths)

    index_results = calculate_index_suite(cube, tolerance_nm=20.0)
    mask_res = create_vegetation_mask(
        cube,
        ndvi_result=index_results["NDVI"],
        threshold=0.35,
        apply_cleanup=True,
    )
    orig_mask_copy = np.copy(mask_res.active_mask)

    veg_spectra, veg_coords = extract_vegetation_pixels(cube, mask_res.active_mask)
    n_veg = veg_spectra.shape[0]
    assert n_veg > 0

    fm = build_feature_matrix(
        cube=cube,
        vegetation_spectra=veg_spectra,
        vegetation_coords=veg_coords,
        vegetation_mask=mask_res.active_mask,
        index_results=index_results,
        preprocessing_provenance={"radiometric_status": "Unknown", "smoothing": False},
        config=FeatureEngineeringConfig(include_second_derivative=True),
    )

    # Shape checks:
    # 5 summary + 6 d1 + 5 d2 + 1 red_edge_slope + 4 available indices (NDVI, NDRE, GNDVI, SAVI) = 21
    assert fm.n_samples == n_veg
    assert fm.n_features == 21
    assert fm.X.shape == (n_veg, 21)
    assert fm.coordinates.shape == (n_veg, 2)
    np.testing.assert_array_equal(fm.coordinates, veg_coords)

    # Coordinates must NOT be included as predictive features by default
    df_pred = fm.to_dataframe(include_coordinates=False)
    assert "row" not in df_pred.columns
    assert "col" not in df_pred.columns
    assert list(df_pred.columns) == fm.feature_names

    # Reference coordinates included only when explicitly requested (e.g. CSV export)
    df_export = fm.to_dataframe(include_coordinates=True)
    assert list(df_export.columns[:2]) == ["row", "col"]

    # Row-to-pixel mapping check
    r0, c0 = fm.get_pixel_coordinate(0)
    assert (r0, c0) == (int(veg_coords[0, 0]), int(veg_coords[0, 1]))
    assert fm.pixel_indices[0] == r0 * cube.width + c0

    # Metadata completeness check
    meta_df = fm.metadata_dataframe(include_unavailable=True)
    assert "Feature" in meta_df.columns
    assert "Unit" in meta_df.columns
    assert "Source Wavelengths (nm)" in meta_df.columns
    assert "Calculation Method" in meta_df.columns
    unavail_names = {u.name for u in fm.unavailable_features}
    assert {"PRI", "NDWI", "reip_nm"}.issubset(unavail_names)

    # Original cube, wavelengths, and vegetation mask must be preserved unmodified for HybridSN
    assert fm.source_cube is not None
    np.testing.assert_array_equal(fm.source_cube.cube, orig_cube_copy)
    np.testing.assert_array_equal(fm.wavelengths, orig_wls_copy)
    np.testing.assert_array_equal(fm.vegetation_mask, orig_mask_copy)
    assert fm.preprocessing_provenance["radiometric_status"] == "Unknown"


def test_feature_validation_nan_inf_constant_duplicate_and_correlation():
    """Verify quality validation detects issues without automatically deleting features."""
    coords = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]], dtype=np.int64)
    f1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    f2_dup = np.array([1.0, 2.0, 3.0, 4.0, 5.0])       # Exact duplicate of f1 (r=1.0)
    f3_corr = np.array([2.0, 4.0, 6.0, 8.0, 10.01])    # Highly correlated with f1
    f4_const = np.array([0.5, 0.5, 0.5, 0.5, 0.5])     # Constant / zero-variance
    f5_bad = np.array([1.0, np.nan, np.inf, 2.0, 3.0]) # Contains NaN and Inf

    X = np.column_stack([f1, f2_dup, f3_corr, f4_const, f5_bad])
    names = ["f1", "f2_dup", "f3_corr", "f4_const", "f5_bad"]
    meta = [
        FeatureMetadata(name=n, category="test", unit="unit")
        for n in names
    ]
    unavail = [
        FeatureMetadata(
            name="missing_feat",
            category="red_edge",
            unit="nm",
            is_available=False,
            unavailability_reason="Insufficient spectral coverage.",
        )
    ]

    fm = FeatureMatrix(
        X=X,
        feature_names=names,
        feature_metadata=meta,
        unavailable_features=unavail,
        coordinates=coords,
        pixel_indices=np.arange(5),
    )

    report = validate_feature_matrix(fm, correlation_threshold=0.95)
    assert report.total_nan_count == 1
    assert report.total_inf_count == 1
    assert report.features_with_nan == ["f5_bad"]
    assert report.features_with_inf == ["f5_bad"]
    assert report.constant_features == ["f4_const"]
    assert len(report.duplicate_pairs) == 1
    assert report.duplicate_pairs[0].feature_a == "f1"
    assert report.duplicate_pairs[0].feature_b == "f2_dup"

    high_pairs = {(p.feature_a, p.feature_b) for p in report.high_correlation_pairs}
    assert ("f1", "f2_dup") in high_pairs
    assert ("f1", "f3_corr") in high_pairs
    assert len(report.unavailable_features) == 1

    # Features must NOT have been removed automatically
    assert fm.n_features == 5

    # Explicit feature selection should work cleanly while preserving coordinates
    reduced = fm.select_features(["f1", "f5_bad"])
    assert reduced.n_features == 2
    assert reduced.feature_names == ["f1", "f5_bad"]
    np.testing.assert_array_equal(reduced.coordinates, coords)


def test_end_to_end_on_sample_drone_cube():
    """Verify Task 5 pipeline on sample_data/multiband_drone_cube.tif."""
    cube = load_multiband_tiff("sample_data/multiband_drone_cube.tif")
    index_results = calculate_index_suite(cube, tolerance_nm=20.0)
    mask_res = create_vegetation_mask(cube, ndvi_result=index_results["NDVI"], threshold=0.35, apply_cleanup=True)
    veg_spectra, veg_coords = extract_vegetation_pixels(cube, mask_res.active_mask)

    # Explicit verification: sample_data/multiband_drone_cube.tif has NDVI ~0.73-0.79 across all 64x64 pixels
    assert int(np.sum(mask_res.active_mask)) == 4096
    assert veg_spectra.shape[0] == 4096

    fm = build_feature_matrix(
        cube=cube,
        vegetation_spectra=veg_spectra,
        vegetation_coords=veg_coords,
        vegetation_mask=mask_res.active_mask,
        index_results=index_results,
    )

    assert fm.n_samples == int(np.sum(mask_res.active_mask)) == 4096
    assert fm.n_features == 16  # 5 summary + 6 d1 + 1 red_edge_slope + 4 valid indices
    unavail_names = {u.name for u in fm.unavailable_features}
    assert {"PRI", "NDWI", "reip_nm"}.issubset(unavail_names)
    assert fm.source_cube is cube
    assert np.all(mask_res.active_mask[fm.coordinates[:, 0], fm.coordinates[:, 1]])
    np.testing.assert_array_equal(fm.pixel_indices, fm.coordinates[:, 0] * cube.width + fm.coordinates[:, 1])


def test_feature_matrix_partial_vegetation_mask_excludes_background_and_aligns_coords():
    """Verify background pixels are excluded and every feature row maps to its exact source pixel."""
    h, w = 12, 12
    wls = np.array([550.0, 665.0, 705.0, 750.0, 800.0], dtype=np.float64)
    data = np.zeros((h, w, len(wls)), dtype=np.float32)

    # Soil/background everywhere (NDVI ~ 0.05 < 0.35)
    data[:, :, :] = np.array([0.20, 0.22, 0.23, 0.24, 0.25], dtype=np.float32)

    # Dense canopy patch in rows 2..7, cols 4..10 (6x6 = 36 pixels) with spatially varying NIR
    for r in range(2, 8):
        for c in range(4, 10):
            nir_val = 0.50 + 0.01 * r + 0.005 * c
            data[r, c, :] = np.array([0.12, 0.05, 0.25, 0.45, nir_val], dtype=np.float32)

    cube = HyperspectralCube(cube=data, wavelengths=wls, radiometric_status="Raw/Digital Number")
    index_results = calculate_index_suite(cube, tolerance_nm=20.0)
    mask_res = create_vegetation_mask(cube, ndvi_result=index_results["NDVI"], threshold=0.35, apply_cleanup=False)
    veg_spectra, veg_coords = extract_vegetation_pixels(cube, mask_res.active_mask)

    assert int(np.sum(mask_res.active_mask)) == 36
    assert veg_spectra.shape[0] == 36

    fm = build_feature_matrix(
        cube=cube,
        vegetation_spectra=veg_spectra,
        vegetation_coords=veg_coords,
        vegetation_mask=mask_res.active_mask,
        index_results=index_results,
    )

    assert fm.n_samples == 36
    assert fm.n_samples < cube.height * cube.width
    mean_col_idx = fm.feature_names.index("spec_mean")
    for row_i in range(fm.n_samples):
        r, c = fm.get_pixel_coordinate(row_i)
        assert mask_res.active_mask[r, c]
        assert fm.pixel_indices[row_i] == r * cube.width + c
        np.testing.assert_allclose(fm.X[row_i, mean_col_idx], np.mean(cube.cube[r, c, :]), rtol=1e-6)


def test_feature_matrix_rejects_background_or_mismatched_coordinates():
    """Verify build_feature_matrix rejects background coordinates or mask mismatches."""
    wls = np.array([550.0, 665.0, 705.0, 750.0, 800.0])
    data = np.ones((6, 6, 5), dtype=np.float32) * 0.2
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    mask = np.zeros((6, 6), dtype=bool)
    mask[1:3, 1:3] = True  # 4 vegetation pixels

    # Passing a background coordinate (0, 0) where mask is False must raise ValueError
    bad_coords = np.array([[0, 0], [1, 1], [1, 2], [2, 1]], dtype=np.int64)
    bad_spectra = cube.cube[bad_coords[:, 0], bad_coords[:, 1], :]
    with pytest.raises(ValueError, match="Background"):
        build_feature_matrix(
            cube=cube,
            vegetation_spectra=bad_spectra,
            vegetation_coords=bad_coords,
            vegetation_mask=mask,
        )

    # Passing incomplete subset relative to mask must raise ValueError
    partial_coords = np.array([[1, 1], [1, 2]], dtype=np.int64)
    partial_spectra = cube.cube[partial_coords[:, 0], partial_coords[:, 1], :]
    with pytest.raises(ValueError, match="does not match vegetation mask"):
        build_feature_matrix(
            cube=cube,
            vegetation_spectra=partial_spectra,
            vegetation_coords=partial_coords,
            vegetation_mask=mask,
        )
