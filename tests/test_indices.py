"""
Tests for Spectral Vegetation Indices Calculation Framework.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.vegetation.indices import (
    IndexStatus,
    build_index_availability_dataframe,
    calculate_gndvi,
    calculate_index_suite,
    calculate_ndre,
    calculate_ndvi,
    calculate_ndwi,
    calculate_pri,
    calculate_savi,
    compute_index_statistics,
)


@pytest.fixture
def synthetic_multispectral_cube():
    """Create a cube with known reflectance values across diagnostic wavelengths."""
    # 2x2 spatial, 7 spectral channels
    h, w, b = 2, 2, 7
    wls = [531.0, 550.0, 570.0, 665.0, 705.0, 800.0, 1240.0]

    data = np.zeros((h, w, b), dtype=np.float32)
    # R531: 0.10
    data[:, :, 0] = 0.10
    # GREEN (550nm): 0.15
    data[:, :, 1] = 0.15
    # R570: 0.08
    data[:, :, 2] = 0.08
    # RED (665nm): 0.05
    data[:, :, 3] = 0.05
    # RED_EDGE (705nm): 0.30
    data[:, :, 4] = 0.30
    # NIR (800nm): 0.60
    data[:, :, 5] = 0.60
    # SWIR (1240nm): 0.20
    data[:, :, 6] = 0.20

    return HyperspectralCube(cube=data, wavelengths=wls)


def test_calculate_ndvi_known_values(synthetic_multispectral_cube):
    """Verify NDVI calculation: (NIR - RED) / (NIR + RED) = (0.60 - 0.05) / (0.60 + 0.05) = 0.55 / 0.65 = 0.84615."""
    res = calculate_ndvi(synthetic_multispectral_cube)
    assert res.status == IndexStatus.AVAILABLE
    assert res.index_map is not None
    expected = (0.60 - 0.05) / (0.60 + 0.05)
    np.testing.assert_allclose(res.index_map, expected, rtol=1e-4)


def test_calculate_ndre_known_values(synthetic_multispectral_cube):
    """Verify NDRE calculation: (NIR - RE) / (NIR + RE) = (0.60 - 0.30) / (0.60 + 0.30) = 0.30 / 0.90 = 0.3333."""
    res = calculate_ndre(synthetic_multispectral_cube)
    assert res.status == IndexStatus.AVAILABLE
    assert res.index_map is not None
    expected = (0.60 - 0.30) / (0.60 + 0.30)
    np.testing.assert_allclose(res.index_map, expected, rtol=1e-4)


def test_calculate_gndvi_known_values(synthetic_multispectral_cube):
    """Verify GNDVI calculation: (NIR - GREEN) / (NIR + GREEN) = (0.60 - 0.15) / (0.60 + 0.15) = 0.45 / 0.75 = 0.60."""
    res = calculate_gndvi(synthetic_multispectral_cube)
    assert res.status == IndexStatus.AVAILABLE
    assert res.index_map is not None
    expected = (0.60 - 0.15) / (0.60 + 0.15)
    np.testing.assert_allclose(res.index_map, expected, rtol=1e-4)


def test_calculate_savi_known_values(synthetic_multispectral_cube):
    """Verify SAVI calculation: ((NIR - RED) / (NIR + RED + L)) * (1 + L) with L=0.5."""
    res = calculate_savi(synthetic_multispectral_cube, L=0.5)
    assert res.status == IndexStatus.AVAILABLE
    assert res.index_map is not None
    expected = ((0.60 - 0.05) / (0.60 + 0.05 + 0.5)) * 1.5
    np.testing.assert_allclose(res.index_map, expected, rtol=1e-4)


def test_calculate_pri_known_values(synthetic_multispectral_cube):
    """Verify PRI calculation: (R531 - R570) / (R531 + R570) = (0.10 - 0.08) / (0.10 + 0.08) = 0.02 / 0.18 = 0.1111."""
    res = calculate_pri(synthetic_multispectral_cube)
    assert res.status == IndexStatus.AVAILABLE
    assert res.index_map is not None
    expected = (0.10 - 0.08) / (0.10 + 0.08)
    np.testing.assert_allclose(res.index_map, expected, rtol=1e-4)

    suite_res = calculate_index_suite(synthetic_multispectral_cube, selected_indices=["PRI"])["PRI"]
    assert suite_res.status == IndexStatus.AVAILABLE
    assert suite_res.index_map is not None
    np.testing.assert_allclose(suite_res.index_map, expected, rtol=1e-4)


def test_pri_available_with_distinct_suitable_bands():
    """Verify PRI is available when two distinct suitable bands exist within tolerance."""
    data = np.zeros((2, 2, 4), dtype=np.float32)
    data[:, :, 0] = 0.12  # 530 nm (delta 1 nm from 531)
    data[:, :, 1] = 0.08  # 568 nm (delta 2 nm from 570)
    data[:, :, 2] = 0.05  # 665 nm
    data[:, :, 3] = 0.55  # 800 nm
    cube = HyperspectralCube(cube=data, wavelengths=[530.0, 568.0, 665.0, 800.0])

    direct_res = calculate_pri(cube, tolerance_nm=12.0)
    suite_res = calculate_index_suite(cube, tolerance_nm=20.0)["PRI"]

    expected = (0.12 - 0.08) / (0.12 + 0.08)
    for res in (direct_res, suite_res):
        assert res.status == IndexStatus.AVAILABLE
        assert res.index_map is not None
        assert res.band_selections["R531"].band_index == 0
        assert res.band_selections["R570"].band_index == 1
        np.testing.assert_allclose(res.index_map, expected, rtol=1e-4)


def test_pri_unavailable_when_both_targets_resolve_to_same_band():
    """Verify PRI is unavailable when R531 and R570 resolve to the same spectral band."""
    # Sample 7-band cube wavelengths: 531nm (Δ=19nm) and 570nm (Δ=20nm) both map to 550nm at tol=20nm
    data = np.full((3, 3, 7), 0.25, dtype=np.float32)
    sample_wls = [450.0, 500.0, 550.0, 650.0, 705.0, 750.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=sample_wls)

    direct_res = calculate_pri(cube, tolerance_nm=20.0)
    suite_res = calculate_index_suite(cube, tolerance_nm=20.0)["PRI"]

    for res in (direct_res, suite_res):
        assert res.status == IndexStatus.UNAVAILABLE
        assert res.index_map is None
        assert res.band_selections["R531"].band_index == 2
        assert res.band_selections["R570"].band_index == 2
        assert "resolve to the same spectral band" in res.unavailability_reason


def test_pri_unavailable_when_wavelength_coverage_insufficient():
    """Verify PRI is unavailable when required wavelength coverage is missing or outside tolerance."""
    # Missing 570 nm within default/suite tolerance (closest is 650 nm, Δ=80 nm)
    data = np.full((3, 3, 3), 0.2, dtype=np.float32)
    cube = HyperspectralCube(cube=data, wavelengths=[531.0, 650.0, 800.0])

    direct_res = calculate_pri(cube, tolerance_nm=12.0)
    suite_res = calculate_index_suite(cube, tolerance_nm=20.0)["PRI"]

    for res in (direct_res, suite_res):
        assert res.status == IndexStatus.UNAVAILABLE
        assert res.index_map is None
        assert "Missing required narrowband channel(s)" in res.unavailability_reason


def test_pri_increasing_tolerance_does_not_reuse_same_band():
    """Verify increasing tolerance does not allow the same spectral band to be used twice."""
    data = np.full((3, 3, 7), 0.3, dtype=np.float32)
    sample_wls = [450.0, 500.0, 550.0, 650.0, 705.0, 750.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=sample_wls)

    for tol in (20.0, 30.0, 50.0):
        direct_res = calculate_pri(cube, tolerance_nm=tol)
        suite_res = calculate_index_suite(cube, tolerance_nm=tol)["PRI"]
        for res in (direct_res, suite_res):
            assert res.status == IndexStatus.UNAVAILABLE
            assert res.index_map is None
            assert "resolve to the same spectral band" in res.unavailability_reason


def test_calculate_ndwi_with_and_without_swir(synthetic_multispectral_cube):
    """Verify NDWI is calculated when SWIR is present, and marked UNAVAILABLE when SWIR is missing."""
    # With SWIR present
    res_swir = calculate_ndwi(synthetic_multispectral_cube)
    assert res_swir.status == IndexStatus.AVAILABLE
    expected = (0.60 - 0.20) / (0.60 + 0.20)
    np.testing.assert_allclose(res_swir.index_map, expected, rtol=1e-4)

    # Without SWIR (standard optical VNIR cube only: 450-850 nm)
    vnir_cube = HyperspectralCube(
        cube=synthetic_multispectral_cube.cube[:, :, :6],
        wavelengths=synthetic_multispectral_cube.wavelengths[:6],
    )
    res_no_swir = calculate_ndwi(vnir_cube)
    assert res_no_swir.status == IndexStatus.UNAVAILABLE
    assert res_no_swir.index_map is None
    assert "does not contain a suitable SWIR wavelength" in res_no_swir.unavailability_reason


def test_index_numerical_safety():
    """Verify safe handling of zero denominator, NaN, and Inf without crashes."""
    h, w, b = 2, 2, 2
    data = np.zeros((h, w, b), dtype=np.float32)
    # Pixel (0, 0): both RED and NIR are 0.0 -> zero denominator
    data[0, 0, :] = 0.0
    # Pixel (0, 1): RED is NaN
    data[0, 1, 0] = np.nan
    data[0, 1, 1] = 0.5
    # Pixel (1, 0): NIR is Inf
    data[1, 0, 0] = 0.2
    data[1, 0, 1] = np.inf
    # Pixel (1, 1): normal values
    data[1, 1, 0] = 0.1
    data[1, 1, 1] = 0.9

    cube = HyperspectralCube(cube=data, wavelengths=[665.0, 800.0])
    res = calculate_ndvi(cube)

    assert res.status == IndexStatus.AVAILABLE
    idx_map = res.index_map
    assert idx_map is not None

    # Zero denominator pixel must be NaN, not crash or 0.0
    assert np.isnan(idx_map[0, 0])
    # NaN pixel must be NaN
    assert np.isnan(idx_map[0, 1])
    # Inf pixel must be NaN
    assert np.isnan(idx_map[1, 0])
    # Normal pixel must be valid
    assert idx_map[1, 1] == pytest.approx((0.9 - 0.1) / (0.9 + 0.1), abs=1e-4)


def test_index_statistics_and_dataframe():
    """Verify statistics computation and availability table generation."""
    test_map = np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32)
    stats = compute_index_statistics(test_map)

    assert stats is not None
    assert stats.valid_pixel_count == 4
    assert stats.min_val == pytest.approx(0.2)
    assert stats.max_val == pytest.approx(0.8)
    assert stats.mean_val == pytest.approx(0.5)
    assert stats.median_val == pytest.approx(0.5)

    # Test availability dataframe
    cube = HyperspectralCube(
        cube=np.random.rand(5, 5, 4).astype(np.float32),
        wavelengths=[550.0, 665.0, 705.0, 800.0],
    )
    suite = calculate_index_suite(cube)
    df = build_index_availability_dataframe(suite)

    assert len(df) == 6
    assert "Index" in df.columns
    assert "Status" in df.columns
    # NDVI, NDRE, GNDVI, SAVI should be Available; PRI and NDWI should be Unavailable
    avail_indices = df[df["Status"] == "Available"]["Index"].tolist()
    assert "NDVI" in avail_indices
    assert "NDRE" in avail_indices
    assert "GNDVI" in avail_indices
    assert "SAVI" in avail_indices
    assert "PRI" not in avail_indices
    assert "NDWI" not in avail_indices
    assert suite["PRI"].status == IndexStatus.UNAVAILABLE
    assert suite["NDWI"].status == IndexStatus.UNAVAILABLE
