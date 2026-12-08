"""
Tests for Bad-Band Detection and Removal Module.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.preprocessing.bad_bands import detect_bad_bands, remove_bad_bands


def test_detect_bad_bands_auto_nan_and_zero_variance():
    """Verify automated detection catches all-NaN and zero-variance bands."""
    data = np.random.rand(15, 15, 6).astype(np.float32)
    # Band 1: 100% NaN
    data[:, :, 1] = np.nan
    # Band 4: zero variance
    data[:, :, 4] = 0.42

    cube = HyperspectralCube(
        cube=data,
        wavelengths=[450.0, 500.0, 550.0, 600.0, 650.0, 700.0],
    )
    result = detect_bad_bands(cube, auto_detect=True)

    assert 1 in result.bad_band_indices
    assert 4 in result.bad_band_indices
    assert result.retained_indices == [0, 2, 3, 5]


def test_detect_bad_bands_user_wavelength_exclusions():
    """Verify user-configured exclusion ranges are detected without hardcoded removal."""
    data = np.random.rand(10, 10, 5).astype(np.float32)
    wls = [450.0, 550.0, 650.0, 705.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    # Exclude range 600 to 720 nm (covers 650.0 and 705.0)
    result = detect_bad_bands(
        cube,
        auto_detect=False,
        user_wavelength_exclusions=[(600.0, 720.0)],
    )

    assert result.user_excluded_indices == [2, 3]
    assert result.bad_band_indices == [2, 3]
    assert result.retained_indices == [0, 1, 4]


def test_remove_bad_bands_creates_new_cube_without_mutating_original():
    """Verify removing bad bands produces new cube and leaves original cube unmodified."""
    data = np.arange(10 * 10 * 4, dtype=np.float32).reshape(10, 10, 4)
    orig_copy = np.copy(data)
    wls = [450.0, 550.0, 650.0, 750.0]

    cube = HyperspectralCube(cube=data, wavelengths=wls, source="orig")
    new_cube = remove_bad_bands(cube, bad_indices=[1, 3])

    # New cube checks
    assert new_cube.shape == (10, 10, 2)
    assert new_cube.bands == 2
    np.testing.assert_array_equal(new_cube.wavelengths, [450.0, 650.0])

    # Original cube immutability check
    assert cube.shape == (10, 10, 4)
    np.testing.assert_array_equal(cube.cube, orig_copy)
    assert len(cube.wavelengths) == 4


def test_remove_all_bands_raises_error():
    """Verify error when attempting to remove all bands."""
    cube = HyperspectralCube(
        cube=np.ones((5, 5, 2), dtype=np.float32),
        wavelengths=[500.0, 600.0],
    )
    with pytest.raises(ValueError, match="at least one valid spectral band must remain"):
        remove_bad_bands(cube, bad_indices=[0, 1])
