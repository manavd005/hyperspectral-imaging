"""
Tests for HyperspectralCube data structure.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube


def test_cube_initialization_valid():
    """Verify standard cube initialization with valid 3D array and wavelengths."""
    data = np.ones((50, 40, 10), dtype=np.float32)
    wls = np.linspace(450, 850, 10)
    cube = HyperspectralCube(cube=data, wavelengths=wls, source="test")

    assert cube.shape == (50, 40, 10)
    assert cube.height == 50
    assert cube.width == 40
    assert cube.bands == 10
    assert cube.number_of_bands == 10
    assert cube.has_wavelengths is True
    assert cube.dtype == np.float32
    assert cube.min_val == 1.0
    assert cube.max_val == 1.0
    assert cube.nan_count == 0
    assert cube.inf_count == 0


def test_cube_requires_3d_numpy_array():
    """Verify rejection of non-3D or non-NumPy inputs."""
    with pytest.raises(TypeError):
        HyperspectralCube(cube=[[1, 2], [3, 4]])  # type: ignore

    with pytest.raises(ValueError, match="3-dimensional"):
        HyperspectralCube(cube=np.ones((50, 40)))  # 2D

    with pytest.raises(ValueError, match="3-dimensional"):
        HyperspectralCube(cube=np.ones((10, 50, 40, 5)))  # 4D


def test_cube_wavelength_count_mismatch():
    """Verify error when wavelengths count does not equal band count."""
    data = np.ones((20, 20, 5), dtype=np.float32)
    wrong_wls = [450.0, 500.0, 550.0]  # 3 wavelengths for 5 bands

    with pytest.raises(ValueError, match="Wavelength array length"):
        HyperspectralCube(cube=data, wavelengths=wrong_wls)


def test_cube_get_band_and_bounds():
    """Verify get_band slice extraction and index checking."""
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    cube = HyperspectralCube(cube=data)

    band_0 = cube.get_band(0)
    assert band_0.shape == (2, 3)
    np.testing.assert_array_equal(band_0, data[:, :, 0])

    band_3 = cube.get_band(3)
    assert band_3.shape == (2, 3)
    np.testing.assert_array_equal(band_3, data[:, :, 3])

    with pytest.raises(IndexError):
        cube.get_band(4)

    with pytest.raises(IndexError):
        cube.get_band(-1)


def test_cube_get_band_by_wavelength():
    """Verify selecting closest band by wavelength."""
    data = np.zeros((10, 10, 5), dtype=np.float32)
    data[:, :, 2] = 42.0  # Band index 2
    wls = [450.0, 550.0, 670.0, 705.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    idx, actual_wl, slice_data = cube.get_band_by_wavelength(668.0)
    assert idx == 2
    assert actual_wl == 670.0
    assert slice_data[0, 0] == 42.0

    # Test error when wavelengths missing
    cube_no_wl = HyperspectralCube(cube=data)
    with pytest.raises(ValueError, match="missing"):
        cube_no_wl.get_band_by_wavelength(550.0)


def test_cube_nan_and_inf_detection():
    """Verify counting of NaN and infinite values."""
    data = np.ones((10, 10, 3), dtype=np.float32)
    data[0, 0, 0] = np.nan
    data[1, 1, 1] = np.nan
    data[2, 2, 2] = np.inf
    cube = HyperspectralCube(cube=data)

    assert cube.nan_count == 2
    assert cube.inf_count == 1
    assert cube.min_val == 1.0
    assert cube.max_val == 1.0


def test_cube_summary_dictionary():
    """Verify cube summary dict structure."""
    data = np.ones((10, 10, 4), dtype=np.float32)
    wls = [500.0, 600.0, 700.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls, source="synth")
    summary = cube.summary()

    assert summary["height"] == 10
    assert summary["width"] == 10
    assert summary["number_of_bands"] == 4
    assert summary["has_wavelengths"] is True
    assert summary["wavelength_min"] == 500.0
    assert summary["wavelength_max"] == 800.0
