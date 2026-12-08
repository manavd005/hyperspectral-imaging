"""
Tests for Wavelength-Aware Band Selection.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.vegetation.wavelength_selection import (
    extract_band_by_wavelength,
    find_nearest_band,
)


def test_wavelength_selection_exact_and_nearest():
    """Verify finding exact and nearest available wavelengths."""
    data = np.arange(10 * 10 * 4, dtype=np.float32).reshape(10, 10, 4)
    wls = [450.0, 550.0, 665.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    # Exact match for RED
    sel_red = find_nearest_band(cube, target_wavelength=665.0, role="RED", tolerance_nm=5.0)
    assert sel_red.is_available is True
    assert sel_red.selected_wavelength == 665.0
    assert sel_red.band_index == 2
    assert sel_red.difference_nm == 0.0

    # Nearest match within tolerance
    sel_nir = find_nearest_band(cube, target_wavelength=795.0, role="NIR", tolerance_nm=10.0)
    assert sel_nir.is_available is True
    assert sel_nir.selected_wavelength == 800.0
    assert sel_nir.band_index == 3
    assert sel_nir.difference_nm == 5.0


def test_wavelength_selection_tolerance_failure():
    """Verify rejection when closest wavelength exceeds tolerance."""
    data = np.ones((5, 5, 3), dtype=np.float32)
    wls = [450.0, 500.0, 550.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    # Target 800 nm (NIR), nearest is 550 nm (delta = 250 nm > 20 nm tolerance)
    sel = find_nearest_band(cube, target_wavelength=800.0, role="NIR", tolerance_nm=20.0)
    assert sel.is_available is False
    assert sel.selected_wavelength == 550.0
    assert sel.difference_nm == 250.0
    assert "exceeding maximum tolerance" in sel.reason


def test_wavelength_selection_missing_wavelengths():
    """Verify handling when cube has no wavelength metadata."""
    data = np.ones((5, 5, 3), dtype=np.float32)
    cube = HyperspectralCube(cube=data, wavelengths=None)

    sel = find_nearest_band(cube, target_wavelength=665.0, role="RED")
    assert sel.is_available is False
    assert "does not contain wavelength metadata" in sel.reason


def test_extract_band_by_wavelength():
    """Verify extracting 2D spatial slice with selection metadata."""
    data = np.arange(4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
    wls = [530.0, 660.0, 800.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    sel, band_slice = extract_band_by_wavelength(cube, 665.0, role="RED", tolerance_nm=10.0)
    assert sel.is_available is True
    assert sel.band_index == 1
    assert band_slice is not None
    assert band_slice.shape == (4, 4)
    np.testing.assert_array_equal(band_slice, data[:, :, 1])
