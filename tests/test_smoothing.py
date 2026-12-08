"""
Tests for Savitzky-Golay Spectral Smoothing Module.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.preprocessing.smoothing import (
    apply_savitzky_golay_smoothing,
    validate_smoothing_parameters,
)


def test_validate_smoothing_parameters():
    """Verify constraint checks for Savitzky-Golay filter."""
    # Valid
    validate_smoothing_parameters(window_length=5, polyorder=2, num_bands=10)

    # Even window length -> error
    with pytest.raises(ValueError, match="odd integer"):
        validate_smoothing_parameters(window_length=4, polyorder=2, num_bands=10)

    # Window length <= polyorder -> error
    with pytest.raises(ValueError, match="strictly less"):
        validate_smoothing_parameters(window_length=3, polyorder=3, num_bands=10)

    # Window length > bands -> error
    with pytest.raises(ValueError, match="cannot exceed total number of spectral bands"):
        validate_smoothing_parameters(window_length=11, polyorder=2, num_bands=10)


def test_smoothing_operates_strictly_on_spectral_axis():
    """Verify Savitzky-Golay filter operates on spectral axis only and preserves spatial structure."""
    h, w, b = 8, 8, 15
    # Construct synthetic data: smooth spectral trend + high frequency spectral noise
    wls = np.linspace(450, 850, b)
    pure_spectrum = np.sin(np.linspace(0, np.pi, b))

    cube_data = np.zeros((h, w, b), dtype=np.float32)
    # Each pixel has identical spectrum + noisy spike in band 7
    for i in range(h):
        for j in range(w):
            cube_data[i, j, :] = pure_spectrum
            cube_data[i, j, 7] += 0.5  # High frequency spectral spike

    orig_copy = np.copy(cube_data)
    cube = HyperspectralCube(cube=cube_data, wavelengths=wls)

    smoothed_cube = apply_savitzky_golay_smoothing(cube, window_length=5, polyorder=2)

    # Shape must be identical
    assert smoothed_cube.shape == (h, w, b)

    # Spike at band 7 must be attenuated by polynomial smoothing
    assert smoothed_cube.cube[0, 0, 7] < cube_data[0, 0, 7]

    # Original cube must NOT be modified
    np.testing.assert_array_equal(cube.cube, orig_copy)


def test_smoothing_preserves_spatial_edges():
    """Verify that spatial edges are not blurred."""
    h, w, b = 6, 6, 7
    data = np.zeros((h, w, b), dtype=np.float32)
    # Left half is 1.0, right half is 10.0 (sharp spatial vertical step edge across all bands)
    data[:, :3, :] = 1.0
    data[:, 3:, :] = 10.0

    cube = HyperspectralCube(cube=data, wavelengths=np.linspace(400, 700, b))
    smoothed = apply_savitzky_golay_smoothing(cube, window_length=5, polyorder=2)

    # Sharp spatial boundary between col 2 and col 3 should be perfectly preserved!
    assert np.all(smoothed.cube[:, :3, :] == pytest.approx(1.0, rel=1e-3))
    assert np.all(smoothed.cube[:, 3:, :] == pytest.approx(10.0, rel=1e-3))
