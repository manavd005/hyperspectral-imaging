"""
Tests for Normalization and Standardization Module.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.preprocessing.normalization import NormalizationMethod, normalize_cube


def test_normalization_none():
    """Verify 'none' returns clone with identical values."""
    data = np.array([[[10.0, 20.0], [30.0, 40.0]]], dtype=np.float32)
    cube = HyperspectralCube(cube=data, wavelengths=[500.0, 600.0])

    normalized = normalize_cube(cube, method=NormalizationMethod.NONE)
    np.testing.assert_array_equal(normalized.cube, data)
    assert normalized is not cube  # Must be a new instance


def test_normalization_min_max():
    """Verify global min-max scales data to [0.0, 1.0]."""
    data = np.arange(100, dtype=np.float32).reshape(10, 10, 1) + 50.0  # Range: [50.0, 149.0]
    cube = HyperspectralCube(cube=data, wavelengths=[550.0])

    norm_cube = normalize_cube(cube, method=NormalizationMethod.MIN_MAX)
    assert norm_cube.min_val == pytest.approx(0.0, abs=1e-5)
    assert norm_cube.max_val == pytest.approx(1.0, abs=1e-5)


def test_normalization_standardization():
    """Verify per-band Z-score standardization yields mean ~0 and std ~1."""
    np.random.seed(42)
    data = np.random.normal(loc=50.0, scale=12.0, size=(30, 30, 3)).astype(np.float32)
    cube = HyperspectralCube(cube=data, wavelengths=[450.0, 550.0, 650.0])

    std_cube = normalize_cube(cube, method=NormalizationMethod.STANDARDIZATION)

    for b in range(3):
        band = std_cube.get_band(b)
        assert np.mean(band) == pytest.approx(0.0, abs=1e-2)
        assert np.std(band) == pytest.approx(1.0, abs=1e-2)


def test_normalization_l2_vector():
    """Verify L2 vector normalization scales each pixel spectrum norm to 1."""
    data = np.random.rand(5, 5, 4).astype(np.float32) + 0.1
    cube = HyperspectralCube(cube=data, wavelengths=[400.0, 500.0, 600.0, 700.0])

    l2_cube = normalize_cube(cube, method=NormalizationMethod.L2_VECTOR)
    norms = np.linalg.norm(l2_cube.cube, axis=2)

    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_normalization_unknown_method_error():
    """Verify invalid normalization method raises error."""
    cube = HyperspectralCube(cube=np.ones((4, 4, 2), dtype=np.float32), wavelengths=[500.0, 600.0])
    with pytest.raises(ValueError, match="Unknown normalization method"):
        normalize_cube(cube, method="invalid_method")  # type: ignore
