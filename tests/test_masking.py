"""
Tests for Vegetation Masking, Refinement, and Spectral Extraction.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.vegetation.masking import (
    create_vegetation_mask,
    extract_vegetation_pixels,
    refine_mask_morphology,
)


def test_create_vegetation_mask_threshold():
    """Verify boolean mask generation and pixel metrics against threshold."""
    h, w, b = 10, 10, 2
    data = np.zeros((h, w, b), dtype=np.float32)

    # 40 pixels have NDVI ~ 0.8 (canopy), 60 pixels have NDVI ~ 0.1 (soil/background)
    # RED = 0.05, NIR = 0.60 -> NDVI = 0.846
    data[:4, :, 0] = 0.05  # RED
    data[:4, :, 1] = 0.60  # NIR
    # Soil: RED = 0.20, NIR = 0.25 -> NDVI = 0.111
    data[4:, :, 0] = 0.20
    data[4:, :, 1] = 0.25

    orig_copy = np.copy(data)
    cube = HyperspectralCube(cube=data, wavelengths=[665.0, 800.0])

    res = create_vegetation_mask(cube, threshold=0.35, apply_cleanup=False)

    assert res.raw_mask.shape == (10, 10)
    assert res.raw_vegetation_pixels == 40
    assert res.raw_vegetation_percentage == 40.0
    assert res.total_pixels == 100

    # Top 4 rows should be True, bottom 6 rows should be False
    assert np.all(res.raw_mask[:4, :])
    assert not np.any(res.raw_mask[4:, :])

    # Original cube must NOT be modified
    np.testing.assert_array_equal(cube.cube, orig_copy)


def test_mask_refinement_morphology_and_small_objects():
    """Verify morphological cleaning removes isolated noise and small spurious patches."""
    # 20x20 image with a solid 8x8 vegetation canopy patch + 1 isolated noise pixel + 1 small 2x2 patch
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:10, 2:10] = True  # Large component: 64 pixels
    mask[15, 15] = True       # Isolated speckle noise: 1 pixel
    mask[16:18, 16:18] = True # Small patch: 4 pixels

    cleaned = refine_mask_morphology(
        mask,
        apply_opening=True,
        opening_radius=1,
        apply_closing=False,
        min_component_size=10,  # Should remove the 1-pixel and 4-pixel artifacts
    )

    # The 64-pixel component remains preserved
    assert np.sum(cleaned[2:10, 2:10]) > 40
    # The 1-pixel speckle must be removed
    assert not cleaned[15, 15]
    # The 4-pixel patch (< 10) must be removed
    assert not np.any(cleaned[16:18, 16:18])


def test_extract_vegetation_pixels():
    """Verify spectral vectors and coordinates extraction for masked canopy pixels."""
    h, w, b = 4, 5, 3
    data = np.arange(h * w * b, dtype=np.float32).reshape(h, w, b)
    cube = HyperspectralCube(cube=data, wavelengths=[500.0, 650.0, 800.0])

    # Mask with exactly 3 pixels selected
    mask = np.zeros((h, w), dtype=bool)
    mask[0, 1] = True
    mask[2, 3] = True
    mask[3, 4] = True

    spectra, coords = extract_vegetation_pixels(cube, mask)

    # Check shapes
    assert spectra.shape == (3, 3)
    assert coords.shape == (3, 2)

    # Check coordinate values
    expected_coords = np.array([[0, 1], [2, 3], [3, 4]])
    np.testing.assert_array_equal(coords, expected_coords)

    # Check spectral values
    np.testing.assert_array_equal(spectra[0], data[0, 1, :])
    np.testing.assert_array_equal(spectra[1], data[2, 3, :])
    np.testing.assert_array_equal(spectra[2], data[3, 4, :])


def test_extract_vegetation_pixels_dimension_mismatch():
    """Verify error when mask dimensions mismatch cube spatial dimensions."""
    cube = HyperspectralCube(cube=np.ones((4, 4, 2), dtype=np.float32), wavelengths=[600.0, 800.0])
    wrong_mask = np.ones((5, 5), dtype=bool)

    with pytest.raises(ValueError, match="do not match cube spatial dimensions"):
        extract_vegetation_pixels(cube, wrong_mask)
