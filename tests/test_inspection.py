"""
Tests for Data Inspection Module.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.preprocessing.inspection import inspect_cube


def test_inspect_cube_spatial_spectral_numerical():
    """Verify inspection calculates correct spatial, spectral, and numerical statistics."""
    h, w, b = 20, 30, 8
    data = np.arange(h * w * b, dtype=np.float32).reshape(h, w, b)
    wls = np.linspace(450.0, 800.0, b)

    cube = HyperspectralCube(cube=data, wavelengths=wls)
    report = inspect_cube(cube)

    # Spatial checks
    assert report.height == 20
    assert report.width == 30
    assert report.total_pixels == 600

    # Spectral checks
    assert report.number_of_bands == 8
    assert report.min_wavelength == 450.0
    assert report.max_wavelength == 800.0
    assert report.is_evenly_spaced is True
    assert len(report.duplicate_wavelengths) == 0

    # Numerical checks
    assert report.global_min == 0.0
    assert report.global_max == float(data.max())
    assert report.total_nan_count == 0
    assert report.total_inf_count == 0
    assert len(report.bands) == 8


def test_inspect_cube_with_nan_and_inf():
    """Verify inspection correctly tracks per-band and global NaN/Inf metrics."""
    data = np.ones((10, 10, 3), dtype=np.float32)
    # Band 0 has 5 NaNs
    data[0:5, 0, 0] = np.nan
    # Band 1 has 2 Infs
    data[0:2, 1, 1] = np.inf
    # Band 2 is clean

    cube = HyperspectralCube(cube=data, wavelengths=[500.0, 600.0, 700.0])
    report = inspect_cube(cube)

    assert report.total_nan_count == 5
    assert report.total_inf_count == 2
    assert report.bands[0].nan_count == 5
    assert report.bands[0].nan_percentage == 5.0
    assert report.bands[1].inf_count == 2
    assert report.bands[1].inf_percentage == 2.0
    assert report.bands[2].nan_count == 0


def test_inspect_cube_dataframe_conversion():
    """Verify inspection report produces a valid pandas DataFrame."""
    cube = HyperspectralCube(
        cube=np.ones((8, 8, 4), dtype=np.float32),
        wavelengths=[450.0, 550.0, 650.0, 750.0],
    )
    report = inspect_cube(cube)
    df = report.to_dataframe()

    assert len(df) == 4
    assert "Band" in df.columns
    assert "Mean" in df.columns
    assert "Noise Score" in df.columns
    assert df["Band"].tolist() == [1, 2, 3, 4]
