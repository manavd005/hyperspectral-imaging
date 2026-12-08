"""
Tests for Data Quality Assessment Module.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.preprocessing.quality import QualitySeverity, assess_cube_quality


def test_quality_clean_cube():
    """Verify that a healthy cube generates no errors."""
    cube = HyperspectralCube(
        cube=np.random.rand(10, 10, 5).astype(np.float32) + 0.1,
        wavelengths=[450.0, 500.0, 550.0, 600.0, 650.0],
    )
    report = assess_cube_quality(cube)
    assert report.is_analysis_ready is True
    assert len(report.errors) == 0


def test_quality_all_nan_band_detection():
    """Verify detection of entirely NaN band as an ERROR."""
    data = np.random.rand(10, 10, 4).astype(np.float32)
    data[:, :, 2] = np.nan  # Band 2 is 100% NaN

    cube = HyperspectralCube(cube=data, wavelengths=[500.0, 600.0, 700.0, 800.0])
    report = assess_cube_quality(cube)

    assert report.is_analysis_ready is False
    assert len(report.errors) > 0
    err_codes = [e.code for e in report.errors]
    assert "ALL_NAN_BANDS" in err_codes
    assert 2 in report.errors[0].band_indices


def test_quality_constant_dead_band():
    """Verify constant/zero-variance band is flagged as WARNING."""
    data = np.random.rand(10, 10, 4).astype(np.float32)
    data[:, :, 1] = 0.5  # Completely flat constant band

    cube = HyperspectralCube(cube=data, wavelengths=[450.0, 550.0, 650.0, 750.0])
    report = assess_cube_quality(cube)

    warn_codes = [w.code for w in report.warnings]
    assert "CONSTANT_BANDS" in warn_codes


def test_quality_infinite_values():
    """Verify infinite values trigger a quality finding."""
    data = np.random.rand(10, 10, 3).astype(np.float32)
    data[2, 3, 0] = np.inf

    cube = HyperspectralCube(cube=data, wavelengths=[500.0, 600.0, 700.0])
    report = assess_cube_quality(cube)

    warn_codes = [w.code for w in report.warnings]
    assert "INF_VALUES_DETECTED" in warn_codes
