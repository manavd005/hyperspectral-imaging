"""
Tests for Preprocessing Pipeline Module.
"""

import numpy as np
import pytest
from src.data.cube import HyperspectralCube
from src.preprocessing.normalization import NormalizationMethod
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    PreprocessingPipeline,
    RadiometricStatus,
)


def test_pipeline_end_to_end_execution():
    """Verify full preprocessing pipeline runs cleanly and records provenance."""
    # Synthetic cube with 8 bands, with band 3 being 100% NaN
    h, w, b = 12, 12, 8
    data = np.random.rand(h, w, b).astype(np.float32) * 50.0 + 10.0
    data[:, :, 3] = np.nan  # Bad band
    # Isolated NaN in band 0
    data[2, 2, 0] = np.nan

    orig_copy = np.copy(data)
    wls = np.linspace(450.0, 800.0, b)
    cube = HyperspectralCube(cube=data, wavelengths=wls, source="test_cube")

    config = PreprocessingConfig(
        handle_invalid=True,
        invalid_strategy="spectral_interpolate",
        remove_bad_bands=True,
        detect_bad_bands_auto=True,
        nan_threshold_pct=20.0,
        apply_smoothing=True,
        smoothing_window=5,
        smoothing_polyorder=2,
        normalization_method=NormalizationMethod.MIN_MAX,
        radiometric_status=RadiometricStatus.RAW_DN,
    )

    pipeline = PreprocessingPipeline(config)
    result = pipeline.run(cube)

    # Status check
    assert result.is_success is True
    assert result.radiometric_status == RadiometricStatus.RAW_DN.value

    # Bad band 3 must be removed: 8 -> 7 bands
    assert result.original_cube.bands == 8
    assert result.processed_cube.bands == 7
    assert 3 in result.bad_bands_removed

    # Final cube should have 0 NaNs after bad band removal + interpolation
    assert result.processed_cube.nan_count == 0

    # Normalization applied
    assert result.processed_cube.min_val >= 0.0
    assert result.processed_cube.max_val <= 1.0

    # Operations dictionary recorded
    assert "bad_bands_removal" in result.operations_applied
    assert "smoothing" in result.operations_applied
    assert "normalization" in result.operations_applied

    # Original cube must NOT be modified
    assert cube.bands == 8
    np.testing.assert_array_equal(cube.cube, orig_copy)


def test_pipeline_no_modifications_config():
    """Verify pipeline with all optional steps disabled preserves data fidelity."""
    data = np.ones((10, 10, 5), dtype=np.float32) * 42.0
    wls = [500.0, 550.0, 600.0, 650.0, 700.0]
    cube = HyperspectralCube(cube=data, wavelengths=wls)

    config = PreprocessingConfig(
        remove_bad_bands=False,
        handle_invalid=False,
        apply_smoothing=False,
        normalization_method=NormalizationMethod.NONE,
        radiometric_status=RadiometricStatus.REFLECTANCE,
    )

    result = PreprocessingPipeline(config).run(cube)
    assert result.processed_cube.shape == (10, 10, 5)
    np.testing.assert_array_equal(result.processed_cube.cube, data)
    assert result.radiometric_status == RadiometricStatus.REFLECTANCE.value


def test_pipeline_invalid_value_raise_strategy():
    """Verify strategy='raise' raises ValueError when NaNs exist."""
    data = np.ones((5, 5, 4), dtype=np.float32)
    data[1, 1, 1] = np.nan
    cube = HyperspectralCube(cube=data, wavelengths=[500.0, 550.0, 600.0, 650.0])

    config = PreprocessingConfig(
        remove_bad_bands=False,
        handle_invalid=True,
        invalid_strategy="raise",
    )
    pipeline = PreprocessingPipeline(config)
    with pytest.raises(ValueError, match="invalid"):
        pipeline.run(cube)


def test_pipeline_with_user_wavelength_exclusions():
    """Verify pipeline excludes user-specified wavelength windows."""
    cube = HyperspectralCube(
        cube=np.random.rand(8, 8, 5).astype(np.float32),
        wavelengths=[450.0, 550.0, 650.0, 705.0, 800.0],
    )
    config = PreprocessingConfig(
        remove_bad_bands=True,
        detect_bad_bands_auto=False,
        user_wavelength_exclusions=[(600.0, 720.0)],
    )
    result = PreprocessingPipeline(config).run(cube)
    assert result.processed_cube.bands == 3
    np.testing.assert_array_equal(result.processed_cube.wavelengths, [450.0, 550.0, 800.0])
    assert result.bad_bands_removed == [2, 3]


def test_pipeline_smoothing_skipped_when_bands_insufficient():
    """Verify pipeline gracefully handles smoothing when cube has fewer bands than window."""
    cube = HyperspectralCube(
        cube=np.random.rand(6, 6, 3).astype(np.float32),
        wavelengths=[500.0, 600.0, 700.0],
    )
    config = PreprocessingConfig(
        apply_smoothing=True,
        smoothing_window=5,  # 5 > 3 bands
    )
    result = PreprocessingPipeline(config).run(cube)
    assert result.is_success is True
    assert result.operations_applied["smoothing"].get("skipped") == "insufficient_bands"

