"""
Tests for input validation routines and scientific integrity checks.
"""

from pathlib import Path
import numpy as np
import pytest

from src.data.validators import (
    ValidationSeverity,
    validate_band_files,
    validate_cube,
    validate_file_path,
    validate_wavelengths,
)


def test_validate_file_path_nonexistent():
    """Verify non-existent path is flagged."""
    rep = validate_file_path("non_existent_image.tif")
    assert not rep.is_valid
    assert rep.errors[0].code == "FILE_NOT_FOUND"


def test_validate_file_path_rgb_rejection(tmp_path):
    """Verify standard RGB formats (JPG, PNG) are rejected with scientific rationale."""
    jpg_file = tmp_path / "drone_photo.jpg"
    jpg_file.write_bytes(b"dummy")

    rep = validate_file_path(jpg_file)
    assert not rep.is_valid
    assert rep.errors[0].code == "UNSUPPORTED_RGB_FORMAT"
    assert "narrow" in rep.errors[0].message.lower()

    png_file = tmp_path / "crop.png"
    png_file.write_bytes(b"dummy")
    rep_png = validate_file_path(png_file)
    assert not rep_png.is_valid
    assert rep_png.errors[0].code == "UNSUPPORTED_RGB_FORMAT"


def test_validate_file_path_unsupported_type(tmp_path):
    """Verify non-TIFF formats are rejected."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_bytes(b"text content")
    rep = validate_file_path(txt_file)
    assert not rep.is_valid
    assert rep.errors[0].code == "UNSUPPORTED_FILE_TYPE"


def test_validate_file_path_empty_file(tmp_path):
    """Verify 0-byte file is caught."""
    empty_tif = tmp_path / "empty.tif"
    empty_tif.touch()
    rep = validate_file_path(empty_tif)
    assert not rep.is_valid
    assert rep.errors[0].code == "EMPTY_FILE"


def test_validate_band_files_empty():
    """Verify empty file set is flagged."""
    rep = validate_band_files([])
    assert not rep.is_valid
    assert rep.errors[0].code == "EMPTY_BAND_SET"


def test_validate_band_files_insufficient_bands(tmp_path):
    """Verify single-band file set is flagged as insufficient."""
    b1 = tmp_path / "b1.tif"
    b1.write_bytes(b"123")
    rep = validate_band_files([b1])
    assert not rep.is_valid
    assert rep.errors[0].code == "INSUFFICIENT_BANDS"


def test_validate_wavelengths_count_mismatch():
    """Verify mismatch between wavelength count and band count."""
    wls = [450.0, 550.0, 650.0]
    rep = validate_wavelengths(wls, num_bands=5)
    assert not rep.is_valid
    assert rep.errors[0].code == "WAVELENGTH_COUNT_MISMATCH"


def test_validate_wavelengths_duplicate():
    """Verify duplicate wavelengths are caught."""
    wls = [450.0, 550.0, 550.0, 700.0]
    rep = validate_wavelengths(wls, num_bands=4)
    assert not rep.is_valid
    assert rep.errors[0].code == "DUPLICATE_WAVELENGTHS"


def test_validate_wavelengths_non_positive():
    """Verify negative or zero wavelengths are rejected."""
    wls = [-10.0, 0.0, 500.0]
    rep = validate_wavelengths(wls, num_bands=3)
    assert not rep.is_valid
    assert rep.errors[0].code == "NON_POSITIVE_WAVELENGTH"


def test_validate_wavelengths_unsorted_warning():
    """Verify warning when wavelengths are not ascending."""
    wls = [700.0, 500.0, 600.0]
    rep = validate_wavelengths(wls, num_bands=3)
    assert rep.is_valid  # Still valid, but emits warning
    assert any(w.code == "UNSORTED_WAVELENGTHS" for w in rep.warnings)


def test_validate_cube_nan_and_inf_reporting():
    """Verify NaN and Inf values in cube are reported as warnings without crashing."""
    data = np.ones((20, 20, 5), dtype=np.float32)
    data[0, 0, 0] = np.nan
    data[1, 1, 1] = np.inf
    wls = [450.0, 550.0, 650.0, 705.0, 800.0]

    rep = validate_cube(data, wavelengths=wls)
    assert rep.is_valid
    warning_codes = [w.code for w in rep.warnings]
    assert "NAN_VALUES_DETECTED" in warning_codes
    assert "INF_VALUES_DETECTED" in warning_codes


def test_validate_cube_all_nan():
    """Verify completely NaN cube triggers error."""
    data = np.full((10, 10, 4), np.nan, dtype=np.float32)
    rep = validate_cube(data)
    assert not rep.is_valid
    assert any(e.code == "ALL_NAN_CUBE" for e in rep.errors)
