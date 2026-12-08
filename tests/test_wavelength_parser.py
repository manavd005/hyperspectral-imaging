"""
Tests for wavelength parsing from filenames and metadata.
"""

from pathlib import Path
import pytest
from src.data.wavelength_parser import (
    parse_wavelength_from_filename,
    parse_and_sort_band_files,
)


@pytest.mark.parametrize(
    "filename,expected_wl",
    [
        ("band_450nm.tif", 450.0),
        ("band_450_nm.tif", 450.0),
        ("band_450.tif", 450.0),
        ("band450.tif", 450.0),
        ("450nm.tif", 450.0),
        ("450_nm.tif", 450.0),
        ("B450.tif", 450.0),
        ("B_550nm.tif", 550.0),
        ("band_705.5nm.tif", 705.5),
        ("drone_spectral_800nm_01.tif", 800.0),
        ("wl_670.tif", 670.0),
        ("wavelength_531.tif", 531.0),
        ("band_0.75um.tif", 750.0),     # Micrometers converted to nm
        ("sensor_0.8µm.tif", 800.0),    # Micrometers converted to nm
    ],
)
def test_parse_wavelength_patterns(filename, expected_wl):
    """Verify common wavelength naming conventions are recognized."""
    result = parse_wavelength_from_filename(filename)
    assert result == pytest.approx(expected_wl, rel=1e-3)


def test_reject_band_indices_as_wavelengths():
    """Verify numbers that represent band indices (e.g., band 1, band 2) are not treated as wavelengths."""
    # 1 nm is in X-ray domain, not optical remote sensing!
    assert parse_wavelength_from_filename("band_1.tif") is None
    assert parse_wavelength_from_filename("band_02.tif") is None
    assert parse_wavelength_from_filename("layer_5.tif") is None
    assert parse_wavelength_from_filename("image_001.tif") is None


def test_parse_and_sort_band_files_success():
    """Verify that band files are correctly sorted by ascending wavelength."""
    files = [
        "dataset/band_800nm.tif",
        "dataset/band_450nm.tif",
        "dataset/band_550nm.tif",
        "dataset/band_705nm.tif",
    ]
    sorted_paths, sorted_wls = parse_and_sort_band_files(files)

    assert sorted_wls == [450.0, 550.0, 705.0, 800.0]
    assert [p.name for p in sorted_paths] == [
        "band_450nm.tif",
        "band_550nm.tif",
        "band_705nm.tif",
        "band_800nm.tif",
    ]


def test_parse_and_sort_band_files_duplicate_wavelength():
    """Verify detection of duplicate wavelengths."""
    files = [
        "dataset/band_450nm.tif",
        "dataset/band_450_nm.tif",  # Duplicate 450nm
        "dataset/band_600nm.tif",
    ]
    with pytest.raises(ValueError, match="Duplicate wavelengths"):
        parse_and_sort_band_files(files)


def test_parse_and_sort_band_files_missing_wavelength():
    """Verify error when a filename does not contain wavelength information."""
    files = [
        "dataset/band_450nm.tif",
        "dataset/unknown_photo.tif",
    ]
    with pytest.raises(ValueError, match="Could not determine wavelength"):
        parse_and_sort_band_files(files)


def test_parse_and_sort_with_user_wavelength_dictionary():
    """Verify user can provide wavelength mapping when filenames are generic."""
    files = [
        "dataset/img_b.tif",
        "dataset/img_a.tif",
    ]
    user_dict = {
        "img_a.tif": 480.0,
        "img_b.tif": 620.0,
    }
    sorted_paths, sorted_wls = parse_and_sort_band_files(files, user_wavelengths=user_dict)
    assert sorted_wls == [480.0, 620.0]
    assert [p.name for p in sorted_paths] == ["img_a.tif", "img_b.tif"]
