"""
Tests for Image Loaders: Multiband TIFF, Band Sets, and In-Memory Streams.
"""

import io
from pathlib import Path
import numpy as np
import pytest
import tifffile

from src.data.image_loader import (
    create_synthetic_cube,
    load_band_files,
    load_band_folder,
    load_multiband_tiff,
    load_uploaded_band_files,
)


@pytest.fixture
def synthetic_multiband_tiff(tmp_path):
    """Create a temporary 5-band synthetic TIFF file."""
    file_path = tmp_path / "synthetic_drone_cube.tif"
    height, width, bands = 32, 48, 5
    # Generate distinct gradient values for each band
    data = np.zeros((bands, height, width), dtype=np.float32)
    for b in range(bands):
        data[b, :, :] = (b + 1) * 10.0 + np.linspace(0, 5, width)

    # Save as stacked TIFF pages
    tifffile.imwrite(str(file_path), data)
    return file_path, height, width, bands, data


@pytest.fixture
def synthetic_band_folder(tmp_path):
    """Create a temporary folder containing individual spectral band images."""
    folder = tmp_path / "drone_bands"
    folder.mkdir()

    height, width = 40, 50
    specs = [
        ("band_800nm.tif", 800.0, 80.0),
        ("band_450nm.tif", 450.0, 45.0),
        ("band_705nm.tif", 705.0, 70.5),
        ("band_550nm.tif", 550.0, 55.0),
        ("band_650nm.tif", 650.0, 65.0),
    ]

    for fname, wl, fill_val in specs:
        arr = np.full((height, width), fill_val, dtype=np.float32)
        tifffile.imwrite(str(folder / fname), arr)

    return folder, height, width, specs


def test_load_multiband_tiff_shape_and_values(synthetic_multiband_tiff):
    """Verify loading multiband TIFF produces correct (height, width, bands) cube."""
    path, h, w, b, raw_data = synthetic_multiband_tiff
    user_wls = [450.0, 550.0, 650.0, 705.0, 800.0]

    cube_obj = load_multiband_tiff(path, user_wavelengths=user_wls)

    # Dimensionality check: strictly (height, width, bands)
    assert cube_obj.shape == (h, w, b)
    assert cube_obj.height == h
    assert cube_obj.width == w
    assert cube_obj.bands == b

    # Value preservation check
    for band_idx in range(b):
        np.testing.assert_allclose(
            cube_obj.get_band(band_idx),
            raw_data[band_idx, :, :],
            rtol=1e-5,
        )

    # Wavelength ordering check
    assert cube_obj.has_wavelengths is True
    np.testing.assert_array_equal(cube_obj.wavelengths, user_wls)


def test_load_band_folder_sorting_and_stacking(synthetic_band_folder):
    """Verify loading band folder correctly extracts wavelengths, sorts, and stacks into cube."""
    folder, h, w, specs = synthetic_band_folder

    cube_obj = load_band_folder(folder)

    # Shape check
    assert cube_obj.shape == (h, w, 5)

    # Sorted wavelength check: must be strictly ascending
    expected_wls = [450.0, 550.0, 650.0, 705.0, 800.0]
    np.testing.assert_array_equal(cube_obj.wavelengths, expected_wls)

    # Verify band content matches sorted order
    # Band 0 should be 450nm (fill_val=45.0)
    assert cube_obj.get_band(0)[0, 0] == 45.0
    # Band 1 should be 550nm (fill_val=55.0)
    assert cube_obj.get_band(1)[0, 0] == 55.0
    # Band 2 should be 650nm (fill_val=65.0)
    assert cube_obj.get_band(2)[0, 0] == 65.0
    # Band 3 should be 705nm (fill_val=70.5)
    assert cube_obj.get_band(3)[0, 0] == 70.5
    # Band 4 should be 800nm (fill_val=80.0)
    assert cube_obj.get_band(4)[0, 0] == 80.0


def test_mismatched_image_dimensions_detection(tmp_path):
    """Verify loader detects and raises ValueError when band images have unequal sizes."""
    b1_path = tmp_path / "band_450nm.tif"
    b2_path = tmp_path / "band_550nm.tif"

    # Band 1 is 30x40, Band 2 is 32x40
    tifffile.imwrite(str(b1_path), np.ones((30, 40), dtype=np.float32))
    tifffile.imwrite(str(b2_path), np.ones((32, 40), dtype=np.float32))

    with pytest.raises(ValueError, match="Dimension mismatch"):
        load_band_files([b1_path, b2_path])


def test_duplicate_wavelength_detection_in_band_files(tmp_path):
    """Verify error when two files map to identical wavelength."""
    b1 = tmp_path / "band_550nm.tif"
    b2 = tmp_path / "channel_550_nm.tif"
    tifffile.imwrite(str(b1), np.ones((20, 20), dtype=np.float32))
    tifffile.imwrite(str(b2), np.ones((20, 20), dtype=np.float32))

    with pytest.raises(ValueError, match="Duplicate wavelengths"):
        load_band_files([b1, b2])


def test_missing_wavelength_handling(tmp_path):
    """Verify clear error when filenames lack wavelength info and no mapping is supplied."""
    b1 = tmp_path / "spectral_layer_A.tif"
    b2 = tmp_path / "spectral_layer_B.tif"
    tifffile.imwrite(str(b1), np.ones((20, 20), dtype=np.float32))
    tifffile.imwrite(str(b2), np.ones((20, 20), dtype=np.float32))

    with pytest.raises(ValueError, match="Could not determine wavelength"):
        load_band_files([b1, b2])

    # Resolves successfully when user supplies dictionary
    cube = load_band_files(
        [b1, b2],
        user_wavelengths={"spectral_layer_A.tif": 500.0, "spectral_layer_B.tif": 600.0},
    )
    assert cube.shape == (20, 20, 2)
    np.testing.assert_array_equal(cube.wavelengths, [500.0, 600.0])


def test_invalid_file_type_rejected(tmp_path):
    """Verify that RGB JPG/PNG files are rejected by the loader."""
    jpg = tmp_path / "drone_image.jpg"
    jpg.write_bytes(b"dummy_bytes")

    with pytest.raises(ValueError, match="File validation failed"):
        load_multiband_tiff(jpg)


def test_in_memory_buffer_loading():
    """Verify loading multiband TIFF from in-memory BytesIO (Streamlit upload workflow)."""
    raw_cube = np.random.rand(4, 25, 25).astype(np.float32)
    bio = io.BytesIO()
    tifffile.imwrite(bio, raw_cube)
    bio.seek(0)

    cube_obj = load_multiband_tiff(
        bio,
        user_wavelengths=[480.0, 560.0, 660.0, 830.0],
        source_name="in_memory_test.tif",
    )

    assert cube_obj.shape == (25, 25, 4)
    assert cube_obj.has_wavelengths is True
    assert cube_obj.source == "in_memory_test.tif"


def test_create_synthetic_cube():
    """Verify synthetic cube generator produces realistic (height, width, bands) cube."""
    cube = create_synthetic_cube(height=32, width=32)
    assert cube.shape == (32, 32, 9)
    assert cube.has_wavelengths is True
    assert cube.min_val >= 0.0
    assert cube.max_val <= 1.0
    assert cube.nan_count == 0
    assert cube.inf_count == 0


def test_load_multiband_geotiff_with_rasterio(tmp_path):
    """Verify rasterio loads GeoTIFF tags and metadata properly."""
    import rasterio

    geo_path = tmp_path / "sensor_multiband.tif"
    h, w, b = 16, 16, 4
    data = np.arange(h * w * b, dtype=np.float32).reshape((b, h, w))

    # Write using rasterio with band tags
    with rasterio.open(
        str(geo_path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=b,
        dtype="float32",
    ) as dst:
        dst.write(data)
        dst.update_tags(1, wavelength="450.0")
        dst.update_tags(2, wavelength="550.0")
        dst.update_tags(3, wavelength="650.0")
        dst.update_tags(4, wavelength="800.0")

    cube = load_multiband_tiff(geo_path)
    assert cube.shape == (h, w, b)
    assert cube.has_wavelengths is True
    np.testing.assert_array_equal(cube.wavelengths, [450.0, 550.0, 650.0, 800.0])


class MockUploadedFile:
    """Mock Streamlit UploadedFile object."""
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data

    def read(self) -> bytes:
        return self._data


def test_load_uploaded_band_files():
    """Verify loading multiple mock uploaded files as in Streamlit UI."""
    uploaded = []
    specs = [("band_450nm.tif", 450.0), ("band_650nm.tif", 650.0), ("band_800nm.tif", 800.0)]
    for fname, wl in specs:
        bio = io.BytesIO()
        tifffile.imwrite(bio, np.full((12, 12), wl, dtype=np.float32))
        uploaded.append(MockUploadedFile(fname, bio.getvalue()))

    cube = load_uploaded_band_files(uploaded)
    assert cube.shape == (12, 12, 3)
    np.testing.assert_array_equal(cube.wavelengths, [450.0, 650.0, 800.0])


def test_load_uploaded_band_files_rejects_rgb():
    """Verify load_uploaded_band_files rejects standard RGB formats."""
    files = [MockUploadedFile("drone_photo.jpg", b"123")]
    with pytest.raises(ValueError, match="RGB images detected"):
        load_uploaded_band_files(files)

