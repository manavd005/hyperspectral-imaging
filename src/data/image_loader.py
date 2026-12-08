"""
Hyperspectral Image Loader module.

Provides loaders to ingest:
1. Multiband TIFF / GeoTIFF files containing stacked spectral bands.
2. A folder or collection of individual spectral band TIFF images (e.g., drone captures).
3. In-memory file-like / byte buffers (for web interface uploads via Streamlit).

Standard Output:
    Every loader produces a standardized `HyperspectralCube` instance:
    cube.shape = (height, width, bands)
    wavelengths = 1D array of float64 in ascending order (or None if unavailable)

Dimensionality Documentation:
    Rasterio reads arrays in (bands, height, width) format.
    Our loader explicitly transposes this to (height, width, bands) using:
        `np.moveaxis(data, 0, -1)`
    Preserving coordinate alignment and numerical fidelity.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Image libraries
try:
    import rasterio
    from rasterio.io import MemoryFile
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from src.data.cube import HyperspectralCube
from src.data.validators import (
    validate_file_path,
    validate_band_files,
    validate_cube,
    ValidationReport,
)
from src.data.wavelength_parser import (
    parse_wavelength_from_filename,
    parse_and_sort_band_files,
)

logger = logging.getLogger(__name__)


def _extract_wavelengths_from_rasterio(src: Any) -> Optional[np.ndarray]:
    """Inspect rasterio tags, band descriptions, and metadata for spectral wavelengths.

    Scientific Requirement:
        Do NOT invent wavelength values. Return None if not explicitly present.
    """
    count = src.count
    candidate_wls: List[Optional[float]] = [None] * count

    # Strategy 1: Check band descriptions (e.g., '450nm', '550 nm', '0.705um')
    descriptions = src.descriptions or []
    if len(descriptions) == count and all(d for d in descriptions):
        parsed = [parse_wavelength_from_filename(str(d)) for d in descriptions]
        if all(p is not None for p in parsed):
            return np.array(parsed, dtype=np.float64)

    # Strategy 2: Check per-band tags (e.g. tag 'wavelength', 'center_wavelength')
    per_band_found = 0
    for b in range(1, count + 1):
        try:
            btags = src.tags(b) or {}
            for key in ["wavelength", "center_wavelength", "WAVELENGTH", "wl"]:
                if key in btags:
                    try:
                        candidate_wls[b - 1] = float(btags[key])
                        per_band_found += 1
                        break
                    except (ValueError, TypeError):
                        pass
        except Exception:
            break

    if per_band_found == count and all(w is not None for w in candidate_wls):
        return np.array(candidate_wls, dtype=np.float64)

    # Strategy 3: Check global tags for wavelength array (JSON list or comma-separated)
    gtags = src.tags() or {}
    for key in ["wavelengths", "wavelength", "WAVELENGTHS", "bands_wavelength"]:
        if key in gtags:
            val = gtags[key]
            # Try parsing JSON or comma-separated list
            try:
                if val.startswith("[") and val.endswith("]"):
                    parsed_list = json.loads(val)
                    if len(parsed_list) == count:
                        return np.array(parsed_list, dtype=np.float64)
                parts = [float(p.strip()) for p in val.replace(";", ",").split(",") if p.strip()]
                if len(parts) == count:
                    return np.array(parts, dtype=np.float64)
            except Exception:
                pass

    return None


def _extract_wavelengths_from_tifffile(tf: Any, count: int) -> Optional[np.ndarray]:
    """Inspect tifffile tags and descriptions for spectral wavelengths."""
    try:
        page = tf.pages[0]
        desc = getattr(page, "description", None) or ""
        if desc:
            # Check for JSON or key-value list of wavelengths
            match = re.search(r"wavelengths?\s*[:=]\s*(\[[^\]]+\])", desc, re.IGNORECASE)
            if match:
                parsed = json.loads(match.group(1))
                if len(parsed) == count:
                    return np.array(parsed, dtype=np.float64)
    except Exception:
        pass
    return None


def load_multiband_tiff(
    file_path_or_bytes: Union[str, Path, bytes, io.BytesIO],
    user_wavelengths: Optional[Sequence[float]] = None,
    source_name: Optional[str] = None,
) -> HyperspectralCube:
    """Load a multiband TIFF / GeoTIFF image into a standardized HyperspectralCube.

    Dimensions:
        Output cube shape is strictly (height, width, bands).
        Numerical values (reflectance, digital numbers) are preserved without modification.

    Args:
        file_path_or_bytes: File path on disk, raw bytes, or BytesIO buffer.
        user_wavelengths: Optional sequence of wavelengths if not present in metadata.
        source_name: Optional label for data source (useful for in-memory uploads).

    Returns:
        HyperspectralCube instance with shape (height, width, bands).

    Raises:
        FileNotFoundError: If disk path does not exist.
        ValueError: If file format is invalid or unsupported.
    """
    is_buffer = isinstance(file_path_or_bytes, (bytes, io.BytesIO))
    path_obj: Optional[Path] = None

    if not is_buffer:
        path_obj = Path(file_path_or_bytes)
        source_label = source_name or str(path_obj)
        # Validate file
        report = validate_file_path(path_obj)
        if not report.is_valid:
            error_msgs = "; ".join([e.message for e in report.errors])
            raise ValueError(f"File validation failed for '{path_obj.name}': {error_msgs}")
    else:
        source_label = source_name or "Uploaded Multiband TIFF Buffer"

    cube_array: Optional[np.ndarray] = None
    meta_dict: Dict[str, Any] = {}
    detected_wavelengths: Optional[np.ndarray] = None

    # Method A: rasterio (Preferred)
    if HAS_RASTERIO:
        try:
            if is_buffer:
                buf = (
                    file_path_or_bytes
                    if isinstance(file_path_or_bytes, bytes)
                    else file_path_or_bytes.getvalue()
                )
                with MemoryFile(buf) as memfile:
                    with memfile.open() as src:
                        count = src.count
                        height = src.height
                        width = src.width
                        # Read all bands: rasterio returns shape (bands, height, width)
                        raw = src.read()
                        # Explicitly transpose to (height, width, bands)
                        cube_array = np.moveaxis(raw, 0, -1)
                        meta_dict = {
                            "driver": src.driver,
                            "crs": str(src.crs) if src.crs else None,
                            "transform": list(src.transform) if src.transform else None,
                            "count": count,
                            "height": height,
                            "width": width,
                            "dtype": str(src.dtypes[0]),
                            "tags": src.tags(),
                        }
                        detected_wavelengths = _extract_wavelengths_from_rasterio(src)
            else:
                assert path_obj is not None
                with rasterio.open(str(path_obj)) as src:
                    count = src.count
                    height = src.height
                    width = src.width
                    # Read all bands: rasterio returns shape (bands, height, width)
                    raw = src.read()
                    # Explicitly transpose to (height, width, bands)
                    cube_array = np.moveaxis(raw, 0, -1)
                    meta_dict = {
                        "driver": src.driver,
                        "crs": str(src.crs) if src.crs else None,
                        "transform": list(src.transform) if src.transform else None,
                        "count": count,
                        "height": height,
                        "width": width,
                        "dtype": str(src.dtypes[0]),
                        "tags": src.tags(),
                    }
                    detected_wavelengths = _extract_wavelengths_from_rasterio(src)
        except Exception as e:
            logger.warning("Rasterio reading encountered an error, trying tifffile: %s", e)
            cube_array = None

    # Method B: tifffile (Reliable fallback and multi-page TIFF stack reader)
    if HAS_TIFFFILE and (cube_array is None or (cube_array is not None and cube_array.shape[-1] == 1)):
        try:
            if is_buffer:
                buf = (
                    file_path_or_bytes
                    if isinstance(file_path_or_bytes, bytes)
                    else file_path_or_bytes.getvalue()
                )
                with tifffile.TiffFile(io.BytesIO(buf)) as tf:
                    num_pages = len(tf.pages)
                    if num_pages > 1 or cube_array is None:
                        raw = tf.asarray()
                        meta_dict["num_pages"] = num_pages
                        tf_wls = _extract_wavelengths_from_tifffile(tf, num_pages)
                        if tf_wls is not None:
                            detected_wavelengths = tf_wls
                        if raw.ndim == 2:
                            cube_array = raw[:, :, np.newaxis]
                        elif raw.ndim == 3:
                            if num_pages > 1 and raw.shape[0] == num_pages:
                                cube_array = np.moveaxis(raw, 0, -1)
                            elif raw.shape[0] < raw.shape[1] and raw.shape[0] < raw.shape[2]:
                                cube_array = np.moveaxis(raw, 0, -1)
                            else:
                                cube_array = raw
            else:
                assert path_obj is not None
                with tifffile.TiffFile(str(path_obj)) as tf:
                    num_pages = len(tf.pages)
                    if num_pages > 1 or cube_array is None:
                        raw = tf.asarray()
                        meta_dict["num_pages"] = num_pages
                        tf_wls = _extract_wavelengths_from_tifffile(tf, num_pages)
                        if tf_wls is not None:
                            detected_wavelengths = tf_wls
                        if raw.ndim == 2:
                            cube_array = raw[:, :, np.newaxis]
                        elif raw.ndim == 3:
                            if num_pages > 1 and raw.shape[0] == num_pages:
                                cube_array = np.moveaxis(raw, 0, -1)
                            elif raw.shape[0] < raw.shape[1] and raw.shape[0] < raw.shape[2]:
                                cube_array = np.moveaxis(raw, 0, -1)
                            else:
                                cube_array = raw
        except Exception as e:
            logger.debug("Tifffile reading attempted: %s", e)

    # Method C: PIL (Single/multi-frame TIFF fallback)
    if cube_array is None and HAS_PIL:
        try:
            pil_img = (
                Image.open(file_path_or_bytes)
                if not isinstance(file_path_or_bytes, bytes)
                else Image.open(io.BytesIO(file_path_or_bytes))
            )
            frames = []
            frame_idx = 0
            while True:
                try:
                    pil_img.seek(frame_idx)
                    frames.append(np.array(pil_img))
                    frame_idx += 1
                except EOFError:
                    break
            if len(frames) == 1 and frames[0].ndim == 3:
                # RGB or multi-channel in 3rd dim
                cube_array = frames[0]
            elif len(frames) >= 1:
                cube_array = np.dstack(frames)
            meta_dict["pil_frames"] = len(frames)
        except Exception as e:
            raise ValueError(f"Failed to read TIFF image: {str(e)}")

    if cube_array is None:
        raise ValueError(
            "Could not load image. Please verify that the file is a valid TIFF/GeoTIFF format."
        )

    # Resolve wavelengths: User override > Detected metadata > None
    final_wavelengths: Optional[np.ndarray] = None
    if user_wavelengths is not None:
        final_wavelengths = np.asarray(user_wavelengths, dtype=np.float64)
    elif detected_wavelengths is not None:
        final_wavelengths = detected_wavelengths

    # Construct and return standardized HyperspectralCube
    return HyperspectralCube(
        cube=cube_array,
        wavelengths=final_wavelengths,
        metadata=meta_dict,
        source=source_label,
    )


def _read_single_band_image(
    file_or_bytes: Union[str, Path, bytes, io.BytesIO],
) -> np.ndarray:
    """Read a single-band 2D image from file path or buffer.

    Returns:
        2D NumPy array with shape (height, width).
    """
    # Try rasterio first
    if HAS_RASTERIO:
        try:
            if isinstance(file_or_or_buf := file_or_bytes, (bytes, io.BytesIO)):
                buf = (
                    file_or_or_buf
                    if isinstance(file_or_or_buf, bytes)
                    else file_or_or_buf.getvalue()
                )
                with MemoryFile(buf) as memfile:
                    with memfile.open() as src:
                        arr = src.read(1)
                        return arr
            else:
                with rasterio.open(str(file_or_bytes)) as src:
                    arr = src.read(1)
                    return arr
        except Exception:
            pass

    # Try tifffile
    if HAS_TIFFFILE:
        try:
            arr = tifffile.imread(file_or_bytes)
            if arr.ndim == 2:
                return arr
            elif arr.ndim == 3 and arr.shape[2] == 1:
                return arr[:, :, 0]
            elif arr.ndim == 3 and arr.shape[0] == 1:
                return arr[0, :, :]
        except Exception:
            pass

    # Try PIL
    if HAS_PIL:
        if isinstance(file_or_bytes, (bytes, io.BytesIO)):
            img = Image.open(
                io.BytesIO(file_or_bytes)
                if isinstance(file_or_bytes, bytes)
                else file_or_bytes
            )
        else:
            img = Image.open(str(file_or_bytes))
        arr = np.array(img)
        if arr.ndim == 2:
            return arr
        elif arr.ndim == 3:
            return arr[:, :, 0]

    raise ValueError(f"Unable to read band image data from source.")


def load_band_files(
    file_paths: Sequence[Union[str, Path]],
    user_wavelengths: Optional[Union[Dict[str, float], Sequence[float]]] = None,
    source_name: Optional[str] = None,
) -> HyperspectralCube:
    """Load and stack individual spectral band image files into a HyperspectralCube.

    Process:
    1. Validates files and extensions (rejecting RGB formats).
    2. Extracts wavelengths from filenames or user-provided mapping.
    3. Sorts files strictly by ascending wavelength.
    4. Loads all band images.
    5. Verifies every image has identical (height, width).
    6. Stacks slices into shape (height, width, bands).

    Args:
        file_paths: Sequence of file paths for each band image.
        user_wavelengths: Optional dictionary mapping filename/stem -> wavelength,
                          or sequence of wavelengths matching file order.
        source_name: Optional description of the dataset.

    Returns:
        HyperspectralCube instance with shape (height, width, bands) and sorted wavelengths.

    Raises:
        ValueError: If dimensions mismatch, wavelengths are missing/duplicate,
                    or files are invalid.
    """
    paths = [Path(p) for p in file_paths]
    val_report = validate_band_files(paths)
    if not val_report.is_valid:
        error_msgs = "; ".join([e.message for e in val_report.errors])
        raise ValueError(f"Band set validation failed: {error_msgs}")

    # Parse wavelengths and sort files by wavelength ascending
    sorted_paths, sorted_wls = parse_and_sort_band_files(paths, user_wavelengths)

    # Read the first band to establish reference spatial dimensions
    first_band = _read_single_band_image(sorted_paths[0])
    ref_h, ref_w = first_band.shape[:2]

    band_slices: List[np.ndarray] = [first_band]

    # Read remaining bands and verify dimensional consistency
    for p in sorted_paths[1:]:
        band_img = _read_single_band_image(p)
        h, w = band_img.shape[:2]
        if (h, w) != (ref_h, ref_w):
            raise ValueError(
                f"Dimension mismatch in band file '{p.name}': shape is ({h}, {w}), "
                f"expected ({ref_h}, {ref_w}) matching reference band '{sorted_paths[0].name}'."
            )
        band_slices.append(band_img)

    # Stack along third axis (bands): resulting shape is (height, width, bands)
    stacked_cube = np.dstack(band_slices)

    metadata = {
        "band_files": [p.name for p in sorted_paths],
        "band_count": len(sorted_paths),
        "source_paths": [str(p) for p in sorted_paths],
    }

    return HyperspectralCube(
        cube=stacked_cube,
        wavelengths=np.array(sorted_wls, dtype=np.float64),
        metadata=metadata,
        source=source_name or f"Folder/Set of {len(sorted_paths)} band images",
    )


def load_band_folder(
    folder_path: Union[str, Path],
    user_wavelengths: Optional[Union[Dict[str, float], Sequence[float]]] = None,
) -> HyperspectralCube:
    """Load all spectral band images from a directory.

    Searches the directory for supported TIFF/GeoTIFF files (.tif, .tiff, .geotiff).
    Rejects any folder containing only RGB images.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Directory not found: '{folder}'")
    if not folder.is_dir():
        raise NotADirectoryError(f"Path is not a directory: '{folder}'")

    # Find candidate files
    candidates = [
        f for f in folder.iterdir()
        if f.is_file() and not f.name.startswith(".")
    ]

    # Filter supported image files
    supported_files = [
        f for f in candidates
        if f.suffix.lower() in {".tif", ".tiff", ".geotiff"}
    ]

    # Check for RGB files to give explicit scientific rejection
    rgb_files = [
        f for f in candidates
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]

    if not supported_files and rgb_files:
        raise ValueError(
            f"The directory '{folder.name}' contains standard RGB images ({', '.join(f.name for f in rgb_files[:3])}), "
            "but no multi-band or spectral TIFF files. RGB imagery is not hyperspectral data."
        )

    if not supported_files:
        raise ValueError(
            f"No supported TIFF/GeoTIFF band files found in directory '{folder}'. "
            f"Expected extensions: .tif, .tiff, .geotiff."
        )

    return load_band_files(
        supported_files,
        user_wavelengths=user_wavelengths,
        source_name=f"Folder: {folder.name}",
    )


def load_uploaded_band_files(
    uploaded_files: Sequence[Any],
    user_wavelengths: Optional[Union[Dict[str, float], Sequence[float]]] = None,
) -> HyperspectralCube:
    """Load multiple uploaded band files (Streamlit UploadedFile objects or buffers).

    Args:
        uploaded_files: List of file-like objects with a `.name` attribute.
        user_wavelengths: Optional mapping or sequence of wavelengths.

    Returns:
        HyperspectralCube instance.
    """
    if not uploaded_files:
        raise ValueError("No files uploaded.")

    # Step 1: Validate file extensions
    filenames = [f.name for f in uploaded_files]
    rgb_names = [n for n in filenames if Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    if rgb_names:
        raise ValueError(
            f"RGB images detected in upload: {', '.join(rgb_names[:3])}. "
            "RGB imagery contains only 3 broad visual channels and is not hyperspectral data."
        )

    unsupported = [
        n for n in filenames
        if Path(n).suffix.lower() not in {".tif", ".tiff", ".geotiff"}
    ]
    if unsupported:
        raise ValueError(
            f"Unsupported file formats detected: {', '.join(unsupported[:3])}. "
            "Please upload TIFF/GeoTIFF files (.tif, .tiff)."
        )

    # Step 2: Determine wavelengths
    resolved: List[Tuple[Any, float]] = []
    user_dict = user_wavelengths if isinstance(user_wavelengths, dict) else {}

    for idx, f in enumerate(uploaded_files):
        wl: Optional[float] = None
        if user_wavelengths is not None and not isinstance(user_wavelengths, dict):
            if idx < len(user_wavelengths):
                wl = float(user_wavelengths[idx])
        elif f.name in user_dict:
            wl = float(user_dict[f.name])
        elif Path(f.name).stem in user_dict:
            wl = float(user_dict[Path(f.name).stem])
        else:
            wl = parse_wavelength_from_filename(f.name)

        if wl is None:
            raise ValueError(
                f"Could not extract wavelength from uploaded file '{f.name}'. "
                "Please specify wavelengths using the metadata input."
            )
        resolved.append((f, wl))

    # Check duplicates
    wls = [item[1] for item in resolved]
    dupes = [w for w in set(wls) if wls.count(w) > 1]
    if dupes:
        raise ValueError(f"Duplicate wavelengths detected in uploaded files: {dupes}.")

    # Sort by wavelength ascending
    resolved.sort(key=lambda item: item[1])

    # Step 3: Load slices and verify shapes
    first_file = resolved[0][0]
    first_bytes = first_file.getvalue() if hasattr(first_file, "getvalue") else first_file.read()
    first_band = _read_single_band_image(io.BytesIO(first_bytes))
    ref_h, ref_w = first_band.shape[:2]

    band_slices = [first_band]

    for f, _ in resolved[1:]:
        f_bytes = f.getvalue() if hasattr(f, "getvalue") else f.read()
        band_img = _read_single_band_image(io.BytesIO(f_bytes))
        h, w = band_img.shape[:2]
        if (h, w) != (ref_h, ref_w):
            raise ValueError(
                f"Dimension mismatch in uploaded file '{f.name}': shape is ({h}, {w}), "
                f"expected ({ref_h}, {ref_w}) matching '{first_file.name}'."
            )
        band_slices.append(band_img)

    stacked_cube = np.dstack(band_slices)
    sorted_wls = [item[1] for item in resolved]

    return HyperspectralCube(
        cube=stacked_cube,
        wavelengths=np.array(sorted_wls, dtype=np.float64),
        metadata={"uploaded_files": [f.name for f, _ in resolved]},
        source=f"Uploaded set of {len(resolved)} band files",
    )


def create_synthetic_cube(
    height: int = 64,
    width: int = 64,
    wavelengths: Optional[Sequence[float]] = None,
    dtype: np.dtype = np.float32,
    seed: int = 42,
) -> HyperspectralCube:
    """Generate a realistic synthetic hyperspectral vegetation cube for testing.

    Simulates typical vegetation reflectance with:
    - Green peak (~550 nm)
    - Chlorophyll absorption red dip (~670 nm)
    - Red edge slope (~700-740 nm)
    - Near-infrared (NIR) plateau (~750-900 nm)
    """
    if wavelengths is None:
        wavelengths = [450.0, 500.0, 550.0, 600.0, 650.0, 705.0, 750.0, 800.0, 850.0]

    wls = np.asarray(wavelengths, dtype=np.float64)
    bands = len(wls)

    rng = np.random.default_rng(seed)

    # Base vegetation spectral signature profile normalized between 0.05 and 0.65
    sig = []
    for wl in wls:
        if wl < 500:
            val = 0.05 + 0.03 * ((wl - 450) / 50)
        elif wl < 600:
            val = 0.08 + 0.07 * np.sin(np.pi * (wl - 500) / 100)  # Green peak
        elif wl < 680:
            val = 0.06 - 0.02 * ((wl - 600) / 80)                 # Chlorophyll absorption
        elif wl < 750:
            val = 0.04 + 0.45 * ((wl - 680) / 70)                 # Red-Edge steep rise
        else:
            val = 0.49 + 0.05 * np.exp(-(wl - 750) / 200)         # NIR plateau
        sig.append(max(0.02, val))
    sig_arr = np.array(sig, dtype=np.float32)

    # Spatial pattern: gradient + localized canopy patches
    y_coords, x_coords = np.mgrid[0:height, 0:width]
    spatial_factor = 0.8 + 0.4 * (y_coords / height) + 0.1 * np.sin(x_coords / 5.0)

    # Assemble cube (height, width, bands)
    cube = np.zeros((height, width, bands), dtype=dtype)
    for b in range(bands):
        noise = rng.normal(0, 0.015, (height, width)).astype(dtype)
        band_data = (spatial_factor * sig_arr[b] + noise)
        cube[:, :, b] = np.clip(band_data, 0.0, 1.0)

    return HyperspectralCube(
        cube=cube,
        wavelengths=wls,
        metadata={"generator": "synthetic_vegetation_cube", "seed": seed},
        source="Synthetic Hyperspectral Cube",
    )
