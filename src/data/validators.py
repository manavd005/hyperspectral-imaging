"""
Validation module for Hyperspectral Image inputs and data structures.

Enforces strict domain requirements for remote sensing and hyperspectral data:
- Rejects RGB visual images (JPG, PNG) with scientific explanations.
- Validates multi-band TIFF / GeoTIFF formats.
- Ensures dimensional consistency across individual band images.
- Verifies integrity, order, and physical plausibility of spectral wavelengths.
- Detects NaN, infinite, or corrupted values without silent data mutation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


class ValidationSeverity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass
class ValidationIssue:
    """Represents a single validation finding."""

    severity: ValidationSeverity
    code: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity.value,
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class ValidationReport:
    """Container for validation outcomes, errors, and warnings."""

    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.WARNING]

    @property
    def info_messages(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.INFO]

    def add_error(self, code: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.issues.append(
            ValidationIssue(ValidationSeverity.ERROR, code, message, details or {})
        )
        self.is_valid = False

    def add_warning(self, code: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.issues.append(
            ValidationIssue(ValidationSeverity.WARNING, code, message, details or {})
        )

    def add_info(self, code: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.issues.append(
            ValidationIssue(ValidationSeverity.INFO, code, message, details or {})
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "info_count": len(self.info_messages),
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
        }


# Supported and explicitly rejected file extension definitions
SUPPORTED_TIFF_EXTENSIONS = {".tif", ".tiff", ".geotiff"}
REJECTED_RGB_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def validate_file_path(path: Union[str, Path]) -> ValidationReport:
    """Validate existence, permissions, and extension of an image file."""
    report = ValidationReport(is_valid=True)
    file_path = Path(path)

    if not file_path.exists():
        report.add_error(
            "FILE_NOT_FOUND",
            f"Specified path does not exist: '{file_path}'",
            {"path": str(file_path)},
        )
        return report

    if not file_path.is_file():
        report.add_error(
            "NOT_A_FILE",
            f"Specified path is not a file: '{file_path}'",
            {"path": str(file_path)},
        )
        return report

    try:
        size = file_path.stat().st_size
        if size == 0:
            report.add_error(
                "EMPTY_FILE",
                f"File '{file_path.name}' is empty (0 bytes).",
                {"path": str(file_path), "size": 0},
            )
            return report
    except Exception as e:
        report.add_error(
            "FILE_ACCESS_ERROR",
            f"Cannot read file properties for '{file_path}': {str(e)}",
            {"error": str(e)},
        )
        return report

    ext = file_path.suffix.lower()

    if ext in REJECTED_RGB_EXTENSIONS:
        report.add_error(
            "UNSUPPORTED_RGB_FORMAT",
            f"Standard RGB format '{ext.upper()}' ({file_path.name}) is not accepted as hyperspectral input. "
            "RGB imagery contains only 3 broad visual channels (Red, Green, Blue) and lacks "
            "the contiguous narrow spectral bands required for narrowband vegetation indices "
            "(e.g., NDRE, PRI, Red-Edge position) and biochemical crop stress analysis. "
            "Please provide a multiband TIFF/GeoTIFF or separate spectral band TIFF files.",
            {"extension": ext, "filename": file_path.name},
        )
        return report

    if ext not in SUPPORTED_TIFF_EXTENSIONS:
        report.add_error(
            "UNSUPPORTED_FILE_TYPE",
            f"File extension '{ext}' is not supported. Supported formats: {', '.join(sorted(SUPPORTED_TIFF_EXTENSIONS))}.",
            {"extension": ext, "supported": list(SUPPORTED_TIFF_EXTENSIONS)},
        )
        return report

    return report


def validate_band_files(
    file_paths: Sequence[Union[str, Path]],
) -> ValidationReport:
    """Validate a collection of individual spectral band files.

    Checks:
    - Non-empty collection
    - Supported extensions for all files
    - Explicit rejection if RGB files are provided
    - Minimum band count for multispectral / hyperspectral analysis
    """
    report = ValidationReport(is_valid=True)

    if not file_paths:
        report.add_error("EMPTY_BAND_SET", "No band files were provided.", {})
        return report

    paths = [Path(p) for p in file_paths]

    rgb_found = []
    unsupported_found = []
    missing_files = []

    for p in paths:
        if not p.exists():
            missing_files.append(p.name)
            continue
        ext = p.suffix.lower()
        if ext in REJECTED_RGB_EXTENSIONS:
            rgb_found.append(p.name)
        elif ext not in SUPPORTED_TIFF_EXTENSIONS:
            unsupported_found.append(p.name)

    if missing_files:
        report.add_error(
            "FILES_NOT_FOUND",
            f"{len(missing_files)} band file(s) do not exist: {', '.join(missing_files[:5])}",
            {"missing": missing_files},
        )

    if rgb_found:
        report.add_error(
            "UNSUPPORTED_RGB_FORMAT",
            f"{len(rgb_found)} file(s) are RGB formats ({', '.join(rgb_found[:3])}). "
            "Standard RGB images cannot be used as hyperspectral spectral bands.",
            {"rgb_files": rgb_found},
        )

    if unsupported_found:
        report.add_error(
            "UNSUPPORTED_FILE_TYPE",
            f"{len(unsupported_found)} file(s) have unsupported extensions ({', '.join(unsupported_found[:3])}).",
            {"unsupported_files": unsupported_found},
        )

    if len(paths) < 2:
        report.add_error(
            "INSUFFICIENT_BANDS",
            f"Only {len(paths)} band file provided. A hyperspectral/multispectral cube requires at least 2 bands.",
            {"band_count": len(paths)},
        )
    elif len(paths) < 4:
        report.add_warning(
            "LOW_SPECTRAL_RESOLUTION",
            f"Only {len(paths)} bands detected. Remote-sensing crop stress indices (e.g. Red-Edge, NIR, Green) "
            "typically benefit from 4 or more spectral channels.",
            {"band_count": len(paths)},
        )

    return report


def validate_wavelengths(
    wavelengths: Optional[Union[np.ndarray, Sequence[float]]],
    num_bands: int,
    tolerance_nm: float = 0.1,
) -> ValidationReport:
    """Validate spectral wavelength metadata against scientific physical constraints."""
    report = ValidationReport(is_valid=True)

    if wavelengths is None:
        report.add_warning(
            "MISSING_WAVELENGTHS",
            "Wavelength information is missing. Wavelengths are required for narrowband "
            "indices (NDVI, NDRE, PRI) and spectral profile inspection. Please supply wavelength metadata.",
            {"num_bands": num_bands},
        )
        return report

    wl_array = np.asarray(wavelengths, dtype=np.float64)

    if wl_array.ndim != 1:
        report.add_error(
            "INVALID_WAVELENGTH_SHAPE",
            f"Wavelength array must be 1D, got shape {wl_array.shape}.",
            {"shape": wl_array.shape},
        )
        return report

    if len(wl_array) != num_bands:
        report.add_error(
            "WAVELENGTH_COUNT_MISMATCH",
            f"Wavelength count ({len(wl_array)}) does not match band count ({num_bands}).",
            {"wavelength_count": len(wl_array), "band_count": num_bands},
        )
        return report

    # Check for NaN or Inf in wavelengths
    if np.isnan(wl_array).any() or np.isinf(wl_array).any():
        report.add_error(
            "CORRUPT_WAVELENGTH_VALUES",
            "Wavelength array contains NaN or Infinite values.",
            {"nan_count": int(np.isnan(wl_array).sum()), "inf_count": int(np.isinf(wl_array).sum())},
        )
        return report

    # Check for non-positive wavelengths
    if (wl_array <= 0).any():
        report.add_error(
            "NON_POSITIVE_WAVELENGTH",
            f"Found non-positive wavelength values: {wl_array[wl_array <= 0].tolist()}",
            {"non_positive": wl_array[wl_array <= 0].tolist()},
        )

    # Check for duplicate wavelengths
    unique_wl = np.unique(np.round(wl_array, decimals=2))
    if len(unique_wl) < len(wl_array):
        # find duplicates
        dupes = []
        for val in unique_wl:
            if np.sum(np.isclose(wl_array, val, atol=tolerance_nm)) > 1:
                dupes.append(float(val))
        report.add_error(
            "DUPLICATE_WAVELENGTHS",
            f"Duplicate spectral wavelengths detected: {dupes}. Each band must have a distinct center wavelength.",
            {"duplicates": dupes},
        )

    # Check plausibility in remote-sensing domain (350 nm - 14,000 nm)
    if (wl_array < 350.0).any() or (wl_array > 14000.0).any():
        report.add_warning(
            "UNUSUAL_WAVELENGTH_RANGE",
            f"Some wavelengths fall outside typical remote-sensing spectrum (350 nm to 14000 nm): "
            f"min={wl_array.min():.1f} nm, max={wl_array.max():.1f} nm. "
            "Please confirm wavelength units are in nanometers (nm).",
            {"min_nm": float(wl_array.min()), "max_nm": float(wl_array.max())},
        )

    # Check if sorted
    if not np.all(np.diff(wl_array) >= 0):
        report.add_warning(
            "UNSORTED_WAVELENGTHS",
            "Wavelength array is not in monotonically increasing order. "
            "Bands should ideally be sorted by ascending wavelength.",
            {},
        )

    return report


def validate_cube(
    cube: np.ndarray,
    wavelengths: Optional[Union[np.ndarray, Sequence[float]]] = None,
) -> ValidationReport:
    """Validate a loaded 3D hyperspectral cube and associated metadata.

    Convention:
        cube.shape == (height, width, bands)
    """
    report = ValidationReport(is_valid=True)

    if not isinstance(cube, np.ndarray):
        report.add_error(
            "INVALID_CUBE_TYPE",
            f"Cube must be a NumPy ndarray, got {type(cube).__name__}.",
            {"type": type(cube).__name__},
        )
        return report

    if cube.ndim != 3:
        report.add_error(
            "INVALID_CUBE_DIMENSIONS",
            f"Cube must have 3 dimensions (height, width, bands), got shape {cube.shape}.",
            {"shape": cube.shape, "ndim": cube.ndim},
        )
        return report

    height, width, bands = cube.shape

    if height <= 0 or width <= 0:
        report.add_error(
            "ZERO_SPATIAL_DIMENSIONS",
            f"Spatial dimensions must be positive, got height={height}, width={width}.",
            {"height": height, "width": width},
        )

    if bands < 2:
        report.add_error(
            "INSUFFICIENT_BANDS",
            f"Hyperspectral cube must have at least 2 bands, got {bands}.",
            {"bands": bands},
        )
    elif bands < 4:
        report.add_warning(
            "LOW_SPECTRAL_RESOLUTION",
            f"Cube contains only {bands} bands. Hyperspectral analysis typically operates with dozens of contiguous channels.",
            {"bands": bands},
        )

    # NaN checking
    nan_count = int(np.isnan(cube).sum())
    total_elements = cube.size
    if nan_count > 0:
        nan_percent = (nan_count / total_elements) * 100.0
        report.add_warning(
            "NAN_VALUES_DETECTED",
            f"Detected {nan_count:,} NaN values ({nan_percent:.2f}% of pixels across cube). "
            "NaNs may cause calculation artifacts in downstream vegetation indices.",
            {"nan_count": nan_count, "nan_percentage": nan_percent},
        )

    # Inf checking
    inf_count = int(np.isinf(cube).sum())
    if inf_count > 0:
        inf_percent = (inf_count / total_elements) * 100.0
        report.add_warning(
            "INF_VALUES_DETECTED",
            f"Detected {inf_count:,} infinite values ({inf_percent:.2f}% of pixels across cube). "
            "Infinite values must be addressed during preprocessing.",
            {"inf_count": inf_count, "inf_percentage": inf_percent},
        )

    # Constant or empty data check
    if nan_count == total_elements:
        report.add_error(
            "ALL_NAN_CUBE",
            "Hyperspectral cube contains only NaN values.",
            {},
        )
    else:
        min_v = float(np.nanmin(cube))
        max_v = float(np.nanmax(cube))
        if min_v == max_v:
            report.add_warning(
                "CONSTANT_VALUE_CUBE",
                f"All valid pixels in the cube have identical constant value: {min_v}.",
                {"constant_value": min_v},
            )

    # Wavelength validation if provided
    wl_report = validate_wavelengths(wavelengths, bands)
    for issue in wl_report.issues:
        report.issues.append(issue)
        if issue.severity == ValidationSeverity.ERROR:
            report.is_valid = False

    return report
