"""
Data Inspection System for Hyperspectral Data Cubes.

Analyzes spatial, spectral, numerical, and per-band characteristics
prior to preprocessing without mutating the underlying data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.data.cube import HyperspectralCube


@dataclass
class BandStatistics:
    """Statistical summary for an individual spectral band."""

    band_index: int  # 0-based index
    band_number: int  # 1-based display number
    wavelength: Optional[float]
    wavelength_unit: str
    min_val: float
    max_val: float
    mean_val: float
    std_val: float
    nan_count: int
    nan_percentage: float
    inf_count: int
    inf_percentage: float
    noise_score: float  # Estimated noise metric (median absolute deviation of 2nd differences)

    def to_dict(self) -> Dict[str, Any]:
        wl_str = f"{self.wavelength:.1f}" if self.wavelength is not None else "N/A"
        return {
            "Band": self.band_number,
            "0-based Index": self.band_index,
            f"Wavelength ({self.wavelength_unit})": wl_str,
            "Min": round(self.min_val, 4),
            "Max": round(self.max_val, 4),
            "Mean": round(self.mean_val, 4),
            "Std Dev": round(self.std_val, 4),
            "NaN %": round(self.nan_percentage, 2),
            "Inf %": round(self.inf_percentage, 2),
            "Noise Score": round(self.noise_score, 4),
        }


@dataclass
class CubeInspectionReport:
    """Comprehensive inspection report for a hyperspectral data cube."""

    # Spatial Information
    height: int
    width: int
    total_pixels: int

    # Spectral Information
    number_of_bands: int
    min_wavelength: Optional[float]
    max_wavelength: Optional[float]
    wavelength_unit: str
    mean_wavelength_spacing: Optional[float]
    min_wavelength_spacing: Optional[float]
    max_wavelength_spacing: Optional[float]
    is_evenly_spaced: bool
    duplicate_wavelengths: List[float]

    # Numerical Information
    dtype: str
    global_min: float
    global_max: float
    global_mean: float
    global_std: float
    total_nan_count: int
    nan_percentage: float
    total_inf_count: int
    inf_percentage: float

    # Per-band Statistics
    bands: List[BandStatistics] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert per-band statistics to a pandas DataFrame."""
        return pd.DataFrame([b.to_dict() for b in self.bands])

    def summary(self) -> Dict[str, Any]:
        """Dictionary summary of global cube characteristics."""
        return {
            "spatial": {
                "height": self.height,
                "width": self.width,
                "total_pixels": self.total_pixels,
            },
            "spectral": {
                "number_of_bands": self.number_of_bands,
                "min_wavelength": self.min_wavelength,
                "max_wavelength": self.max_wavelength,
                "wavelength_unit": self.wavelength_unit,
                "mean_spacing": self.mean_wavelength_spacing,
                "is_evenly_spaced": self.is_evenly_spaced,
                "duplicates": self.duplicate_wavelengths,
            },
            "numerical": {
                "dtype": self.dtype,
                "global_min": self.global_min,
                "global_max": self.global_max,
                "global_mean": self.global_mean,
                "global_std": self.global_std,
                "nan_count": self.total_nan_count,
                "nan_percentage": self.nan_percentage,
                "inf_count": self.total_inf_count,
                "inf_percentage": self.inf_percentage,
            },
        }


def _estimate_spatial_noise(band_slice: np.ndarray) -> float:
    """Estimate high-frequency spatial noise using median absolute deviation of 2D laplacian."""
    finite = band_slice[np.isfinite(band_slice)]
    if finite.size < 4:
        return 0.0

    # Quick 2nd difference approximation along rows and columns on finite-filled slice
    if band_slice.shape[0] >= 3 and band_slice.shape[1] >= 3:
        med_val = float(np.median(finite))
        clean_slice = np.nan_to_num(band_slice, nan=med_val, posinf=med_val, neginf=med_val)
        diff_y = np.diff(clean_slice, n=2, axis=0)
        diff_x = np.diff(clean_slice, n=2, axis=1)
        if diff_y.size > 0 and diff_x.size > 0:
            mad_y = float(np.median(np.abs(diff_y - np.median(diff_y))))
            mad_x = float(np.median(np.abs(diff_x - np.median(diff_x))))
            return (mad_y + mad_x) / 2.0

    # Fallback to standard deviation of finite values
    return float(np.std(finite))


def inspect_cube(cube: HyperspectralCube) -> CubeInspectionReport:
    """Inspect spatial, spectral, numerical, and per-band characteristics of a cube.

    Args:
        cube: HyperspectralCube to inspect.

    Returns:
        Structured CubeInspectionReport with comprehensive statistics.
    """
    h, w, b = cube.shape
    total_pixels = h * w
    total_elements = cube.cube.size

    # Numerical characteristics
    nan_count = cube.nan_count
    inf_count = cube.inf_count
    nan_pct = (nan_count / total_elements * 100.0) if total_elements > 0 else 0.0
    inf_pct = (inf_count / total_elements * 100.0) if total_elements > 0 else 0.0

    finite_mask = np.isfinite(cube.cube)
    if np.any(finite_mask):
        finite_vals = cube.cube[finite_mask]
        global_min = float(np.min(finite_vals))
        global_max = float(np.max(finite_vals))
        global_mean = float(np.mean(finite_vals))
        global_std = float(np.std(finite_vals))
    else:
        global_min = 0.0
        global_max = 0.0
        global_mean = 0.0
        global_std = 0.0

    # Spectral characteristics
    wls = cube.wavelengths
    min_wl: Optional[float] = None
    max_wl: Optional[float] = None
    mean_spacing: Optional[float] = None
    min_spacing: Optional[float] = None
    max_spacing: Optional[float] = None
    is_evenly_spaced = False
    duplicate_wls: List[float] = []

    if wls is not None and len(wls) > 0:
        min_wl = float(np.min(wls))
        max_wl = float(np.max(wls))
        if len(wls) > 1:
            diffs = np.diff(wls)
            mean_spacing = float(np.mean(diffs))
            min_spacing = float(np.min(diffs))
            max_spacing = float(np.max(diffs))
            # Approximately evenly spaced within 5% tolerance
            is_evenly_spaced = bool(np.allclose(diffs, mean_spacing, rtol=0.05, atol=0.1))

        # Check for duplicates
        unique_wls, counts = np.unique(np.round(wls, 2), return_counts=True)
        duplicate_wls = [float(u) for u, c in zip(unique_wls, counts) if c > 1]

    # Per-band analysis
    band_stats_list: List[BandStatistics] = []
    for band_idx in range(b):
        band_slice = cube.get_band(band_idx)
        b_nan = int(np.isnan(band_slice).sum())
        b_inf = int(np.isinf(band_slice).sum())
        b_nan_pct = (b_nan / total_pixels * 100.0) if total_pixels > 0 else 0.0
        b_inf_pct = (b_inf / total_pixels * 100.0) if total_pixels > 0 else 0.0

        b_finite_mask = np.isfinite(band_slice)
        if np.any(b_finite_mask):
            b_finite = band_slice[b_finite_mask]
            b_min = float(np.min(b_finite))
            b_max = float(np.max(b_finite))
            b_mean = float(np.mean(b_finite))
            b_std = float(np.std(b_finite))
        else:
            b_min = 0.0
            b_max = 0.0
            b_mean = 0.0
            b_std = 0.0

        noise_score = _estimate_spatial_noise(band_slice)
        wl_val = float(wls[band_idx]) if wls is not None else None

        band_stats_list.append(
            BandStatistics(
                band_index=band_idx,
                band_number=band_idx + 1,
                wavelength=wl_val,
                wavelength_unit=cube.wavelength_unit,
                min_val=b_min,
                max_val=b_max,
                mean_val=b_mean,
                std_val=b_std,
                nan_count=b_nan,
                nan_percentage=b_nan_pct,
                inf_count=b_inf,
                inf_percentage=b_inf_pct,
                noise_score=noise_score,
            )
        )

    return CubeInspectionReport(
        height=h,
        width=w,
        total_pixels=total_pixels,
        number_of_bands=b,
        min_wavelength=min_wl,
        max_wavelength=max_wl,
        wavelength_unit=cube.wavelength_unit,
        mean_wavelength_spacing=mean_spacing,
        min_wavelength_spacing=min_spacing,
        max_wavelength_spacing=max_spacing,
        is_evenly_spaced=is_evenly_spaced,
        duplicate_wavelengths=duplicate_wls,
        dtype=str(cube.dtype),
        global_min=global_min,
        global_max=global_max,
        global_mean=global_mean,
        global_std=global_std,
        total_nan_count=nan_count,
        nan_percentage=nan_pct,
        total_inf_count=inf_count,
        inf_percentage=inf_pct,
        bands=band_stats_list,
    )
