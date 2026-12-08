"""
Spectral Smoothing for Hyperspectral Data Cubes.

Applies the Savitzky-Golay polynomial filter strictly along the spectral (band)
dimension (axis=2) to reduce high-frequency sensor noise while preserving sharp
biochemical absorption features (such as the steep Red-Edge inflection).

CRITICAL SCIENTIFIC DIRECTIVE:
    Smoothing is strictly 1D along the spectral axis.
    Does NOT blur or filter spatial dimensions (height, width).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.signal import savgol_filter

from src.data.cube import HyperspectralCube


@dataclass
class SpectralSmoothingConfig:
    """Configuration for Savitzky-Golay spectral filtering."""

    window_length: int = 5  # Must be positive odd integer <= bands
    polyorder: int = 2  # Must be positive integer < window_length
    mode: str = "interp"  # Boundary extension mode for savgol_filter


def validate_smoothing_parameters(window_length: int, polyorder: int, num_bands: int) -> None:
    """Validate Savitzky-Golay filter parameter mathematical constraints.

    Args:
        window_length: Filter window length.
        polyorder: Polynomial fitting order.
        num_bands: Number of available spectral bands.

    Raises:
        ValueError: If constraints are violated.
    """
    if window_length <= 0:
        raise ValueError(f"Window length must be positive, got {window_length}.")

    if window_length % 2 == 0:
        raise ValueError(
            f"Savitzky-Golay window length must be an odd integer, got {window_length}."
        )

    if polyorder < 0:
        raise ValueError(f"Polynomial order must be non-negative, got {polyorder}.")

    if polyorder >= window_length:
        raise ValueError(
            f"Polynomial order ({polyorder}) must be strictly less than window length ({window_length})."
        )

    if window_length > num_bands:
        raise ValueError(
            f"Window length ({window_length}) cannot exceed total number of spectral bands ({num_bands})."
        )


def apply_savitzky_golay_smoothing(
    cube: HyperspectralCube,
    config: Optional[SpectralSmoothingConfig] = None,
    window_length: Optional[int] = None,
    polyorder: Optional[int] = None,
) -> HyperspectralCube:
    """Apply Savitzky-Golay filtering strictly along the spectral axis (axis=2).

    Preserves the original cube without modification.

    Args:
        cube: HyperspectralCube of shape (height, width, bands).
        config: Optional SpectralSmoothingConfig instance.
        window_length: Optional override for window length (odd int).
        polyorder: Optional override for polynomial order.

    Returns:
        New HyperspectralCube with smoothed spectral bands.

    Raises:
        ValueError: If smoothing parameters violate constraints.
    """
    cfg = config or SpectralSmoothingConfig()
    win_len = window_length if window_length is not None else cfg.window_length
    poly_ord = polyorder if polyorder is not None else cfg.polyorder

    validate_smoothing_parameters(win_len, poly_ord, cube.bands)

    # Work on a copy of the cube array
    data = np.copy(cube.cube).astype(np.float64)

    # Check for NaNs/Infs along the spectral axis
    has_nans = np.isnan(data).any()
    if has_nans:
        # Interpolate NaNs along spectral axis before Savitzky-Golay to prevent NaN propagation
        h, w, b = data.shape
        x_indices = np.arange(b)
        for i in range(h):
            for j in range(w):
                spectrum = data[i, j, :]
                nan_mask = np.isnan(spectrum)
                if nan_mask.any() and not nan_mask.all():
                    valid_idx = x_indices[~nan_mask]
                    valid_vals = spectrum[~nan_mask]
                    data[i, j, nan_mask] = np.interp(x_indices[nan_mask], valid_idx, valid_vals)

    # Apply savgol_filter along axis 2 (the spectral dimension: bands)
    smoothed_data = savgol_filter(
        data,
        window_length=win_len,
        polyorder=poly_ord,
        axis=2,
        mode=cfg.mode,
    ).astype(cube.dtype)

    # Provenance metadata
    new_meta = dict(cube.metadata)
    new_meta["spectral_smoothing"] = {
        "method": "savitzky_golay",
        "window_length": win_len,
        "polyorder": poly_ord,
        "axis": 2,
    }

    return HyperspectralCube(
        cube=smoothed_data,
        wavelengths=np.copy(cube.wavelengths) if cube.wavelengths is not None else None,
        wavelength_unit=cube.wavelength_unit,
        metadata=new_meta,
        source=cube.source,
        radiometric_status=cube.radiometric_status,
    )
