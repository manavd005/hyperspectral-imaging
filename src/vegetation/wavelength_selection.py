"""
Wavelength-Aware Spectral Band Selection.

Identifies the closest physical spectral band in a HyperspectralCube
corresponding to a requested target wavelength within a strict tolerance.

CRITICAL SCIENTIFIC DIRECTIVE:
    Never assume fixed band numbers (e.g., band 20 = red, band 40 = NIR).
    Remote sensing platforms utilize sensor-specific band sets. Bands must be selected
    by inspecting actual calibrated wavelengths against user-defined tolerance.
    If no available band satisfies the tolerance constraint, the calculation is aborted
    rather than silently substituting an inappropriate wavelength.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np

from src.data.cube import HyperspectralCube


@dataclass
class BandSelectionResult:
    """Outcome of attempting to match a target wavelength."""

    target_wavelength: float
    role: str
    tolerance_nm: float
    is_available: bool
    selected_wavelength: Optional[float] = None
    band_index: Optional[int] = None
    difference_nm: Optional[float] = None
    reason: str = ""

    @property
    def is_matched(self) -> bool:
        return self.is_available

    def __repr__(self) -> str:
        if self.is_available:
            assert self.selected_wavelength is not None
            assert self.difference_nm is not None
            return (
                f"<BandSelection [{self.role}]: Target={self.target_wavelength:.1f}nm, "
                f"Selected={self.selected_wavelength:.1f}nm (idx={self.band_index}, "
                f"Δ={self.difference_nm:.1f}nm)>"
            )
        return (
            f"<BandSelection [{self.role}]: Target={self.target_wavelength:.1f}nm, "
            f"UNAVAILABLE ({self.reason})>"
        )


def find_nearest_band(
    cube: Union[HyperspectralCube, np.ndarray, Sequence[float]],
    target_wavelength: float,
    role: str = "target",
    tolerance_nm: float = 15.0,
) -> BandSelectionResult:
    """Locate the nearest available spectral band to a target wavelength within tolerance.

    Args:
        cube: HyperspectralCube or Sequence of center wavelengths in nm.
        target_wavelength: Desired spectral wavelength in nanometers (e.g., 665.0 nm).
        role: Label for the spectral band (e.g., "RED", "NIR", "GREEN").
        tolerance_nm: Maximum allowable absolute difference in nanometers.

    Returns:
        BandSelectionResult indicating availability, chosen index, and delta.
    """
    if isinstance(cube, HyperspectralCube):
        if not cube.has_wavelengths or cube.wavelengths is None or len(cube.wavelengths) == 0:
            return BandSelectionResult(
                target_wavelength=target_wavelength,
                role=role,
                tolerance_nm=tolerance_nm,
                is_available=False,
                reason="Hyperspectral cube does not contain wavelength metadata.",
            )
        wls = cube.wavelengths
    else:
        if cube is None or len(cube) == 0:
            return BandSelectionResult(
                target_wavelength=target_wavelength,
                role=role,
                tolerance_nm=tolerance_nm,
                is_available=False,
                reason="Wavelength list is empty or None.",
            )
        wls = np.asarray(cube, dtype=np.float64)

    diffs = np.abs(wls - target_wavelength)
    best_idx = int(np.argmin(diffs))
    min_diff = float(diffs[best_idx])
    actual_wl = float(wls[best_idx])

    if min_diff <= tolerance_nm:
        return BandSelectionResult(
            target_wavelength=target_wavelength,
            role=role,
            tolerance_nm=tolerance_nm,
            is_available=True,
            selected_wavelength=actual_wl,
            band_index=best_idx,
            difference_nm=min_diff,
            reason=f"Matched within ±{tolerance_nm:.1f} nm (diff: {min_diff:.2f} nm).",
        )

    return BandSelectionResult(
        target_wavelength=target_wavelength,
        role=role,
        tolerance_nm=tolerance_nm,
        is_available=False,
        selected_wavelength=actual_wl,
        band_index=best_idx,
        difference_nm=min_diff,
        reason=(
            f"Nearest available band ({actual_wl:.1f} nm) deviates by {min_diff:.1f} nm, "
            f"exceeding maximum tolerance of ±{tolerance_nm:.1f} nm."
        ),
    )


def extract_band_by_wavelength(
    cube: HyperspectralCube,
    target_wavelength: float,
    role: str = "target",
    tolerance_nm: float = 15.0,
) -> Tuple[BandSelectionResult, Optional[np.ndarray]]:
    """Locate band and extract its 2D spatial slice (height, width) if available.

    Args:
        cube: HyperspectralCube instance.
        target_wavelength: Target wavelength in nm.
        role: Label for the band.
        tolerance_nm: Allowable tolerance in nm.

    Returns:
        Tuple of (BandSelectionResult, Optional[2D numpy array]).
    """
    selection = find_nearest_band(
        cube=cube,
        target_wavelength=target_wavelength,
        role=role,
        tolerance_nm=tolerance_nm,
    )
    if selection.is_available and selection.band_index is not None:
        return selection, cube.get_band(selection.band_index)
    return selection, None
