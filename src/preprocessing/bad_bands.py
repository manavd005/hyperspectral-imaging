"""
Bad-Band Detection and Removal for Hyperspectral Data Cubes.

Provides two decoupled identification mechanisms:
1. Automatic quality-based detection: identifies bands with excessive missing values,
   infinities, zero variance (dead detector), or outlier noise.
2. User-configurable wavelength exclusion: permits optional exclusion of specific
   sensor-dependent or user-specified spectral ranges (e.g., [(1350, 1420), (1800, 1950)]).

CRITICAL SCIENTIFIC DIRECTIVE:
    Specific wavelength ranges (such as atmospheric absorption dips) are NOT hard-coded
    universally for every dataset, because spectral coverage and calibration protocols
    vary across airborne sensors. Exclusions must be user-configured or justified by data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.data.cube import HyperspectralCube
from src.preprocessing.inspection import CubeInspectionReport, inspect_cube


@dataclass
class BadBandsResult:
    """Outcome of bad-band identification."""

    bad_band_indices: List[int]  # 0-based band indices recommended for exclusion
    bad_wavelengths: List[float]  # Corresponding center wavelengths
    reasons: Dict[int, List[str]]  # band_index -> list of explanation strings
    auto_flagged_indices: List[int]  # Flagged by automated quality metrics
    user_excluded_indices: List[int]  # Flagged by user wavelength range exclusion
    retained_indices: List[int]  # 0-based indices of clean bands to retain

    @property
    def num_bad_bands(self) -> int:
        return len(self.bad_band_indices)

    @property
    def num_retained_bands(self) -> int:
        return len(self.retained_indices)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_bad_bands": self.num_bad_bands,
            "retained_bands": self.num_retained_bands,
            "auto_flagged_count": len(self.auto_flagged_indices),
            "user_excluded_count": len(self.user_excluded_indices),
            "bad_band_indices": self.bad_band_indices,
            "bad_wavelengths": [round(w, 2) for w in self.bad_wavelengths],
            "reasons": {int(k): v for k, v in self.reasons.items()},
        }


def detect_bad_bands(
    cube: HyperspectralCube,
    inspection: Optional[CubeInspectionReport] = None,
    auto_detect: bool = True,
    nan_threshold_pct: float = 20.0,
    flag_infinities: bool = True,
    flag_zero_variance: bool = True,
    flag_high_noise: bool = True,
    noise_mad_multiplier: float = 3.5,
    user_wavelength_exclusions: Optional[Sequence[Tuple[float, float]]] = None,
) -> BadBandsResult:
    """Identify bad spectral bands using automated quality checks and user exclusion windows.

    Args:
        cube: HyperspectralCube to analyze.
        inspection: Pre-computed CubeInspectionReport (computed if None).
        auto_detect: Whether to execute automated quality-based detection.
        nan_threshold_pct: Percentage of NaNs exceeding which a band is flagged.
        flag_infinities: Flag bands containing infinite values.
        flag_zero_variance: Flag dead detector channels with zero variance.
        flag_high_noise: Flag bands exhibiting extreme high-frequency noise spikes.
        noise_mad_multiplier: Threshold multiplier for noise spike detection.
        user_wavelength_exclusions: Optional list of (min_wl, max_wl) windows to exclude.

    Returns:
        Structured BadBandsResult detailing flagged bands, reasons, and retained bands.
    """
    if inspection is None:
        inspection = inspect_cube(cube)

    auto_flagged: List[int] = []
    user_excluded: List[int] = []
    reasons: Dict[int, List[str]] = {}

    def add_reason(idx: int, reason: str):
        if idx not in reasons:
            reasons[idx] = []
        if reason not in reasons[idx]:
            reasons[idx].append(reason)

    # -------------------------------------------------------------------------
    # 1. Automated Quality-Based Detection
    # -------------------------------------------------------------------------
    if auto_detect:
        noise_scores = [b.noise_score for b in inspection.bands]
        noise_threshold: Optional[float] = None
        if flag_high_noise and len(noise_scores) >= 5:
            n_arr = np.array(noise_scores)
            med = float(np.median(n_arr))
            mad = float(np.median(np.abs(n_arr - med)))
            noise_threshold = med + noise_mad_multiplier * max(mad, 1e-4)

        for b in inspection.bands:
            idx = b.band_index

            # Check all-NaN or excessive NaN
            if b.nan_percentage >= nan_threshold_pct:
                auto_flagged.append(idx)
                add_reason(idx, f"Excessive missing values ({b.nan_percentage:.1f}% NaN)")

            # Check infinite values
            if flag_infinities and b.inf_count > 0:
                if idx not in auto_flagged:
                    auto_flagged.append(idx)
                add_reason(idx, f"Contains {b.inf_count} infinite values")

            # Check zero / dead detector variance
            if flag_zero_variance and b.nan_percentage < 99.0:
                if b.std_val == 0.0 or (b.max_val - b.min_val) < 1e-7:
                    if idx not in auto_flagged:
                        auto_flagged.append(idx)
                    add_reason(idx, "Zero variance (dead detector channel)")

            # Check extreme noise
            if noise_threshold is not None and b.noise_score > noise_threshold:
                if idx not in auto_flagged:
                    auto_flagged.append(idx)
                add_reason(
                    idx,
                    f"Extreme spatial noise score ({b.noise_score:.3f} > threshold {noise_threshold:.3f})",
                )

    # -------------------------------------------------------------------------
    # 2. User-Configurable Wavelength Exclusion Windows
    # -------------------------------------------------------------------------
    if user_wavelength_exclusions and cube.wavelengths is not None:
        for min_wl, max_wl in user_wavelength_exclusions:
            for b in inspection.bands:
                if b.wavelength is not None:
                    if min_wl <= b.wavelength <= max_wl:
                        idx = b.band_index
                        if idx not in user_excluded:
                            user_excluded.append(idx)
                        add_reason(
                            idx,
                            f"User-specified wavelength exclusion window [{min_wl:.1f}–{max_wl:.1f} nm]",
                        )

    # Combine unique bad band indices in ascending order
    all_bad = sorted(list(set(auto_flagged + user_excluded)))
    retained = [i for i in range(cube.bands) if i not in all_bad]

    bad_wls = [
        float(cube.wavelengths[i])
        for i in all_bad
        if cube.wavelengths is not None
    ]

    return BadBandsResult(
        bad_band_indices=all_bad,
        bad_wavelengths=bad_wls,
        reasons=reasons,
        auto_flagged_indices=sorted(auto_flagged),
        user_excluded_indices=sorted(user_excluded),
        retained_indices=retained,
    )


def remove_bad_bands(
    cube: HyperspectralCube,
    bad_indices: Sequence[int],
) -> HyperspectralCube:
    """Produce a new HyperspectralCube excluding specified bad bands.

    Preserves the original cube intact.

    Args:
        cube: Original HyperspectralCube.
        bad_indices: 0-based indices of bands to remove.

    Returns:
        New HyperspectralCube containing retained bands.

    Raises:
        ValueError: If removing bad bands would leave 0 bands in the cube.
    """
    bad_set = set(bad_indices)
    retained = [i for i in range(cube.bands) if i not in bad_set]

    if not retained:
        raise ValueError(
            f"Cannot remove {len(bad_indices)} bands from a cube with {cube.bands} bands: "
            "at least one valid spectral band must remain."
        )

    if len(retained) == cube.bands:
        # No bands removed, return clean clone
        return cube.clone()

    new_cube = cube.slice_bands(retained)

    # Update metadata with provenance
    removed_wls = (
        [float(cube.wavelengths[i]) for i in sorted(list(bad_set))]
        if cube.wavelengths is not None
        else []
    )
    new_cube.metadata["bad_bands_removed_indices"] = sorted(list(bad_set))
    new_cube.metadata["bad_bands_removed_wavelengths"] = removed_wls

    return new_cube
