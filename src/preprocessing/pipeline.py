"""
Configurable and Reproducible Preprocessing Pipeline for Hyperspectral Cubes.

Sequence:
    Original Cube
         ↓
    Quality Inspection (Baseline)
         ↓
    Invalid-Value Handling (NaN / Infinite strategies)
         ↓
    Bad-Band Detection & Exclusion (Automated + Configurable Wavelength Windows)
         ↓
    Optional Spectral Smoothing (Savitzky-Golay along spectral axis only)
         ↓
    Optional Normalization (Min-Max, Standardization, L2-Vector)
         ↓
    Final Quality Inspection
         ↓
    Analysis-Ready Processed Cube

CRITICAL SCIENTIFIC INVARIANTS:
    1. The original cube is strictly preserved and never mutated.
    2. Operations and parameters are recorded for scientific provenance.
    3. Normalization does NOT pretend to be radiometric reflectance calibration.
    4. Calibration status is tracked explicitly (Unknown, Raw DN, Radiance, Reflectance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.data.cube import HyperspectralCube
from src.preprocessing.bad_bands import (
    BadBandsResult,
    detect_bad_bands,
    remove_bad_bands,
)
from src.preprocessing.inspection import CubeInspectionReport, inspect_cube
from src.preprocessing.normalization import NormalizationMethod, normalize_cube
from src.preprocessing.quality import QualityReport, assess_cube_quality
from src.preprocessing.smoothing import apply_savitzky_golay_smoothing


class RadiometricStatus(str, Enum):
    UNKNOWN = "Unknown"
    RAW_DN = "Raw/Digital Number"
    RADIANCE = "Radiance"
    REFLECTANCE = "Reflectance"


@dataclass
class PreprocessingConfig:
    """Configuration options for the preprocessing pipeline."""

    # Invalid value handling
    handle_invalid: bool = True
    invalid_strategy: str = "spectral_interpolate"  # 'spectral_interpolate', 'spatial_median', 'raise', 'keep'

    # Bad-band removal
    remove_bad_bands: bool = True
    detect_bad_bands_auto: bool = True
    nan_threshold_pct: float = 20.0
    user_wavelength_exclusions: List[Tuple[float, float]] = field(default_factory=list)

    # Spectral smoothing (Savitzky-Golay)
    apply_smoothing: bool = False
    smoothing_window: int = 5
    smoothing_polyorder: int = 2

    # Normalization
    normalization_method: NormalizationMethod = NormalizationMethod.NONE

    # Radiometric / Reflectance status declaration
    radiometric_status: RadiometricStatus = RadiometricStatus.UNKNOWN


@dataclass
class PreprocessingResult:
    """Outcome of running the preprocessing pipeline."""

    original_cube: HyperspectralCube
    processed_cube: HyperspectralCube
    inspection_before: CubeInspectionReport
    inspection_after: CubeInspectionReport
    quality_report: QualityReport
    bad_bands_result: Optional[BadBandsResult]
    operations_applied: Dict[str, Any]
    bad_bands_removed: List[int]
    wavelengths_removed: List[float]
    radiometric_status: str
    execution_timestamp: str
    is_success: bool = True
    messages: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "is_success": self.is_success,
            "original_shape": self.original_cube.shape,
            "processed_shape": self.processed_cube.shape,
            "original_bands": self.original_cube.bands,
            "retained_bands": self.processed_cube.bands,
            "bad_bands_removed_count": len(self.bad_bands_removed),
            "bad_bands_removed": self.bad_bands_removed,
            "wavelengths_removed": [round(w, 2) for w in self.wavelengths_removed],
            "radiometric_status": self.radiometric_status,
            "operations": self.operations_applied,
            "execution_timestamp": self.execution_timestamp,
        }


def handle_invalid_values(
    cube: HyperspectralCube,
    strategy: str = "spectral_interpolate",
) -> HyperspectralCube:
    """Handle isolated NaN and infinite values according to a documented strategy.

    Args:
        cube: Input HyperspectralCube.
        strategy: 'spectral_interpolate', 'spatial_median', 'raise', or 'keep'.

    Returns:
        New HyperspectralCube with resolved invalid values.
    """
    if strategy == "keep":
        return cube.clone()

    data = np.copy(cube.cube)

    # Convert inf to nan first
    inf_mask = np.isinf(data)
    if inf_mask.any():
        data[inf_mask] = np.nan

    nan_mask = np.isnan(data)
    if not nan_mask.any():
        return cube.clone()

    if strategy == "raise":
        raise ValueError(
            f"Cube contains {int(nan_mask.sum())} invalid (NaN/Inf) values and strategy is 'raise'."
        )

    h, w, b = data.shape

    # Strategy 1: Linear interpolation along the spectral dimension for isolated invalid pixels
    if strategy == "spectral_interpolate":
        x_indices = np.arange(b)
        for i in range(h):
            for j in range(w):
                spec = data[i, j, :]
                n_spec = np.isnan(spec)
                if n_spec.any() and not n_spec.all():
                    valid_idx = x_indices[~n_spec]
                    valid_vals = spec[~n_spec]
                    data[i, j, n_spec] = np.interp(x_indices[n_spec], valid_idx, valid_vals)

    # Strategy 2: Replace isolated NaNs using spatial band median
    elif strategy == "spatial_median":
        for k in range(b):
            band = data[:, :, k]
            b_nans = np.isnan(band)
            if b_nans.any() and not b_nans.all():
                median_val = float(np.nanmedian(band))
                data[b_nans, k] = median_val

    else:
        raise ValueError(f"Unknown invalid-value handling strategy: '{strategy}'")

    return HyperspectralCube(
        cube=data,
        wavelengths=np.copy(cube.wavelengths) if cube.wavelengths is not None else None,
        wavelength_unit=cube.wavelength_unit,
        metadata=dict(cube.metadata),
        source=cube.source,
        radiometric_status=cube.radiometric_status,
    )


class PreprocessingPipeline:
    """Orchestrator for hyperspectral data quality inspection and preprocessing."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()

    def run(
        self,
        cube: HyperspectralCube,
        config: Optional[PreprocessingConfig] = None,
    ) -> PreprocessingResult:
        """Execute the end-to-end preprocessing workflow on a hyperspectral cube.

        Args:
            cube: Original HyperspectralCube.
            config: Optional override configuration.

        Returns:
            PreprocessingResult containing original cube, processed cube, reports, and logs.
        """
        cfg = config or self.config
        timestamp = datetime.now().isoformat()
        messages: List[str] = []
        ops_applied: Dict[str, Any] = {}

        # ---------------------------------------------------------------------
        # Step 1: Initial Data Quality Inspection (Baseline)
        # ---------------------------------------------------------------------
        inspection_before = inspect_cube(cube)
        quality_report = assess_cube_quality(
            cube,
            inspection=inspection_before,
            nan_warning_threshold_pct=5.0,
            nan_error_threshold_pct=cfg.nan_threshold_pct,
        )

        current_cube = cube.clone()
        # Set radiometric status
        current_cube.radiometric_status = (
            cfg.radiometric_status.value
            if isinstance(cfg.radiometric_status, RadiometricStatus)
            else str(cfg.radiometric_status)
        )

        # ---------------------------------------------------------------------
        # Step 2: Bad-Band Detection and Removal
        # ---------------------------------------------------------------------
        bad_bands_res: Optional[BadBandsResult] = None
        removed_indices: List[int] = []
        removed_wls: List[float] = []

        if cfg.remove_bad_bands:
            bad_bands_res = detect_bad_bands(
                current_cube,
                inspection=inspection_before,
                auto_detect=cfg.detect_bad_bands_auto,
                nan_threshold_pct=cfg.nan_threshold_pct,
                user_wavelength_exclusions=cfg.user_wavelength_exclusions,
            )

            if bad_bands_res.bad_band_indices:
                if len(bad_bands_res.retained_indices) == 0:
                    messages.append(
                        "Cannot remove all bands: bad-band detection flagged 100% of bands. "
                        "Skipping band removal to preserve cube."
                    )
                else:
                    removed_indices = bad_bands_res.bad_band_indices
                    removed_wls = bad_bands_res.bad_wavelengths
                    current_cube = remove_bad_bands(current_cube, removed_indices)
                    ops_applied["bad_bands_removal"] = {
                        "count_removed": len(removed_indices),
                        "indices": removed_indices,
                        "wavelengths": [round(w, 2) for w in removed_wls],
                        "reasons": bad_bands_res.reasons,
                    }
                    messages.append(f"Removed {len(removed_indices)} bad spectral bands.")
            else:
                ops_applied["bad_bands_removal"] = {"count_removed": 0}
        else:
            ops_applied["bad_bands_removal"] = {"enabled": False}

        # ---------------------------------------------------------------------
        # Step 3: Invalid Value Handling (Isolated NaNs / Infs)
        # ---------------------------------------------------------------------
        if cfg.handle_invalid:
            nan_remaining = current_cube.nan_count + current_cube.inf_count
            if nan_remaining > 0:
                current_cube = handle_invalid_values(current_cube, strategy=cfg.invalid_strategy)
                ops_applied["invalid_value_handling"] = {
                    "strategy": cfg.invalid_strategy,
                    "initial_anomalies": nan_remaining,
                    "final_nan_count": current_cube.nan_count,
                }
                messages.append(
                    f"Processed {nan_remaining} invalid values using '{cfg.invalid_strategy}' strategy."
                )
            else:
                ops_applied["invalid_value_handling"] = {"status": "no_invalid_values"}
        else:
            ops_applied["invalid_value_handling"] = {"enabled": False}

        # ---------------------------------------------------------------------
        # Step 4: Optional Spectral Smoothing (Savitzky-Golay)
        # ---------------------------------------------------------------------
        if cfg.apply_smoothing:
            if current_cube.bands < cfg.smoothing_window:
                messages.append(
                    f"Spectral smoothing skipped: cube has {current_cube.bands} bands, "
                    f"which is fewer than window length {cfg.smoothing_window}."
                )
                ops_applied["smoothing"] = {"skipped": "insufficient_bands"}
            else:
                current_cube = apply_savitzky_golay_smoothing(
                    current_cube,
                    window_length=cfg.smoothing_window,
                    polyorder=cfg.smoothing_polyorder,
                )
                ops_applied["smoothing"] = {
                    "method": "savitzky_golay",
                    "window_length": cfg.smoothing_window,
                    "polyorder": cfg.smoothing_polyorder,
                    "axis": 2,
                }
                messages.append(
                    f"Applied Savitzky-Golay smoothing (window={cfg.smoothing_window}, poly={cfg.smoothing_polyorder}) along spectral axis."
                )
        else:
            ops_applied["smoothing"] = {"enabled": False}

        # ---------------------------------------------------------------------
        # Step 5: Optional Normalization
        # ---------------------------------------------------------------------
        norm_method = (
            cfg.normalization_method
            if isinstance(cfg.normalization_method, NormalizationMethod)
            else NormalizationMethod(str(cfg.normalization_method).lower())
        )
        if norm_method != NormalizationMethod.NONE:
            current_cube = normalize_cube(current_cube, method=norm_method)
            ops_applied["normalization"] = {
                "method": norm_method.value,
                "is_radiometric_reflectance": False,
                "note": "Mathematical scaling only; not calibrated physical reflectance.",
            }
            messages.append(f"Applied '{norm_method.value}' normalization.")
        else:
            ops_applied["normalization"] = {"method": "none"}

        # ---------------------------------------------------------------------
        # Step 6: Post-Processing Inspection
        # ---------------------------------------------------------------------
        inspection_after = inspect_cube(current_cube)

        # Record provenance in processed cube metadata
        current_cube.metadata["preprocessing_pipeline"] = {
            "timestamp": timestamp,
            "operations": ops_applied,
            "original_shape": cube.shape,
            "final_shape": current_cube.shape,
        }

        return PreprocessingResult(
            original_cube=cube,
            processed_cube=current_cube,
            inspection_before=inspection_before,
            inspection_after=inspection_after,
            quality_report=quality_report,
            bad_bands_result=bad_bands_res,
            operations_applied=ops_applied,
            bad_bands_removed=removed_indices,
            wavelengths_removed=removed_wls,
            radiometric_status=current_cube.radiometric_status,
            execution_timestamp=timestamp,
            is_success=True,
            messages=messages,
        )
