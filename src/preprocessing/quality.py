"""
Data Quality Analysis for Hyperspectral Data Cubes.

Performs automated spectral and radiometric health checks, categorizing findings into:
- ERROR: Critical defects preventing reliable analysis (e.g., all-NaN bands).
- WARNING: Anomalies that may degrade vegetation index precision (e.g., high noise).
- VALID: Passes quality thresholds.

Does NOT delete or modify data; provides transparent diagnostic reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import numpy as np

from src.data.cube import HyperspectralCube
from src.preprocessing.inspection import CubeInspectionReport, inspect_cube


class QualitySeverity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    VALID = "VALID"


@dataclass
class QualityIssue:
    """Individual quality finding for a cube or specific spectral band."""

    severity: QualitySeverity
    code: str
    message: str
    band_indices: List[int] = field(default_factory=list)
    wavelengths: List[float] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity.value,
            "code": self.code,
            "message": self.message,
            "band_indices": self.band_indices,
            "wavelengths": [round(w, 2) for w in self.wavelengths],
            "details": self.details,
        }


@dataclass
class QualityReport:
    """Consolidated data quality assessment."""

    is_analysis_ready: bool
    issues: List[QualityIssue] = field(default_factory=list)
    inspection: Optional[CubeInspectionReport] = None

    @property
    def errors(self) -> List[QualityIssue]:
        return [i for i in self.issues if i.severity == QualitySeverity.ERROR]

    @property
    def warnings(self) -> List[QualityIssue]:
        return [i for i in self.issues if i.severity == QualitySeverity.WARNING]

    @property
    def has_critical_errors(self) -> bool:
        return len(self.errors) > 0

    def summary(self) -> Dict[str, Any]:
        return {
            "is_analysis_ready": self.is_analysis_ready,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
        }


def assess_cube_quality(
    cube: HyperspectralCube,
    inspection: Optional[CubeInspectionReport] = None,
    nan_warning_threshold_pct: float = 5.0,
    nan_error_threshold_pct: float = 25.0,
    noise_mad_multiplier: float = 3.0,
) -> QualityReport:
    """Evaluate quality of a hyperspectral cube without modifying data.

    Args:
        cube: HyperspectralCube to analyze.
        inspection: Optional pre-computed CubeInspectionReport.
        nan_warning_threshold_pct: NaN percentage to trigger a warning.
        nan_error_threshold_pct: NaN percentage to trigger an error.
        noise_mad_multiplier: Threshold multiplier above median noise to flag noisy bands.

    Returns:
        Structured QualityReport with detailed explanations for each flagged issue.
    """
    if inspection is None:
        inspection = inspect_cube(cube)

    issues: List[QualityIssue] = []

    # 1. Check for entire cube all-NaN
    if inspection.nan_percentage >= 100.0:
        issues.append(
            QualityIssue(
                severity=QualitySeverity.ERROR,
                code="ALL_NAN_CUBE",
                message="Hyperspectral cube contains exclusively NaN values across all bands.",
                details={"nan_percentage": 100.0},
            )
        )
        return QualityReport(is_analysis_ready=False, issues=issues, inspection=inspection)

    # 2. Check for entire bands that are 100% NaN
    all_nan_bands: List[int] = []
    all_nan_wls: List[float] = []
    excessive_nan_bands: List[int] = []
    excessive_nan_wls: List[float] = []
    inf_bands: List[int] = []
    inf_wls: List[float] = []
    constant_bands: List[int] = []
    constant_wls: List[float] = []
    low_variance_bands: List[int] = []
    low_variance_wls: List[float] = []

    noise_scores: List[float] = []

    for b in inspection.bands:
        wl = b.wavelength if b.wavelength is not None else 0.0

        # Entirely NaN band
        if b.nan_percentage >= 99.99:
            all_nan_bands.append(b.band_index)
            if b.wavelength is not None:
                all_nan_wls.append(b.wavelength)
        # Excessive NaN band
        elif b.nan_percentage >= nan_error_threshold_pct:
            excessive_nan_bands.append(b.band_index)
            if b.wavelength is not None:
                excessive_nan_wls.append(b.wavelength)
        elif b.nan_percentage >= nan_warning_threshold_pct:
            issues.append(
                QualityIssue(
                    severity=QualitySeverity.WARNING,
                    code="PARTIAL_NAN_BAND",
                    message=f"Band {b.band_number} ({wl:.1f} nm) contains {b.nan_percentage:.1f}% missing (NaN) pixels.",
                    band_indices=[b.band_index],
                    wavelengths=[wl] if b.wavelength is not None else [],
                    details={"nan_percentage": b.nan_percentage},
                )
            )

        # Infinite values
        if b.inf_count > 0:
            inf_bands.append(b.band_index)
            if b.wavelength is not None:
                inf_wls.append(b.wavelength)

        # Constant or dead band (max == min or std == 0)
        if b.nan_percentage < 99.0:
            if b.std_val == 0.0 or (b.max_val - b.min_val) < 1e-7:
                constant_bands.append(b.band_index)
                if b.wavelength is not None:
                    constant_wls.append(b.wavelength)
            elif (b.std_val ** 2) < 1e-6:
                low_variance_bands.append(b.band_index)
                if b.wavelength is not None:
                    low_variance_wls.append(b.wavelength)

        noise_scores.append(b.noise_score)

    if all_nan_bands:
        issues.append(
            QualityIssue(
                severity=QualitySeverity.ERROR,
                code="ALL_NAN_BANDS",
                message=(
                    f"{len(all_nan_bands)} band(s) are entirely composed of NaN values. "
                    "These bands represent missing sensor channels or uncalibrated wavelength dropouts."
                ),
                band_indices=all_nan_bands,
                wavelengths=all_nan_wls,
                details={"band_indices": all_nan_bands},
            )
        )

    if excessive_nan_bands:
        issues.append(
            QualityIssue(
                severity=QualitySeverity.WARNING,
                code="EXCESSIVE_NAN_BANDS",
                message=(
                    f"{len(excessive_nan_bands)} band(s) contain excessive NaN values (>{nan_error_threshold_pct}%). "
                    "These bands may destabilize vegetation index calculation."
                ),
                band_indices=excessive_nan_bands,
                wavelengths=excessive_nan_wls,
                details={"band_indices": excessive_nan_bands},
            )
        )

    if inf_bands:
        issues.append(
            QualityIssue(
                severity=QualitySeverity.WARNING,
                code="INF_VALUES_DETECTED",
                message=(
                    f"{len(inf_bands)} band(s) contain infinite (+/- inf) values. "
                    "Requires invalid-value handling or bad-band removal."
                ),
                band_indices=inf_bands,
                wavelengths=inf_wls,
                details={"band_indices": inf_bands},
            )
        )

    if constant_bands:
        issues.append(
            QualityIssue(
                severity=QualitySeverity.WARNING,
                code="CONSTANT_BANDS",
                message=(
                    f"{len(constant_bands)} band(s) exhibit zero variance across all pixels (dead detector channel)."
                ),
                band_indices=constant_bands,
                wavelengths=constant_wls,
                details={"band_indices": constant_bands},
            )
        )

    if low_variance_bands:
        issues.append(
            QualityIssue(
                severity=QualitySeverity.WARNING,
                code="LOW_VARIANCE_BANDS",
                message=(
                    f"{len(low_variance_bands)} band(s) have extremely low variance (< 1e-6), "
                    "suggesting uncalibrated sensor channels or saturation."
                ),
                band_indices=low_variance_bands,
                wavelengths=low_variance_wls,
                details={"band_indices": low_variance_bands},
            )
        )

    # 3. Suspiciously noisy bands (spikes in noise relative to neighbor bands)
    if len(noise_scores) >= 5:
        noise_arr = np.array(noise_scores)
        med_noise = float(np.median(noise_arr))
        mad_noise = float(np.median(np.abs(noise_arr - med_noise)))
        noise_threshold = med_noise + noise_mad_multiplier * max(mad_noise, 1e-4)

        noisy_indices = [
            i for i, score in enumerate(noise_scores)
            if score > noise_threshold and i not in all_nan_bands
        ]
        if noisy_indices:
            noisy_wls = [
                inspection.bands[i].wavelength
                for i in noisy_indices
                if inspection.bands[i].wavelength is not None
            ]
            issues.append(
                QualityIssue(
                    severity=QualitySeverity.WARNING,
                    code="SUSPICIOUSLY_NOISY_BANDS",
                    message=(
                        f"{len(noisy_indices)} band(s) show elevated spatial noise scores exceeding "
                        f"{noise_mad_multiplier}× MAD threshold ({noise_threshold:.4f}). "
                        "May be associated with atmospheric absorption or sensor noise."
                    ),
                    band_indices=noisy_indices,
                    wavelengths=[w for w in noisy_wls if w is not None],
                    details={"noisy_indices": noisy_indices, "threshold": noise_threshold},
                )
            )

    # 4. Wavelength ordering & duplicate checks
    if cube.wavelengths is not None:
        if not np.all(np.diff(cube.wavelengths) >= 0):
            issues.append(
                QualityIssue(
                    severity=QualitySeverity.WARNING,
                    code="UNSORTED_WAVELENGTHS",
                    message="Spectral band wavelengths are not in monotonically increasing order.",
                )
            )
        if inspection.duplicate_wavelengths:
            issues.append(
                QualityIssue(
                    severity=QualitySeverity.ERROR,
                    code="DUPLICATE_WAVELENGTHS",
                    message=f"Duplicate wavelengths detected: {inspection.duplicate_wavelengths}.",
                    wavelengths=inspection.duplicate_wavelengths,
                )
            )

    is_ready = not any(i.severity == QualitySeverity.ERROR for i in issues)

    return QualityReport(
        is_analysis_ready=is_ready,
        issues=issues,
        inspection=inspection,
    )
