"""
Preprocessing package for Hyperspectral Crop Health Assessment.

Modules:
    - inspection: Statistical, spatial, and per-band data inspection.
    - quality: Quality assessment, health checks, and anomaly reporting.
    - bad_bands: Automated and user-configurable bad-band detection and removal.
    - smoothing: Savitzky-Golay spectral filtering along the spectral axis.
    - normalization: Min-max, standardization, and vector normalization.
    - pipeline: Reproducible preprocessing pipeline orchestrator.
"""

from src.preprocessing.bad_bands import (
    BadBandsResult,
    detect_bad_bands,
    remove_bad_bands,
)
from src.preprocessing.inspection import (
    BandStatistics,
    CubeInspectionReport,
    inspect_cube,
)
from src.preprocessing.normalization import (
    NormalizationMethod,
    normalize_cube,
)
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    PreprocessingPipeline,
    PreprocessingResult,
    RadiometricStatus,
    handle_invalid_values,
)
from src.preprocessing.quality import (
    QualityIssue,
    QualityReport,
    QualitySeverity,
    assess_cube_quality,
)
from src.preprocessing.smoothing import (
    SpectralSmoothingConfig,
    apply_savitzky_golay_smoothing,
    validate_smoothing_parameters,
)

__all__ = [
    "BandStatistics",
    "CubeInspectionReport",
    "inspect_cube",
    "QualitySeverity",
    "QualityIssue",
    "QualityReport",
    "assess_cube_quality",
    "BadBandsResult",
    "detect_bad_bands",
    "remove_bad_bands",
    "SpectralSmoothingConfig",
    "validate_smoothing_parameters",
    "apply_savitzky_golay_smoothing",
    "NormalizationMethod",
    "normalize_cube",
    "RadiometricStatus",
    "PreprocessingConfig",
    "PreprocessingResult",
    "PreprocessingPipeline",
    "handle_invalid_values",
]
