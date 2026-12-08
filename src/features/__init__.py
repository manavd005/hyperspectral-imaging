"""
Feature Engineering Package for HyperCrop Health Intelligence (TASK 5).

Modules:
    - spectral_features: Summary statistics and non-uniform wavelength derivatives.
    - red_edge: Red-edge slope and coverage-gated REIP calculation.
    - index_features: Reuse of Task 4 vegetation indices aligned to pixel coordinates.
    - feature_matrix: Structured matrix builder preserving cube & coordinate provenance.
    - validation: NaN/Inf, constant, duplicate, and correlation diagnostics.
    - dimensionality: Leakage-free fit/transform PCA pipeline.
"""

from src.features.dimensionality import (
    LeakageFreePCATransformer,
    PCAMode,
    PCAResult,
)
from src.features.feature_matrix import (
    FeatureEngineeringConfig,
    FeatureMatrix,
    build_feature_matrix,
)
from src.features.index_features import extract_index_features
from src.features.red_edge import (
    compute_red_edge_slope,
    compute_reip,
    extract_red_edge_features,
)
from src.features.spectral_features import (
    FeatureBlockResult,
    FeatureMetadata,
    compute_first_derivative_features,
    compute_second_derivative_features,
    compute_spectral_summary_features,
    extract_spectral_features,
    resolve_radiometric_units,
)
from src.features.validation import (
    CorrelatedFeaturePair,
    DuplicateFeaturePair,
    FeatureIssueSummary,
    FeatureQualityReport,
    validate_feature_matrix,
)

__all__ = [
    "FeatureMetadata",
    "FeatureBlockResult",
    "resolve_radiometric_units",
    "compute_spectral_summary_features",
    "compute_first_derivative_features",
    "compute_second_derivative_features",
    "extract_spectral_features",
    "compute_red_edge_slope",
    "compute_reip",
    "extract_red_edge_features",
    "extract_index_features",
    "FeatureEngineeringConfig",
    "FeatureMatrix",
    "build_feature_matrix",
    "CorrelatedFeaturePair",
    "DuplicateFeaturePair",
    "FeatureIssueSummary",
    "FeatureQualityReport",
    "validate_feature_matrix",
    "PCAMode",
    "PCAResult",
    "LeakageFreePCATransformer",
]
