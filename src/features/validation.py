"""
Feature Matrix Quality Inspection and Correlation Analysis.

Detects and reports data-quality issues across engineered features without
silently deleting correlated or problematic columns:
    - NaN and infinite values
    - Constant and zero-variance features
    - Duplicate features
    - Highly correlated feature pairs
    - Missing or unavailable features
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from src.features.feature_matrix import FeatureMatrix
from src.features.spectral_features import FeatureMetadata


@dataclass
class CorrelatedFeaturePair:
    """Pair of features exceeding the configured absolute correlation threshold."""

    feature_a: str
    feature_b: str
    correlation: float
    abs_correlation: float


@dataclass
class DuplicateFeaturePair:
    """Pair of features with identical values across valid entries."""

    feature_a: str
    feature_b: str


@dataclass
class FeatureIssueSummary:
    """Per-feature quality diagnostics."""

    feature_name: str
    nan_count: int
    nan_pct: float
    inf_count: int
    inf_pct: float
    variance: float
    is_constant: bool


@dataclass
class FeatureQualityReport:
    """Comprehensive diagnostic report for an engineered FeatureMatrix."""

    n_samples: int
    n_features: int
    total_nan_count: int
    total_inf_count: int
    features_with_nan: List[str]
    features_with_inf: List[str]
    constant_features: List[str]
    duplicate_pairs: List[DuplicateFeaturePair]
    high_correlation_pairs: List[CorrelatedFeaturePair]
    correlation_matrix: pd.DataFrame
    unavailable_features: List[FeatureMetadata]
    per_feature_stats: List[FeatureIssueSummary]
    correlation_threshold: float = 0.95
    variance_threshold: float = 1e-12

    @property
    def has_invalid_values(self) -> bool:
        return self.total_nan_count > 0 or self.total_inf_count > 0

    def stats_dataframe(self) -> pd.DataFrame:
        if not self.per_feature_stats:
            return pd.DataFrame(
                columns=["Feature", "NaN Count", "NaN %", "Inf Count", "Inf %", "Variance", "Constant"]
            )
        return pd.DataFrame(
            [
                {
                    "Feature": s.feature_name,
                    "NaN Count": s.nan_count,
                    "NaN %": round(s.nan_pct, 2),
                    "Inf Count": s.inf_count,
                    "Inf %": round(s.inf_pct, 2),
                    "Variance": s.variance,
                    "Constant": s.is_constant,
                }
                for s in self.per_feature_stats
            ]
        )

    def correlation_pairs_dataframe(self) -> pd.DataFrame:
        if not self.high_correlation_pairs:
            return pd.DataFrame(columns=["Feature A", "Feature B", "Pearson r", "|r|"])
        return pd.DataFrame(
            [
                {
                    "Feature A": p.feature_a,
                    "Feature B": p.feature_b,
                    "Pearson r": round(p.correlation, 4),
                    "|r|": round(p.abs_correlation, 4),
                }
                for p in self.high_correlation_pairs
            ]
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "total_nan_count": self.total_nan_count,
            "total_inf_count": self.total_inf_count,
            "features_with_nan": list(self.features_with_nan),
            "features_with_inf": list(self.features_with_inf),
            "constant_features": list(self.constant_features),
            "duplicate_pair_count": len(self.duplicate_pairs),
            "high_correlation_pair_count": len(self.high_correlation_pairs),
            "unavailable_feature_count": len(self.unavailable_features),
        }


def _are_columns_duplicate(col_a: np.ndarray, col_b: np.ndarray) -> bool:
    """Check whether two 1D feature vectors match across NaNs, Infs, and finite values."""
    nan_a = np.isnan(col_a)
    nan_b = np.isnan(col_b)
    if not np.array_equal(nan_a, nan_b):
        return False

    inf_pos_a = np.isposinf(col_a)
    inf_pos_b = np.isposinf(col_b)
    inf_neg_a = np.isneginf(col_a)
    inf_neg_b = np.isneginf(col_b)
    if not (np.array_equal(inf_pos_a, inf_pos_b) and np.array_equal(inf_neg_a, inf_neg_b)):
        return False

    finite = np.isfinite(col_a) & np.isfinite(col_b)
    if not np.any(finite):
        return True
    return bool(np.allclose(col_a[finite], col_b[finite], rtol=1e-9, atol=1e-12))


def validate_feature_matrix(
    feature_matrix: FeatureMatrix,
    correlation_threshold: float = 0.95,
    variance_threshold: float = 1e-12,
) -> FeatureQualityReport:
    """Inspect a FeatureMatrix for NaNs, Infs, constants, duplicates, and correlations.

    Does NOT automatically remove any features.
    """
    X = feature_matrix.X
    names = feature_matrix.feature_names
    n_samples, n_features = X.shape

    per_feature_stats: List[FeatureIssueSummary] = []
    features_with_nan: List[str] = []
    features_with_inf: List[str] = []
    constant_features: List[str] = []
    total_nan = 0
    total_inf = 0

    for j, name in enumerate(names):
        col = X[:, j]
        nan_count = int(np.isnan(col).sum())
        inf_count = int(np.isinf(col).sum())
        total_nan += nan_count
        total_inf += inf_count

        nan_pct = (nan_count / n_samples * 100.0) if n_samples > 0 else 0.0
        inf_pct = (inf_count / n_samples * 100.0) if n_samples > 0 else 0.0

        if nan_count > 0:
            features_with_nan.append(name)
        if inf_count > 0:
            features_with_inf.append(name)

        finite_vals = col[np.isfinite(col)]
        if finite_vals.size == 0:
            var = 0.0
            is_const = True
        else:
            var = float(np.var(finite_vals))
            is_const = bool(var <= variance_threshold or np.ptp(finite_vals) <= variance_threshold)

        if is_const:
            constant_features.append(name)

        per_feature_stats.append(
            FeatureIssueSummary(
                feature_name=name,
                nan_count=nan_count,
                nan_pct=nan_pct,
                inf_count=inf_count,
                inf_pct=inf_pct,
                variance=var,
                is_constant=is_const,
            )
        )

    # Duplicate feature detection
    duplicate_pairs: List[DuplicateFeaturePair] = []
    if n_samples > 0 and n_features >= 2:
        for i in range(n_features):
            for j in range(i + 1, n_features):
                if _are_columns_duplicate(X[:, i], X[:, j]):
                    duplicate_pairs.append(DuplicateFeaturePair(feature_a=names[i], feature_b=names[j]))

    # Safe Pearson correlation matrix (ignoring non-finite entries, avoiding 0/0 on constant cols)
    if n_features == 0:
        corr_df = pd.DataFrame()
    elif n_samples < 2:
        corr_df = pd.DataFrame(np.nan, index=names, columns=names)
    else:
        clean_df = pd.DataFrame(np.where(np.isfinite(X), X, np.nan), columns=names)
        corr_df = clean_df.corr(method="pearson")

    high_corr_pairs: List[CorrelatedFeaturePair] = []
    if n_features >= 2 and not corr_df.empty:
        corr_vals = corr_df.to_numpy(dtype=np.float64)
        for i in range(n_features):
            for j in range(i + 1, n_features):
                r = corr_vals[i, j]
                if np.isfinite(r) and abs(r) >= correlation_threshold:
                    high_corr_pairs.append(
                        CorrelatedFeaturePair(
                            feature_a=names[i],
                            feature_b=names[j],
                            correlation=float(r),
                            abs_correlation=float(abs(r)),
                        )
                    )
        high_corr_pairs.sort(key=lambda p: p.abs_correlation, reverse=True)

    return FeatureQualityReport(
        n_samples=n_samples,
        n_features=n_features,
        total_nan_count=total_nan,
        total_inf_count=total_inf,
        features_with_nan=features_with_nan,
        features_with_inf=features_with_inf,
        constant_features=constant_features,
        duplicate_pairs=duplicate_pairs,
        high_correlation_pairs=high_corr_pairs,
        correlation_matrix=corr_df,
        unavailable_features=list(feature_matrix.unavailable_features),
        per_feature_stats=per_feature_stats,
        correlation_threshold=correlation_threshold,
        variance_threshold=variance_threshold,
    )
