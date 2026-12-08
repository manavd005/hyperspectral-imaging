"""
PCA and Leakage-Free Dimensionality Reduction.

Provides scikit-learn PCA with strict separation between `fit(training_data)`
and `transform(data)` so that imputation, standardization, and PCA projection
parameters are learned ONLY on training samples and applied unchanged to
validation or test samples.

SCIENTIFIC & DATA-LEAKAGE INVARIANTS:
    - Raw engineered features and PCA-transformed features are kept separate.
    - Imputer, StandardScaler, and PCA are fitted strictly inside `fit(X_train)`.
    - Calling `transform(X_test)` never refits or updates any statistics.
    - In unsupervised exploratory previews (before train/test splitting in Task 6),
      any PCA projection must be explicitly labeled exploratory and never reused
      as a pre-fitted transformer across held-out evaluation splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.features.feature_matrix import FeatureMatrix


class PCAMode(str, Enum):
    NONE = "none"
    N_COMPONENTS = "n_components"
    VARIANCE_TARGET = "variance_target"


@dataclass
class PCAResult:
    """Outcome of applying LeakageFreePCATransformer to a feature matrix."""

    mode: PCAMode
    is_applied: bool
    transformed_data: Optional[np.ndarray]  # Shape (N, k) if applied, else None
    component_names: List[str]
    n_components_selected: int
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_explained_variance: np.ndarray
    full_explained_variance_ratio: np.ndarray
    full_cumulative_explained_variance: np.ndarray
    components_loadings: Optional[np.ndarray]
    feature_names: List[str]
    fitted_on_n_samples: int
    excluded_all_missing_features: List[str] = field(default_factory=list)
    excluded_all_missing_reasons: Dict[str, str] = field(default_factory=dict)
    leakage_notice: str = (
        "PCA parameters (imputation, scaling, eigenvectors) must be fitted strictly on "
        "training data and reused unchanged on validation/test splits. Task 6 must establish "
        "group-aware and spatially separated partitions before genuine model evaluation."
    )

    def variance_dataframe(self) -> pd.DataFrame:
        """Return tabular explained-variance breakdown for all fitted components."""
        if not self.is_applied or len(self.full_explained_variance_ratio) == 0:
            return pd.DataFrame(
                columns=["Component", "Explained Variance Ratio", "Cumulative Variance", "Selected"]
            )
        n_full = len(self.full_explained_variance_ratio)
        return pd.DataFrame(
            {
                "Component": [f"PC{i + 1}" for i in range(n_full)],
                "Explained Variance Ratio": np.round(self.full_explained_variance_ratio, 6),
                "Explained Variance (%)": np.round(self.full_explained_variance_ratio * 100.0, 2),
                "Cumulative Variance (%)": np.round(self.full_cumulative_explained_variance * 100.0, 2),
                "Selected": [i < self.n_components_selected for i in range(n_full)],
            }
        )

    def to_dataframe(self, coordinates: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Return PCA-transformed features as a DataFrame (optionally with coordinates)."""
        if not self.is_applied or self.transformed_data is None:
            return pd.DataFrame()
        df = pd.DataFrame(self.transformed_data, columns=self.component_names)
        if coordinates is not None:
            coord_df = pd.DataFrame(
                {
                    "row": coordinates[:, 0].astype(int),
                    "col": coordinates[:, 1].astype(int),
                }
            )
            return pd.concat([coord_df, df], axis=1)
        return df


class LeakageFreePCATransformer:
    """Reusable scikit-learn PCA transformer with strict fit/transform isolation."""

    def __init__(
        self,
        mode: PCAMode = PCAMode.VARIANCE_TARGET,
        n_components: Optional[int] = None,
        variance_target: float = 0.95,
        standardize: bool = True,
        impute_strategy: str = "median",
        random_state: Optional[int] = 42,
    ) -> None:
        if mode == PCAMode.N_COMPONENTS and (n_components is None or n_components < 1):
            raise ValueError("`n_components` must be a positive integer when mode is N_COMPONENTS.")
        if mode == PCAMode.VARIANCE_TARGET and not (0.0 < variance_target <= 1.0):
            raise ValueError("`variance_target` must be in (0.0, 1.0].")
        if impute_strategy not in ("median", "mean"):
            raise ValueError(f"Unsupported impute_strategy '{impute_strategy}'. Use 'median' or 'mean'.")

        self.mode = mode
        self.n_components = n_components
        self.variance_target = float(variance_target)
        self.standardize = bool(standardize)
        self.impute_strategy = impute_strategy
        self.random_state = random_state

        self._is_fitted: bool = False
        self._n_features_in: int = 0
        self._fitted_n_samples: int = 0
        self._imputer: Optional[SimpleImputer] = None
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._full_explained_variance_ratio: np.ndarray = np.empty(0, dtype=np.float64)
        self._full_cumulative_variance: np.ndarray = np.empty(0, dtype=np.float64)
        self._feature_names: List[str] = []
        self._valid_col_indices: List[int] = []
        self._all_missing_indices: List[int] = []
        self._all_missing_features: List[str] = []
        self._all_missing_reasons: Dict[str, str] = {}

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def n_features_in_(self) -> int:
        self._check_is_fitted()
        return self._n_features_in

    @property
    def n_components_(self) -> int:
        self._check_is_fitted()
        if self.mode == PCAMode.NONE or self._pca is None:
            return 0
        return int(self._pca.n_components_)

    @property
    def imputer_statistics_(self) -> Optional[np.ndarray]:
        self._check_is_fitted()
        if self._imputer is None:
            return None
        full = np.full(self._n_features_in, np.nan, dtype=np.float64)
        full[self._valid_col_indices] = self._imputer.statistics_
        return full

    @property
    def scaler_mean_(self) -> Optional[np.ndarray]:
        self._check_is_fitted()
        if self._scaler is None:
            return None
        full = np.full(self._n_features_in, np.nan, dtype=np.float64)
        full[self._valid_col_indices] = self._scaler.mean_
        return full

    @property
    def scaler_scale_(self) -> Optional[np.ndarray]:
        self._check_is_fitted()
        if self._scaler is None:
            return None
        full = np.full(self._n_features_in, np.nan, dtype=np.float64)
        full[self._valid_col_indices] = self._scaler.scale_
        return full

    @property
    def pca_mean_(self) -> Optional[np.ndarray]:
        self._check_is_fitted()
        if self._pca is None:
            return None
        full = np.zeros(self._n_features_in, dtype=np.float64)
        full[self._valid_col_indices] = self._pca.mean_
        return full

    @property
    def pca_components_(self) -> Optional[np.ndarray]:
        self._check_is_fitted()
        if self._pca is None:
            return None
        full = np.zeros((int(self._pca.n_components_), self._n_features_in), dtype=np.float64)
        full[:, self._valid_col_indices] = self._pca.components_
        return full

    @property
    def excluded_all_missing_features_(self) -> List[str]:
        self._check_is_fitted()
        return list(self._all_missing_features)

    @property
    def excluded_all_missing_reasons_(self) -> Dict[str, str]:
        self._check_is_fitted()
        return dict(self._all_missing_reasons)

    @property
    def feature_names_in_(self) -> List[str]:
        self._check_is_fitted()
        return list(self._feature_names)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("LeakageFreePCATransformer is not fitted yet. Call `fit(X_train)` first.")

    @staticmethod
    def _sanitize_array(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_features), got shape {arr.shape}.")
        return np.where(np.isfinite(arr), arr, np.nan)

    def fit(
        self,
        X_train: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> LeakageFreePCATransformer:
        """Fit imputer, optional scaler, and PCA strictly on training data."""
        X_clean = self._sanitize_array(X_train)
        n_samples, n_features = X_clean.shape

        if n_features < 1:
            raise ValueError("Cannot fit PCA on 0 features.")
        if n_samples < 2 and self.mode != PCAMode.NONE:
            raise ValueError("At least 2 training samples are required to fit PCA.")

        self._n_features_in = n_features
        self._fitted_n_samples = n_samples
        self._feature_names = list(feature_names) if feature_names is not None else [
            f"f_{i}" for i in range(n_features)
        ]

        if self.mode == PCAMode.NONE:
            self._imputer = None
            self._scaler = None
            self._pca = None
            self._full_explained_variance_ratio = np.empty(0, dtype=np.float64)
            self._full_cumulative_variance = np.empty(0, dtype=np.float64)
            self._valid_col_indices = list(range(n_features))
            self._all_missing_indices = []
            self._all_missing_features = []
            self._all_missing_reasons = {}
            self._is_fitted = True
            return self

        # Explicitly detect entirely missing columns in training split without dropping dimensions
        valid_col_indices = [
            j for j in range(n_features) if np.any(np.isfinite(X_clean[:, j]))
        ]
        all_missing_indices = [j for j in range(n_features) if j not in valid_col_indices]
        all_missing_features = [self._feature_names[j] for j in all_missing_indices]
        all_missing_reasons = {
            name: (
                f"Feature '{name}' contains only NaN/Inf values in training data; "
                "excluded from PCA subspace fitting (zero-weighted) while preserving "
                "input feature count and metadata."
            )
            for name in all_missing_features
        }

        if not valid_col_indices:
            raise ValueError(
                "Cannot fit imputer/PCA: all feature columns contain only NaN/Inf values in training data."
            )

        X_valid = X_clean[:, valid_col_indices]
        imputer = SimpleImputer(strategy=self.impute_strategy)
        X_imp = imputer.fit_transform(X_valid)

        scaler: Optional[StandardScaler] = None
        if self.standardize:
            scaler = StandardScaler()
            X_proc = scaler.fit_transform(X_imp)
        else:
            X_proc = X_imp

        max_possible = min(n_samples, len(valid_col_indices))
        full_pca = PCA(n_components=max_possible, random_state=self.random_state)
        full_pca.fit(X_proc)

        full_ratios = full_pca.explained_variance_ratio_.astype(np.float64)
        full_cumvar = np.cumsum(full_ratios)

        if self.mode == PCAMode.N_COMPONENTS:
            assert self.n_components is not None
            if self.n_components > max_possible:
                raise ValueError(
                    f"Requested n_components={self.n_components} exceeds maximum possible "
                    f"min(n_samples={n_samples}, valid_features={len(valid_col_indices)})={max_possible}."
                )
            k = int(self.n_components)
        else:  # VARIANCE_TARGET
            k = int(np.searchsorted(full_cumvar, self.variance_target, side="left") + 1)
            k = max(1, min(k, max_possible))

        pca = PCA(n_components=k, random_state=self.random_state)
        pca.fit(X_proc)

        self._imputer = imputer
        self._scaler = scaler
        self._pca = pca
        self._full_explained_variance_ratio = full_ratios
        self._full_cumulative_variance = full_cumvar
        self._valid_col_indices = valid_col_indices
        self._all_missing_indices = all_missing_indices
        self._all_missing_features = all_missing_features
        self._all_missing_reasons = all_missing_reasons
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Transform data using ONLY parameters learned during `fit`."""
        self._check_is_fitted()
        X_clean = self._sanitize_array(X)
        if X_clean.shape[1] != self._n_features_in:
            raise ValueError(
                f"Feature count mismatch: expected {self._n_features_in}, got {X_clean.shape[1]}."
            )

        if self.mode == PCAMode.NONE:
            return None

        assert self._imputer is not None and self._pca is not None
        if X_clean.shape[0] == 0:
            return np.empty((0, int(self._pca.n_components_)), dtype=np.float64)

        X_valid = X_clean[:, self._valid_col_indices]
        X_imp = self._imputer.transform(X_valid)
        X_proc = self._scaler.transform(X_imp) if self._scaler is not None else X_imp
        return self._pca.transform(X_proc)

    def fit_transform(
        self,
        X_train: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Optional[np.ndarray]:
        """Fit on training data and transform the same training data."""
        self.fit(X_train, feature_names=feature_names)
        return self.transform(X_train)

    def fit_feature_matrix(self, train_matrix: FeatureMatrix) -> LeakageFreePCATransformer:
        """Fit strictly on a training FeatureMatrix."""
        return self.fit(train_matrix.X, feature_names=train_matrix.feature_names)

    def transform_feature_matrix(self, matrix: FeatureMatrix) -> PCAResult:
        """Transform a FeatureMatrix using the fitted PCA without altering raw features."""
        self._check_is_fitted()
        transformed = self.transform(matrix.X)

        if self.mode == PCAMode.NONE or self._pca is None or transformed is None:
            return PCAResult(
                mode=PCAMode.NONE,
                is_applied=False,
                transformed_data=None,
                component_names=[],
                n_components_selected=0,
                explained_variance=np.empty(0, dtype=np.float64),
                explained_variance_ratio=np.empty(0, dtype=np.float64),
                cumulative_explained_variance=np.empty(0, dtype=np.float64),
                full_explained_variance_ratio=np.empty(0, dtype=np.float64),
                full_cumulative_explained_variance=np.empty(0, dtype=np.float64),
                components_loadings=None,
                feature_names=list(matrix.feature_names),
                fitted_on_n_samples=self._fitted_n_samples,
            )

        k = int(self._pca.n_components_)
        return PCAResult(
            mode=self.mode,
            is_applied=True,
            transformed_data=transformed,
            component_names=[f"PC{i + 1}" for i in range(k)],
            n_components_selected=k,
            explained_variance=self._pca.explained_variance_.copy(),
            explained_variance_ratio=self._pca.explained_variance_ratio_.copy(),
            cumulative_explained_variance=np.cumsum(self._pca.explained_variance_ratio_),
            full_explained_variance_ratio=self._full_explained_variance_ratio.copy(),
            full_cumulative_explained_variance=self._full_cumulative_variance.copy(),
            components_loadings=self.pca_components_,
            feature_names=list(self._feature_names),
            fitted_on_n_samples=self._fitted_n_samples,
            excluded_all_missing_features=list(self._all_missing_features),
            excluded_all_missing_reasons=dict(self._all_missing_reasons),
        )
