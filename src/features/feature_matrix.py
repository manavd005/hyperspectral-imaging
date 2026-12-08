"""
Structured Feature Matrix Builder for Hyperspectral Crop Analysis.

Combines spectral statistics, spectral derivatives, red-edge descriptors,
and valid vegetation indices into a structured tabular matrix for traditional
machine learning while preserving the original hyperspectral cube, wavelengths,
vegetation mask, and pixel coordinates for future deep learning (HybridSN).

SCIENTIFIC INVARIANTS:
    - Rows correspond 1-to-1 with extracted vegetation pixels.
    - Predictive feature matrix `X` does NOT include spatial coordinates [row, col]
      by default, preventing spatial coordinate memorization.
    - Every row retains its exact [row, col] image coordinate mapping.
    - Original hyperspectral cube, wavelengths, mask, and provenance are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.data.cube import HyperspectralCube
from src.features.index_features import extract_index_features
from src.features.red_edge import extract_red_edge_features
from src.features.spectral_features import (
    FeatureBlockResult,
    FeatureMetadata,
    extract_spectral_features,
)
from src.vegetation.indices import VegetationIndexResult, calculate_index_suite
from src.vegetation.masking import extract_vegetation_pixels


@dataclass
class FeatureEngineeringConfig:
    """Configuration options for Task 5 feature engineering."""

    include_summary_stats: bool = True
    include_first_derivative: bool = True
    include_second_derivative: bool = False
    include_red_edge_slope: bool = True
    include_reip: bool = True
    include_indices: bool = True
    selected_indices: Optional[Sequence[str]] = None
    tolerance_nm: float = 20.0
    savi_L: float = 0.5


@dataclass
class FeatureMatrix:
    """Structured vegetation feature matrix with full spatial and DL provenance."""

    X: np.ndarray  # Shape (N_pixels, N_features), predictive features only
    feature_names: List[str]
    feature_metadata: List[FeatureMetadata]
    unavailable_features: List[FeatureMetadata]
    coordinates: np.ndarray  # Shape (N_pixels, 2) -> [row, col]
    pixel_indices: np.ndarray  # Shape (N_pixels,) -> 0-based row indices or flat cube indices
    source_cube: Optional[HyperspectralCube] = None
    wavelengths: Optional[np.ndarray] = None
    vegetation_mask: Optional[np.ndarray] = None
    radiometric_status: str = "Unknown"
    preprocessing_provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            raise ValueError(f"Feature matrix X must be 2D, got shape {self.X.shape}.")
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 2:
            raise ValueError(
                f"Coordinates must have shape (n_pixels, 2), got {self.coordinates.shape}."
            )
        if self.X.shape[0] != self.coordinates.shape[0]:
            raise ValueError(
                f"Row count mismatch: X has {self.X.shape[0]} rows, "
                f"coordinates has {self.coordinates.shape[0]} rows."
            )
        if self.X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Column count mismatch: X has {self.X.shape[1]} columns, "
                f"feature_names has {len(self.feature_names)} names."
            )
        if len(self.feature_metadata) != len(self.feature_names):
            raise ValueError(
                f"Metadata count ({len(self.feature_metadata)}) does not match "
                f"feature count ({len(self.feature_names)})."
            )

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.n_samples, self.n_features)

    def get_pixel_coordinate(self, row_idx: int) -> Tuple[int, int]:
        """Return original image [row, col] for feature matrix row `row_idx`."""
        r, c = self.coordinates[row_idx]
        return int(r), int(c)

    def to_dataframe(self, include_coordinates: bool = False) -> pd.DataFrame:
        """Convert feature matrix to a pandas DataFrame.

        Coordinates are excluded by default so predictive ML inputs never
        inadvertently include spatial row/column indices.
        """
        df = pd.DataFrame(self.X, columns=self.feature_names)
        if include_coordinates:
            coord_df = pd.DataFrame(
                {
                    "row": self.coordinates[:, 0].astype(int),
                    "col": self.coordinates[:, 1].astype(int),
                }
            )
            return pd.concat([coord_df, df], axis=1)
        return df

    def metadata_dataframe(self, include_unavailable: bool = True) -> pd.DataFrame:
        """Return tabular metadata describing all features and provenance."""
        items = list(self.feature_metadata)
        if include_unavailable:
            items.extend(self.unavailable_features)
        if not items:
            return pd.DataFrame(
                columns=[
                    "Feature",
                    "Category",
                    "Status",
                    "Unit",
                    "Source Wavelengths (nm)",
                    "Source Band Indices",
                    "Calculation Method",
                    "Notes / Reason",
                ]
            )
        return pd.DataFrame([m.to_dict() for m in items])

    def select_features(self, selected_names: Sequence[str]) -> FeatureMatrix:
        """Return a new FeatureMatrix containing only explicitly selected features.

        Preserves pixel coordinates, unavailable feature notices, and preserved
        cube/mask references for deep learning.
        """
        name_to_idx = {name: i for i, name in enumerate(self.feature_names)}
        missing = [n for n in selected_names if n not in name_to_idx]
        if missing:
            raise ValueError(f"Requested unknown feature(s): {missing}")

        chosen_indices = [name_to_idx[n] for n in selected_names]
        new_X = (
            self.X[:, chosen_indices].copy()
            if chosen_indices
            else np.empty((self.n_samples, 0), dtype=np.float64)
        )
        new_names = [self.feature_names[i] for i in chosen_indices]
        new_meta = [self.feature_metadata[i] for i in chosen_indices]

        return FeatureMatrix(
            X=new_X,
            feature_names=new_names,
            feature_metadata=new_meta,
            unavailable_features=list(self.unavailable_features),
            coordinates=np.copy(self.coordinates),
            pixel_indices=np.copy(self.pixel_indices),
            source_cube=self.source_cube,
            wavelengths=np.copy(self.wavelengths) if self.wavelengths is not None else None,
            vegetation_mask=np.copy(self.vegetation_mask) if self.vegetation_mask is not None else None,
            radiometric_status=self.radiometric_status,
            preprocessing_provenance=dict(self.preprocessing_provenance),
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "n_vegetation_pixels": self.n_samples,
            "n_features": self.n_features,
            "n_unavailable_features": len(self.unavailable_features),
            "feature_names": list(self.feature_names),
            "coordinates_shape": self.coordinates.shape,
            "source_cube_shape": self.source_cube.shape if self.source_cube is not None else None,
            "vegetation_mask_shape": self.vegetation_mask.shape if self.vegetation_mask is not None else None,
            "radiometric_status": self.radiometric_status,
        }


def _is_cube_normalized(
    cube: HyperspectralCube,
    preprocessing_provenance: Optional[Dict[str, Any]] = None,
) -> bool:
    """Determine whether mathematical normalization was applied to the cube."""
    # Check explicit preprocessing provenance dictionary
    prov = preprocessing_provenance or {}
    ops = prov.get("operations", {}) if isinstance(prov, dict) else {}
    norm_info = ops.get("normalization", {}) if isinstance(ops, dict) else {}
    if isinstance(norm_info, dict) and norm_info.get("method", "none") not in ("none", "", None):
        return True

    # Fallback: check provenance recorded directly in cube.metadata by PreprocessingPipeline
    meta_pipe = cube.metadata.get("preprocessing_pipeline", {}) if isinstance(cube.metadata, dict) else {}
    meta_ops = meta_pipe.get("operations", {}) if isinstance(meta_pipe, dict) else {}
    meta_norm = meta_ops.get("normalization", {}) if isinstance(meta_ops, dict) else {}
    if isinstance(meta_norm, dict) and meta_norm.get("method", "none") not in ("none", "", None):
        return True

    return False


def build_feature_matrix(
    cube: HyperspectralCube,
    vegetation_spectra: Optional[np.ndarray] = None,
    vegetation_coords: Optional[np.ndarray] = None,
    vegetation_mask: Optional[np.ndarray] = None,
    index_results: Optional[Dict[str, VegetationIndexResult]] = None,
    preprocessing_provenance: Optional[Dict[str, Any]] = None,
    config: Optional[FeatureEngineeringConfig] = None,
) -> FeatureMatrix:
    """Build a structured FeatureMatrix from vegetation spectra, coordinates, and indices.

    Preserves the original/preprocessed HyperspectralCube, wavelengths, vegetation mask,
    spatial coordinates, and preprocessing provenance without mutation.
    """
    cfg = config or FeatureEngineeringConfig()

    if vegetation_mask is not None:
        mask_arr = np.asarray(vegetation_mask)
        if mask_arr.shape != (cube.height, cube.width):
            raise ValueError(
                f"Vegetation mask shape {mask_arr.shape} does not match cube spatial dimensions "
                f"({cube.height}, {cube.width})."
            )
        if mask_arr.dtype != bool:
            mask_arr = mask_arr.astype(bool)
    else:
        mask_arr = None

    if vegetation_spectra is None or vegetation_coords is None:
        if mask_arr is None:
            raise ValueError(
                "Either (vegetation_spectra and vegetation_coords) or vegetation_mask must be provided."
            )
        vegetation_spectra, vegetation_coords = extract_vegetation_pixels(cube, mask_arr)

    spectra_arr = np.asarray(vegetation_spectra, dtype=np.float64)
    coords_arr = np.asarray(vegetation_coords, dtype=np.int64)

    if spectra_arr.ndim != 2:
        raise ValueError(f"Expected 2D vegetation_spectra, got shape {spectra_arr.shape}.")
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError(f"Expected 2D vegetation_coords (N, 2), got shape {coords_arr.shape}.")
    if spectra_arr.shape[0] != coords_arr.shape[0]:
        raise ValueError(
            f"Vegetation spectra rows ({spectra_arr.shape[0]}) do not match "
            f"coordinate rows ({coords_arr.shape[0]})."
        )
    if spectra_arr.shape[1] != cube.bands:
        raise ValueError(
            f"Vegetation spectra band count ({spectra_arr.shape[1]}) does not match "
            f"cube bands ({cube.bands})."
        )

    if coords_arr.shape[0] > 0:
        rows = coords_arr[:, 0]
        cols = coords_arr[:, 1]
        if (
            np.any(rows < 0)
            or np.any(rows >= cube.height)
            or np.any(cols < 0)
            or np.any(cols >= cube.width)
        ):
            raise ValueError(
                f"Vegetation coordinates exceed cube spatial bounds ({cube.height}, {cube.width})."
            )

        flat_idx = rows * cube.width + cols
        if len(np.unique(flat_idx)) != len(flat_idx):
            raise ValueError("Duplicate pixel coordinates detected in vegetation_coords.")

        if mask_arr is not None:
            if not np.all(mask_arr[rows, cols]):
                raise ValueError(
                    "Background (non-vegetation) pixel coordinates were passed; "
                    "every coordinate must correspond to a True pixel in vegetation_mask."
                )
            expected_mask_count = int(np.sum(mask_arr))
            if coords_arr.shape[0] != expected_mask_count:
                raise ValueError(
                    f"Coordinate count ({coords_arr.shape[0]}) does not match "
                    f"vegetation mask true-pixel count ({expected_mask_count})."
                )
    elif mask_arr is not None and int(np.sum(mask_arr)) != 0:
        raise ValueError(
            f"Received 0 vegetation coordinates, but vegetation_mask has {int(np.sum(mask_arr))} True pixels."
        )

    wls = np.copy(cube.wavelengths) if cube.has_wavelengths and cube.wavelengths is not None else None
    is_normalized = _is_cube_normalized(cube, preprocessing_provenance)
    blocks: List[FeatureBlockResult] = []

    # 1. Spectral summary and derivative features
    if cfg.include_summary_stats or cfg.include_first_derivative or cfg.include_second_derivative:
        blocks.append(
            extract_spectral_features(
                spectra=spectra_arr,
                wavelengths=wls,
                include_summary_stats=cfg.include_summary_stats,
                include_first_derivative=cfg.include_first_derivative,
                include_second_derivative=cfg.include_second_derivative,
                radiometric_status=cube.radiometric_status,
                is_normalized=is_normalized,
            )
        )

    # 2. Red-edge features
    if cfg.include_red_edge_slope or cfg.include_reip:
        blocks.append(
            extract_red_edge_features(
                spectra=spectra_arr,
                wavelengths=wls,
                include_slope=cfg.include_red_edge_slope,
                include_reip=cfg.include_reip,
                radiometric_status=cube.radiometric_status,
                is_normalized=is_normalized,
            )
        )

    # 3. Vegetation index features (reusing Task 4 results when provided)
    if cfg.include_indices:
        idx_res = index_results
        if idx_res is None:
            idx_res = calculate_index_suite(
                cube,
                selected_indices=cfg.selected_indices,
                tolerance_nm=cfg.tolerance_nm,
                savi_L=cfg.savi_L,
            )
        blocks.append(
            extract_index_features(
                coordinates=coords_arr,
                index_results=idx_res,
                selected_indices=cfg.selected_indices,
            )
        )

    n_pixels = spectra_arr.shape[0]
    data_parts = [b.data for b in blocks if b.data.shape[1] > 0]
    X = np.hstack(data_parts) if data_parts else np.empty((n_pixels, 0), dtype=np.float64)

    feature_names = [n for b in blocks for n in b.feature_names]
    feature_metadata = [m for b in blocks for m in b.metadata]
    unavailable_features = [u for b in blocks for u in b.unavailable_features]

    # Preserve 1D linear pixel index (row * width + col) for unambiguous source mapping
    pixel_indices = (
        coords_arr[:, 0] * cube.width + coords_arr[:, 1]
        if n_pixels > 0
        else np.empty(0, dtype=np.int64)
    )

    return FeatureMatrix(
        X=X,
        feature_names=feature_names,
        feature_metadata=feature_metadata,
        unavailable_features=unavailable_features,
        coordinates=np.copy(coords_arr),
        pixel_indices=pixel_indices,
        source_cube=cube,
        wavelengths=wls,
        vegetation_mask=np.copy(vegetation_mask) if vegetation_mask is not None else None,
        radiometric_status=cube.radiometric_status,
        preprocessing_provenance=dict(preprocessing_provenance or {}),
    )
