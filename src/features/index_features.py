"""
Vegetation Index Feature Extraction.

Reuses existing VegetationIndexResult outputs (NDVI, NDRE, GNDVI, SAVI, PRI, NDWI)
from `src.vegetation.indices` and aligns them with extracted vegetation pixel
coordinates without duplicating index calculations.

SCIENTIFIC INVARIANTS:
    - Include only indices marked AVAILABLE with valid index maps.
    - Preserve unavailability reasons for excluded indices.
    - Vegetation indices are spectral features, NOT direct disease or stress labels.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np

from src.data.cube import HyperspectralCube
from src.features.spectral_features import FeatureBlockResult, FeatureMetadata
from src.vegetation.indices import (
    DEFAULT_INDEX_CALCULATORS,
    VegetationIndexResult,
    calculate_index_suite,
)


def extract_index_features(
    coordinates: np.ndarray,
    index_results: Optional[Dict[str, VegetationIndexResult]] = None,
    cube: Optional[HyperspectralCube] = None,
    selected_indices: Optional[Sequence[str]] = None,
    tolerance_nm: float = 20.0,
    savi_L: float = 0.5,
) -> FeatureBlockResult:
    """Extract available vegetation index values at vegetation pixel coordinates.

    Args:
        coordinates: 2D integer array of shape (N_pixels, 2) with [row, col].
        index_results: Precomputed dictionary from `calculate_index_suite`. If None,
            `cube` must be provided so indices can be computed via `calculate_index_suite`.
        cube: Optional HyperspectralCube used only when `index_results` is None.
        selected_indices: Optional subset/order of index names to extract.
        tolerance_nm: Tolerance passed to `calculate_index_suite` if computing indices.
        savi_L: Soil adjustment factor passed to `calculate_index_suite` if computing indices.

    Returns:
        FeatureBlockResult containing valid index columns and availability metadata.
    """
    coords = np.asarray(coordinates)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(
            f"Expected coordinates array of shape (n_pixels, 2) [row, col], got {coords.shape}."
        )
    n_pixels = coords.shape[0]

    if index_results is None:
        if cube is None:
            raise ValueError("Either `index_results` or `cube` must be provided.")
        index_results = calculate_index_suite(
            cube,
            selected_indices=selected_indices,
            tolerance_nm=tolerance_nm,
            savi_L=savi_L,
        )

    ordered_names = list(selected_indices) if selected_indices is not None else [
        name for name in DEFAULT_INDEX_CALCULATORS.keys() if name in index_results
    ]
    # Append any custom keys present in index_results
    for k in index_results.keys():
        if k not in ordered_names:
            ordered_names.append(k)

    columns: List[np.ndarray] = []
    feature_names: List[str] = []
    metadata: List[FeatureMetadata] = []
    unavailable_features: List[FeatureMetadata] = []

    rows = coords[:, 0].astype(np.int64) if n_pixels > 0 else np.empty(0, dtype=np.int64)
    cols = coords[:, 1].astype(np.int64) if n_pixels > 0 else np.empty(0, dtype=np.int64)

    for idx_name in ordered_names:
        res = index_results.get(idx_name)
        if res is None:
            unavailable_features.append(
                FeatureMetadata(
                    name=idx_name,
                    category="vegetation_index",
                    unit="dimensionless",
                    is_available=False,
                    unavailability_reason=f"{idx_name} was not present in vegetation index results.",
                )
            )
            continue

        src_wls = [
            float(sel.selected_wavelength)
            for sel in res.band_selections.values()
            if sel.selected_wavelength is not None
        ]
        src_bands = [
            int(sel.band_index)
            for sel in res.band_selections.values()
            if sel.band_index is not None
        ]
        method_str = res.formula
        if res.parameters:
            params_str = ", ".join(f"{k}={v}" for k, v in res.parameters.items())
            method_str = f"{res.formula} ({params_str})"

        if not res.is_available or res.index_map is None:
            unavailable_features.append(
                FeatureMetadata(
                    name=res.name,
                    category="vegetation_index",
                    unit="dimensionless",
                    source_wavelengths_nm=src_wls,
                    source_band_indices=src_bands,
                    calculation_method=method_str,
                    description=res.description,
                    is_available=False,
                    unavailability_reason=res.unavailability_reason or f"{res.name} unavailable.",
                )
            )
            continue

        h, w = res.index_map.shape
        if n_pixels > 0:
            if np.any(rows < 0) or np.any(rows >= h) or np.any(cols < 0) or np.any(cols >= w):
                raise ValueError(
                    f"Coordinates exceed {res.name} index map dimensions ({h}, {w})."
                )
            vals = res.index_map[rows, cols].astype(np.float64)
            vals = np.where(np.isfinite(vals), vals, np.nan)
        else:
            vals = np.empty(0, dtype=np.float64)

        columns.append(vals)
        feature_names.append(res.name)
        metadata.append(
            FeatureMetadata(
                name=res.name,
                category="vegetation_index",
                unit="dimensionless",
                source_wavelengths_nm=src_wls,
                source_band_indices=src_bands,
                calculation_method=method_str,
                description=res.description,
                is_available=True,
            )
        )

    data = np.column_stack(columns) if columns and n_pixels > 0 else np.empty((n_pixels, len(columns)), dtype=np.float64)
    return FeatureBlockResult(
        data=data,
        feature_names=feature_names,
        metadata=metadata,
        unavailable_features=unavailable_features,
    )
