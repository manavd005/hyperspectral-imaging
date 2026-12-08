"""
Spectral Vegetation Indices Calculation Framework.

Provides modular, wavelength-aware calculation for remote-sensing vegetation indices:
1. NDVI (Normalized Difference Vegetation Index)
2. NDRE (Normalized Difference Red Edge Index)
3. GNDVI (Green Normalized Difference Vegetation Index)
4. SAVI (Soil-Adjusted Vegetation Index)
5. PRI (Photochemical Reflectance Index)
6. NDWI (Normalized Difference Water Index - NIR vs. SWIR)

CRITICAL SCIENTIFIC DIRECTIVES:
    - Never hardcode band indices. Bands are selected dynamically using calibrated wavelengths.
    - If required wavelengths are not available within configured tolerance, the index is
      strictly marked UNAVAILABLE with an explicit reason.
    - SWIR is NEVER substituted with visible/NIR bands.
    - Numerical safety: zero denominators and non-finite values result in NaNs for those pixels,
      avoiding division-by-zero crashes or misleading zero-values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.data.cube import HyperspectralCube
from src.vegetation.wavelength_selection import (
    BandSelectionResult,
    extract_band_by_wavelength,
    find_nearest_band,
)


class IndexStatus(str, Enum):
    AVAILABLE = "Available"
    UNAVAILABLE = "Unavailable"


@dataclass
class IndexStatistics:
    """Summary descriptive statistics for a calculated 2D index map."""

    valid_pixel_count: int
    total_pixel_count: int
    min_val: float
    max_val: float
    mean_val: float
    median_val: float
    std_val: float
    p05_val: float
    p25_val: float
    p75_val: float
    p95_val: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid_pixels": self.valid_pixel_count,
            "total_pixels": self.total_pixel_count,
            "min": round(self.min_val, 4),
            "max": round(self.max_val, 4),
            "mean": round(self.mean_val, 4),
            "median": round(self.median_val, 4),
            "std": round(self.std_val, 4),
            "p05": round(self.p05_val, 4),
            "p25": round(self.p25_val, 4),
            "p75": round(self.p75_val, 4),
            "p95": round(self.p95_val, 4),
        }


def compute_index_statistics(
    index_map: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Optional[IndexStatistics]:
    """Compute robust percentiles and summary statistics on valid index pixels.

    Args:
        index_map: 2D array of index values (height, width).
        mask: Optional boolean 2D mask (e.g. vegetation mask). If provided,
              statistics are computed only where mask is True and index is finite.

    Returns:
        IndexStatistics dataclass or None if no valid finite pixels exist.
    """
    total_pixels = index_map.size
    finite_mask = np.isfinite(index_map)
    if mask is not None:
        finite_mask = finite_mask & mask

    valid_vals = index_map[finite_mask]
    if valid_vals.size == 0:
        return None

    return IndexStatistics(
        valid_pixel_count=int(valid_vals.size),
        total_pixel_count=total_pixels,
        min_val=float(np.min(valid_vals)),
        max_val=float(np.max(valid_vals)),
        mean_val=float(np.mean(valid_vals)),
        median_val=float(np.median(valid_vals)),
        std_val=float(np.std(valid_vals)),
        p05_val=float(np.percentile(valid_vals, 5)),
        p25_val=float(np.percentile(valid_vals, 25)),
        p75_val=float(np.percentile(valid_vals, 75)),
        p95_val=float(np.percentile(valid_vals, 95)),
    )


@dataclass
class VegetationIndexResult:
    """Outcome of calculating a single vegetation index."""

    name: str
    formula: str
    description: str
    status: IndexStatus
    band_selections: Dict[str, BandSelectionResult] = field(default_factory=dict)
    index_map: Optional[np.ndarray] = None  # 2D array (height, width)
    unavailability_reason: str = ""
    global_statistics: Optional[IndexStatistics] = None
    vegetation_statistics: Optional[IndexStatistics] = None
    parameters: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_available(self) -> bool:
        return self.status == IndexStatus.AVAILABLE

    def get_statistics_for_mask(self, mask: np.ndarray) -> Optional[IndexStatistics]:
        """Compute statistics for this index strictly over the provided boolean mask."""
        if not self.is_available or self.index_map is None:
            return None
        return compute_index_statistics(self.index_map, mask=mask)

    def statistics(self, mask: Optional[np.ndarray] = None) -> Optional[IndexStatistics]:
        """Compute statistics for this index over valid pixels or optional mask."""
        if not self.is_available or self.index_map is None:
            return None
        return compute_index_statistics(self.index_map, mask=mask)

    def summary_row(self) -> Dict[str, Any]:
        """Dictionary row for UI display in the availability table."""
        req_str = ", ".join(
            f"{role}: {sel.target_wavelength:.1f}nm"
            for role, sel in self.band_selections.items()
        )
        if self.is_available:
            sel_str = ", ".join(
                f"{role}: {sel.selected_wavelength:.1f}nm (Δ={sel.difference_nm:.1f}nm)"
                for role, sel in self.band_selections.items()
                if sel.selected_wavelength is not None and sel.difference_nm is not None
            )
            notes = "Ready for analysis"
        else:
            sel_str = "N/A"
            notes = self.unavailability_reason

        return {
            "Index": self.name,
            "Status": self.status.value,
            "Formula": self.formula,
            "Required Wavelengths": req_str,
            "Selected Wavelengths": sel_str,
            "Notes / Reason": notes,
        }


def _safe_normalized_difference(
    band_a: np.ndarray,
    band_b: np.ndarray,
) -> np.ndarray:
    """Safely compute (band_a - band_b) / (band_a + band_b).

    Returns np.nan where denominator is zero, negative, or either band is non-finite.
    """
    numerator = band_a.astype(np.float64) - band_b.astype(np.float64)
    denominator = band_a.astype(np.float64) + band_b.astype(np.float64)

    # Valid mask where denominator != 0 and both bands are finite
    valid = np.isfinite(band_a) & np.isfinite(band_b) & (denominator != 0.0)

    result = np.full(band_a.shape, np.nan, dtype=np.float32)
    result[valid] = (numerator[valid] / denominator[valid]).astype(np.float32)

    return result


# =============================================================================
# INDEX IMPLEMENTATIONS
# =============================================================================

def calculate_ndvi(
    cube: HyperspectralCube,
    target_red_nm: float = 665.0,
    target_nir_nm: float = 800.0,
    tolerance_nm: float = 20.0,
) -> VegetationIndexResult:
    """Calculate Normalized Difference Vegetation Index (NDVI).

    Formula:
        NDVI = (NIR - RED) / (NIR + RED)
    """
    name = "NDVI"
    formula = "(NIR - RED) / (NIR + RED)"
    desc = "Primary indicator of chlorophyll abundance, canopy greenness, and vegetation presence."

    sel_red, red_band = extract_band_by_wavelength(cube, target_red_nm, role="RED", tolerance_nm=tolerance_nm)
    sel_nir, nir_band = extract_band_by_wavelength(cube, target_nir_nm, role="NIR", tolerance_nm=tolerance_nm)

    selections = {"RED": sel_red, "NIR": sel_nir}

    if not sel_red.is_available or not sel_nir.is_available:
        missing = [role for role, sel in selections.items() if not sel.is_available]
        reasons = "; ".join(selections[m].reason for m in missing)
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=f"Missing required band(s) [{', '.join(missing)}]: {reasons}",
        )

    assert red_band is not None and nir_band is not None
    index_map = _safe_normalized_difference(nir_band, red_band)
    stats = compute_index_statistics(index_map)

    return VegetationIndexResult(
        name=name,
        formula=formula,
        description=desc,
        status=IndexStatus.AVAILABLE,
        band_selections=selections,
        index_map=index_map,
        global_statistics=stats,
    )


def calculate_ndre(
    cube: HyperspectralCube,
    target_red_edge_nm: float = 705.0,
    target_nir_nm: float = 800.0,
    tolerance_nm: float = 20.0,
) -> VegetationIndexResult:
    """Calculate Normalized Difference Red Edge Index (NDRE).

    Formula:
        NDRE = (NIR - RED_EDGE) / (NIR + RED_EDGE)
    """
    name = "NDRE"
    formula = "(NIR - RED_EDGE) / (NIR + RED_EDGE)"
    desc = "Red-edge sensitivity index; avoids early saturation in dense crop canopies."

    sel_re, re_band = extract_band_by_wavelength(cube, target_red_edge_nm, role="RED_EDGE", tolerance_nm=tolerance_nm)
    sel_nir, nir_band = extract_band_by_wavelength(cube, target_nir_nm, role="NIR", tolerance_nm=tolerance_nm)

    selections = {"RED_EDGE": sel_re, "NIR": sel_nir}

    if not sel_re.is_available or not sel_nir.is_available:
        missing = [role for role, sel in selections.items() if not sel.is_available]
        reasons = "; ".join(selections[m].reason for m in missing)
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=f"Missing required band(s) [{', '.join(missing)}]: {reasons}",
        )

    assert re_band is not None and nir_band is not None
    index_map = _safe_normalized_difference(nir_band, re_band)
    stats = compute_index_statistics(index_map)

    return VegetationIndexResult(
        name=name,
        formula=formula,
        description=desc,
        status=IndexStatus.AVAILABLE,
        band_selections=selections,
        index_map=index_map,
        global_statistics=stats,
    )


def calculate_gndvi(
    cube: HyperspectralCube,
    target_green_nm: float = 550.0,
    target_nir_nm: float = 800.0,
    tolerance_nm: float = 20.0,
) -> VegetationIndexResult:
    """Calculate Green Normalized Difference Vegetation Index (GNDVI).

    Formula:
        GNDVI = (NIR - GREEN) / (NIR + GREEN)
    """
    name = "GNDVI"
    formula = "(NIR - GREEN) / (NIR + GREEN)"
    desc = "Green-channel reflectance index; sensitive to chlorophyll concentration and nitrogen uptake."

    sel_g, green_band = extract_band_by_wavelength(cube, target_green_nm, role="GREEN", tolerance_nm=tolerance_nm)
    sel_nir, nir_band = extract_band_by_wavelength(cube, target_nir_nm, role="NIR", tolerance_nm=tolerance_nm)

    selections = {"GREEN": sel_g, "NIR": sel_nir}

    if not sel_g.is_available or not sel_nir.is_available:
        missing = [role for role, sel in selections.items() if not sel.is_available]
        reasons = "; ".join(selections[m].reason for m in missing)
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=f"Missing required band(s) [{', '.join(missing)}]: {reasons}",
        )

    assert green_band is not None and nir_band is not None
    index_map = _safe_normalized_difference(nir_band, green_band)
    stats = compute_index_statistics(index_map)

    return VegetationIndexResult(
        name=name,
        formula=formula,
        description=desc,
        status=IndexStatus.AVAILABLE,
        band_selections=selections,
        index_map=index_map,
        global_statistics=stats,
    )


def calculate_savi(
    cube: HyperspectralCube,
    target_red_nm: float = 665.0,
    target_nir_nm: float = 800.0,
    tolerance_nm: float = 20.0,
    L: float = 0.5,
) -> VegetationIndexResult:
    """Calculate Soil-Adjusted Vegetation Index (SAVI).

    Formula:
        SAVI = ((NIR - RED) / (NIR + RED + L)) * (1 + L)
    """
    name = "SAVI"
    formula = f"((NIR - RED) / (NIR + RED + {L})) * (1 + {L})"
    desc = "Soil-adjusted index that minimizes soil background reflectance effects in low-canopy crops."

    sel_red, red_band = extract_band_by_wavelength(cube, target_red_nm, role="RED", tolerance_nm=tolerance_nm)
    sel_nir, nir_band = extract_band_by_wavelength(cube, target_nir_nm, role="NIR", tolerance_nm=tolerance_nm)

    selections = {"RED": sel_red, "NIR": sel_nir}

    if not sel_red.is_available or not sel_nir.is_available:
        missing = [role for role, sel in selections.items() if not sel.is_available]
        reasons = "; ".join(selections[m].reason for m in missing)
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=f"Missing required band(s) [{', '.join(missing)}]: {reasons}",
            parameters={"L": L},
        )

    assert red_band is not None and nir_band is not None

    num = nir_band.astype(np.float64) - red_band.astype(np.float64)
    den = nir_band.astype(np.float64) + red_band.astype(np.float64) + L

    valid = np.isfinite(red_band) & np.isfinite(nir_band) & (den != 0.0)
    result = np.full(red_band.shape, np.nan, dtype=np.float32)
    result[valid] = ((num[valid] / den[valid]) * (1.0 + L)).astype(np.float32)

    stats = compute_index_statistics(result)

    return VegetationIndexResult(
        name=name,
        formula=formula,
        description=desc,
        status=IndexStatus.AVAILABLE,
        band_selections=selections,
        index_map=result,
        global_statistics=stats,
        parameters={"L": L},
    )


def calculate_pri(
    cube: HyperspectralCube,
    target_531_nm: float = 531.0,
    target_570_nm: float = 570.0,
    tolerance_nm: float = 12.0,
) -> VegetationIndexResult:
    """Calculate Photochemical Reflectance Index (PRI).

    Formula:
        PRI = (R531 - R570) / (R531 + R570)
    """
    name = "PRI"
    formula = "(R531 - R570) / (R531 + R570)"
    desc = "Narrowband photosynthetic light-use efficiency index reflecting xanthophyll cycle carotenoid activity."

    sel_531, band_531 = extract_band_by_wavelength(cube, target_531_nm, role="R531", tolerance_nm=tolerance_nm)
    sel_570, band_570 = extract_band_by_wavelength(cube, target_570_nm, role="R570", tolerance_nm=tolerance_nm)

    selections = {"R531": sel_531, "R570": sel_570}

    if not sel_531.is_available or not sel_570.is_available:
        missing = [role for role, sel in selections.items() if not sel.is_available]
        reasons = "; ".join(selections[m].reason for m in missing)
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=f"Missing required narrowband channel(s) [{', '.join(missing)}]: {reasons}",
        )

    if sel_531.band_index is None or sel_570.band_index is None or sel_531.band_index == sel_570.band_index:
        shared_info = (
            f" ({sel_531.selected_wavelength:.1f} nm, band index {sel_531.band_index})"
            if sel_531.selected_wavelength is not None and sel_531.band_index is not None
            else ""
        )
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=(
                f"PRI unavailable: R531 and R570 resolve to the same spectral band{shared_info}. "
                "Two distinct spectral bands are required."
            ),
        )

    assert band_531 is not None and band_570 is not None
    index_map = _safe_normalized_difference(band_531, band_570)
    stats = compute_index_statistics(index_map)

    return VegetationIndexResult(
        name=name,
        formula=formula,
        description=desc,
        status=IndexStatus.AVAILABLE,
        band_selections=selections,
        index_map=index_map,
        global_statistics=stats,
    )


def calculate_ndwi(
    cube: HyperspectralCube,
    target_nir_nm: float = 800.0,
    target_swir_nm: float = 1240.0,
    tolerance_nm: float = 30.0,
) -> VegetationIndexResult:
    """Calculate Normalized Difference Water Index (NDWI) using Gao (1996) formulation.

    Formula:
        NDWI = (NIR - SWIR) / (NIR + SWIR)
    """
    name = "NDWI"
    formula = "(NIR - SWIR) / (NIR + SWIR)"
    desc = "Canopy water content and liquid moisture index sensitive to shortwave-infrared absorption."

    sel_nir, nir_band = extract_band_by_wavelength(cube, target_nir_nm, role="NIR", tolerance_nm=tolerance_nm)
    sel_swir, swir_band = extract_band_by_wavelength(cube, target_swir_nm, role="SWIR", tolerance_nm=tolerance_nm)

    selections = {"NIR": sel_nir, "SWIR": sel_swir}

    if not sel_nir.is_available or not sel_swir.is_available:
        missing = [role for role, sel in selections.items() if not sel.is_available]
        reasons = "; ".join(selections[m].reason for m in missing)
        return VegetationIndexResult(
            name=name,
            formula=formula,
            description=desc,
            status=IndexStatus.UNAVAILABLE,
            band_selections=selections,
            unavailability_reason=(
                f"NDWI unavailable because the uploaded dataset does not contain a suitable "
                f"SWIR wavelength (target: ~{target_swir_nm:.0f} nm) within tolerance. "
                "Visible or NIR channels cannot be substituted for SWIR moisture absorption."
            ),
        )

    assert nir_band is not None and swir_band is not None
    index_map = _safe_normalized_difference(nir_band, swir_band)
    stats = compute_index_statistics(index_map)

    return VegetationIndexResult(
        name=name,
        formula=formula,
        description=desc,
        status=IndexStatus.AVAILABLE,
        band_selections=selections,
        index_map=index_map,
        global_statistics=stats,
    )


# =============================================================================
# INDEX SUITE ORCHESTRATOR
# =============================================================================

DEFAULT_INDEX_CALCULATORS: Dict[str, Callable[..., VegetationIndexResult]] = {
    "NDVI": calculate_ndvi,
    "NDRE": calculate_ndre,
    "GNDVI": calculate_gndvi,
    "SAVI": calculate_savi,
    "PRI": calculate_pri,
    "NDWI": calculate_ndwi,
}


def calculate_index_suite(
    cube: HyperspectralCube,
    selected_indices: Optional[Sequence[str]] = None,
    tolerance_nm: float = 20.0,
    savi_L: float = 0.5,
) -> Dict[str, VegetationIndexResult]:
    """Calculate all or selected vegetation indices on a HyperspectralCube.

    Args:
        cube: Processed HyperspectralCube.
        selected_indices: List of index names (e.g. ['NDVI', 'NDRE']). If None, all are evaluated.
        tolerance_nm: Default wavelength matching tolerance in nm.
        savi_L: Soil adjustment parameter for SAVI.

    Returns:
        Dictionary mapping index name -> VegetationIndexResult.
    """
    to_calc = selected_indices or list(DEFAULT_INDEX_CALCULATORS.keys())
    results: Dict[str, VegetationIndexResult] = {}

    for name in to_calc:
        if name == "NDVI":
            results[name] = calculate_ndvi(cube, tolerance_nm=tolerance_nm)
        elif name == "NDRE":
            results[name] = calculate_ndre(cube, tolerance_nm=tolerance_nm)
        elif name == "GNDVI":
            results[name] = calculate_gndvi(cube, tolerance_nm=tolerance_nm)
        elif name == "SAVI":
            results[name] = calculate_savi(cube, tolerance_nm=tolerance_nm, L=savi_L)
        elif name == "PRI":
            results[name] = calculate_pri(cube, tolerance_nm=tolerance_nm)
        elif name == "NDWI":
            results[name] = calculate_ndwi(cube, tolerance_nm=tolerance_nm)

    return results


def build_index_availability_dataframe(
    results: Dict[str, VegetationIndexResult],
) -> pd.DataFrame:
    """Generate pandas DataFrame summary of index availability table."""
    rows = [res.summary_row() for res in results.values()]
    return pd.DataFrame(rows)
