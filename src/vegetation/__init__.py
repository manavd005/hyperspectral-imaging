"""
Vegetation Indices and Canopy Masking Package for HyperCrop.

Modules:
    - wavelength_selection: Dynamic wavelength-aware spectral band matching.
    - indices: Vegetation index framework (NDVI, NDRE, GNDVI, SAVI, PRI, NDWI).
    - masking: NDVI-derived canopy thresholding, morphological refinement, and pixel extraction.
"""

from src.vegetation.indices import (
    DEFAULT_INDEX_CALCULATORS,
    IndexStatistics,
    IndexStatus,
    VegetationIndexResult,
    build_index_availability_dataframe,
    calculate_gndvi,
    calculate_index_suite,
    calculate_ndre,
    calculate_ndvi,
    calculate_ndwi,
    calculate_pri,
    calculate_savi,
    compute_index_statistics,
)
from src.vegetation.masking import (
    VegetationMaskResult,
    create_vegetation_mask,
    extract_vegetation_pixels,
    refine_mask_morphology,
)
from src.vegetation.wavelength_selection import (
    BandSelectionResult,
    extract_band_by_wavelength,
    find_nearest_band,
)

__all__ = [
    "BandSelectionResult",
    "find_nearest_band",
    "extract_band_by_wavelength",
    "IndexStatus",
    "IndexStatistics",
    "VegetationIndexResult",
    "compute_index_statistics",
    "calculate_ndvi",
    "calculate_ndre",
    "calculate_gndvi",
    "calculate_savi",
    "calculate_pri",
    "calculate_ndwi",
    "calculate_index_suite",
    "build_index_availability_dataframe",
    "DEFAULT_INDEX_CALCULATORS",
    "VegetationMaskResult",
    "refine_mask_morphology",
    "create_vegetation_mask",
    "extract_vegetation_pixels",
]
