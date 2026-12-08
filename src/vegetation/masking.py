"""
Vegetation Masking and Spatial Refinement.

Extracts a binary vegetation mask from NDVI to separate canopy pixels from
soil, shadows, and background elements, and extracts coordinates and spectra.

CRITICAL SCIENTIFIC DIRECTIVES:
    1. Distinguish vegetation presence from health:
       - The vegetation mask answers: "Is this pixel likely canopy/vegetation?"
       - It does NOT evaluate health status (NDVI > threshold != "healthy").
    2. Non-vegetation pixels are NEVER deleted from the original cube. The mask
       is a separate 2D boolean layer.
    3. Spatial morphological refinement operates strictly on the 2D binary mask,
       never altering underlying spectral pixel values.
    4. Coordinate mapping [row, col] is strictly preserved for downstream ML projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
import numpy as np

try:
    from skimage.morphology import (
        disk,
    )
    try:
        from skimage.morphology import opening as morph_opening, closing as morph_closing
    except ImportError:
        from skimage.morphology import binary_opening as morph_opening, binary_closing as morph_closing
    from skimage.morphology import remove_small_objects
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    from scipy.ndimage import (
        binary_closing as scipy_closing,
        binary_opening as scipy_opening,
        generate_binary_structure,
        label,
    )

from src.data.cube import HyperspectralCube
from src.vegetation.indices import calculate_ndvi


@dataclass
class VegetationMaskResult:
    """Outcome of NDVI-based vegetation masking and optional morphological cleanup."""

    raw_mask: np.ndarray  # 2D boolean array (height, width)
    cleaned_mask: np.ndarray  # 2D boolean array after spatial refinement
    threshold: float
    total_pixels: int
    raw_vegetation_pixels: int
    cleaned_vegetation_pixels: int
    raw_vegetation_percentage: float
    cleaned_vegetation_percentage: float
    cleanup_applied: bool
    cleanup_parameters: Dict[str, Any] = field(default_factory=dict)
    ndvi_map: Optional[np.ndarray] = None

    @property
    def active_mask(self) -> np.ndarray:
        """Return the cleaned mask if cleanup was applied, else raw mask."""
        return self.cleaned_mask if self.cleanup_applied else self.raw_mask

    @property
    def vegetation_pixel_count(self) -> int:
        return self.cleaned_vegetation_pixels if self.cleanup_applied else self.raw_vegetation_pixels

    @property
    def vegetation_percentage(self) -> float:
        return self.cleaned_vegetation_percentage if self.cleanup_applied else self.raw_vegetation_percentage

    def summary(self) -> Dict[str, Any]:
        return {
            "threshold": self.threshold,
            "total_pixels": self.total_pixels,
            "raw_vegetation_pixels": self.raw_vegetation_pixels,
            "raw_vegetation_percentage": round(self.raw_vegetation_percentage, 2),
            "cleaned_vegetation_pixels": self.cleaned_vegetation_pixels,
            "cleaned_vegetation_percentage": round(self.cleaned_vegetation_percentage, 2),
            "cleanup_applied": self.cleanup_applied,
            "cleanup_parameters": self.cleanup_parameters,
        }


def refine_mask_morphology(
    mask: np.ndarray,
    apply_opening: bool = True,
    opening_radius: int = 1,
    apply_closing: bool = True,
    closing_radius: int = 1,
    min_component_size: int = 10,
) -> np.ndarray:
    """Refine 2D boolean vegetation mask via spatial mathematical morphology.

    Operations:
    1. Binary Opening: Disconnects thin bridges and eliminates isolated speckle noise.
    2. Binary Closing: Fills minor interior holes within dense crop canopies.
    3. Small Component Removal: Drops spurious connected components smaller than min_component_size.

    Args:
        mask: 2D boolean array (height, width).
        apply_opening: Whether to perform morphological opening.
        opening_radius: Footprint radius for opening (pixels).
        apply_closing: Whether to perform morphological closing.
        closing_radius: Footprint radius for closing (pixels).
        min_component_size: Minimum pixel area to retain a connected component.

    Returns:
        Refined 2D boolean array (height, width).
    """
    cleaned = np.copy(mask).astype(bool)

    if HAS_SKIMAGE:
        # Step 1: Morphological Opening
        if apply_opening and opening_radius > 0:
            cleaned = morph_opening(cleaned, footprint=disk(opening_radius))

        # Step 2: Morphological Closing
        if apply_closing and closing_radius > 0:
            cleaned = morph_closing(cleaned, footprint=disk(closing_radius))

        # Step 3: Remove tiny isolated components
        if min_component_size > 1:
            try:
                cleaned = remove_small_objects(cleaned, max_size=min_component_size - 1)
            except TypeError:
                cleaned = remove_small_objects(cleaned, min_size=min_component_size)

    else:
        # Fallback using scipy.ndimage
        struct = generate_binary_structure(2, 1)
        if apply_opening and opening_radius > 0:
            cleaned = scipy_opening(cleaned, structure=struct, iterations=opening_radius)
        if apply_closing and closing_radius > 0:
            cleaned = scipy_closing(cleaned, structure=struct, iterations=closing_radius)
        if min_component_size > 1:
            labeled_arr, num_feats = label(cleaned, structure=struct)
            if num_feats > 0:
                sizes = np.bincount(labeled_arr.ravel())
                mask_sizes = sizes >= min_component_size
                mask_sizes[0] = 0  # Background
                cleaned = mask_sizes[labeled_arr]

    return cleaned


def create_vegetation_mask(
    cube: HyperspectralCube,
    ndvi_map: Optional[np.ndarray] = None,
    threshold: float = 0.35,
    apply_cleanup: bool = False,
    apply_opening: bool = True,
    opening_radius: int = 1,
    apply_closing: bool = True,
    closing_radius: int = 1,
    min_component_size: int = 10,
    ndvi_result: Any = None,
) -> VegetationMaskResult:
    """Generate and optionally refine a 2D binary vegetation mask using NDVI.

    Args:
        cube: HyperspectralCube instance.
        ndvi_map: Optional precomputed 2D NDVI array. If None, computed automatically.
        threshold: Heuristic threshold separating vegetation from background (default: 0.35).
        apply_cleanup: Whether to run morphological spatial refinement.
        apply_opening: Enable opening in cleanup.
        opening_radius: Radius for opening footprint.
        apply_closing: Enable closing in cleanup.
        closing_radius: Radius for closing footprint.
        min_component_size: Minimum pixel area to retain.
        ndvi_result: Optional VegetationIndexResult object containing precomputed NDVI.

    Returns:
        VegetationMaskResult containing raw and cleaned masks and area metrics.
    """
    if ndvi_map is None and ndvi_result is not None:
        if hasattr(ndvi_result, "index_map"):
            ndvi_map = ndvi_result.index_map
        elif isinstance(ndvi_result, np.ndarray):
            ndvi_map = ndvi_result

    if ndvi_map is None:
        ndvi_res = calculate_ndvi(cube)
        if not ndvi_res.is_available or ndvi_res.index_map is None:
            raise ValueError(
                f"Cannot generate vegetation mask: NDVI calculation failed. "
                f"Reason: {ndvi_res.unavailability_reason}"
            )
        ndvi_map = ndvi_res.index_map

    total_pixels = cube.height * cube.width

    # Generate raw boolean mask (finite values strictly > threshold)
    raw_mask = np.isfinite(ndvi_map) & (ndvi_map >= threshold)
    raw_count = int(np.sum(raw_mask))
    raw_pct = (raw_count / total_pixels * 100.0) if total_pixels > 0 else 0.0

    cleanup_params = {
        "apply_opening": apply_opening,
        "opening_radius": opening_radius,
        "apply_closing": apply_closing,
        "closing_radius": closing_radius,
        "min_component_size": min_component_size,
    }

    if apply_cleanup:
        cleaned_mask = refine_mask_morphology(
            raw_mask,
            apply_opening=apply_opening,
            opening_radius=opening_radius,
            apply_closing=apply_closing,
            closing_radius=closing_radius,
            min_component_size=min_component_size,
        )
        cleaned_count = int(np.sum(cleaned_mask))
        cleaned_pct = (cleaned_count / total_pixels * 100.0) if total_pixels > 0 else 0.0
    else:
        cleaned_mask = np.copy(raw_mask)
        cleaned_count = raw_count
        cleaned_pct = raw_pct

    return VegetationMaskResult(
        raw_mask=raw_mask,
        cleaned_mask=cleaned_mask,
        threshold=threshold,
        total_pixels=total_pixels,
        raw_vegetation_pixels=raw_count,
        cleaned_vegetation_pixels=cleaned_count,
        raw_vegetation_percentage=raw_pct,
        cleaned_vegetation_percentage=cleaned_pct,
        cleanup_applied=apply_cleanup,
        cleanup_parameters=cleanup_params,
        ndvi_map=ndvi_map,
    )


def extract_vegetation_pixels(
    cube: HyperspectralCube,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract spectral signatures and 2D spatial pixel coordinates for masked vegetation.

    Converts:
        cube: (height, width, bands)
        mask: (height, width) [bool]
    Into:
        vegetation_spectra: (num_vegetation_pixels, bands)
        coordinates: (num_vegetation_pixels, 2) where columns are [row, column]

    Args:
        cube: HyperspectralCube instance.
        mask: 2D boolean vegetation mask.

    Returns:
        Tuple of (vegetation_spectra, coordinates).

    Raises:
        ValueError: If mask shape does not match cube spatial dimensions.
    """
    if mask.shape != (cube.height, cube.width):
        raise ValueError(
            f"Mask dimensions {mask.shape} do not match cube spatial dimensions "
            f"({cube.height}, {cube.width})."
        )

    # Find row, column indices where mask is True
    rows, cols = np.where(mask)
    coordinates = np.column_stack([rows, cols])  # Shape: (N, 2)

    # Extract spectral signatures for each masked pixel
    vegetation_spectra = cube.cube[rows, cols, :]  # Shape: (N, bands)

    return vegetation_spectra, coordinates
