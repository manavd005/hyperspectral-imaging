"""
Standardized Hyperspectral Data Cube representation.

This module defines the central in-memory data structure used across the
HyperCrop Health Intelligence system. All input loaders convert heterogeneous
image inputs into this unified representation.

Convention:
    Hyperspectral data cube shape = (height, width, bands)
    - height: number of spatial rows (Y)
    - width: number of spatial columns (X)
    - bands: number of spectral channels (Z / λ)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class HyperspectralCube:
    """Standardized internal representation for Hyperspectral Data Cubes.

    Attributes:
        cube: 3D NumPy array of shape (height, width, bands).
        wavelengths: 1D NumPy array of center wavelengths corresponding to each band.
                     Stored in ascending order when sorted. Units default to 'nm'.
        wavelength_unit: Unit string for wavelengths, typically 'nm' (nanometers).
        metadata: Dictionary containing sensor, CRS, affine transform, or file tags.
        source: Description or file path of the data source.
    """

    cube: np.ndarray
    wavelengths: Optional[np.ndarray] = None
    wavelength_unit: str = "nm"
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    radiometric_status: str = "Unknown"

    def __post_init__(self) -> None:
        """Validate array dimensions and alignment with wavelength array."""
        if not isinstance(self.cube, np.ndarray):
            raise TypeError(f"Cube must be a numpy.ndarray, got {type(self.cube).__name__}")

        if self.cube.ndim != 3:
            raise ValueError(
                f"Cube must be 3-dimensional with shape (height, width, bands). "
                f"Received shape: {self.cube.shape} (ndim={self.cube.ndim})"
            )

        if self.wavelengths is not None:
            if not isinstance(self.wavelengths, np.ndarray):
                self.wavelengths = np.asarray(self.wavelengths, dtype=np.float64)
            else:
                self.wavelengths = self.wavelengths.astype(np.float64)

            if self.wavelengths.ndim != 1:
                raise ValueError(
                    f"Wavelengths must be a 1D array. Received shape: {self.wavelengths.shape}"
                )

            if len(self.wavelengths) != self.bands:
                raise ValueError(
                    f"Wavelength array length ({len(self.wavelengths)}) does not match "
                    f"cube band count ({self.bands})."
                )

    # -------------------------------------------------------------------------
    # Spatial and Spectral Dimensions
    # -------------------------------------------------------------------------

    @property
    def height(self) -> int:
        """Number of spatial rows (Y-dimension)."""
        return int(self.cube.shape[0])

    @property
    def width(self) -> int:
        """Number of spatial columns (X-dimension)."""
        return int(self.cube.shape[1])

    @property
    def bands(self) -> int:
        """Number of spectral bands (Z-dimension)."""
        return int(self.cube.shape[2])

    @property
    def number_of_bands(self) -> int:
        """Alias for `bands` satisfying specification requirements."""
        return self.bands

    @property
    def shape(self) -> Tuple[int, int, int]:
        """Dimensional tuple (height, width, bands)."""
        return (self.height, self.width, self.bands)

    @property
    def dtype(self) -> np.dtype:
        """Data type of the cube array."""
        return self.cube.dtype

    # -------------------------------------------------------------------------
    # Data Inspection & Statistics
    # -------------------------------------------------------------------------

    @property
    def min_val(self) -> float:
        """Minimum finite value across the cube."""
        if self.cube.size == 0:
            return 0.0
        finite_mask = np.isfinite(self.cube)
        if not np.any(finite_mask):
            return 0.0
        return float(np.min(self.cube[finite_mask]))

    @property
    def max_val(self) -> float:
        """Maximum finite value across the cube."""
        if self.cube.size == 0:
            return 0.0
        finite_mask = np.isfinite(self.cube)
        if not np.any(finite_mask):
            return 0.0
        return float(np.max(self.cube[finite_mask]))

    @property
    def nan_count(self) -> int:
        """Count of NaN values within the cube."""
        return int(np.isnan(self.cube).sum())

    @property
    def inf_count(self) -> int:
        """Count of positive or negative infinite values."""
        return int(np.isinf(self.cube).sum())

    @property
    def has_wavelengths(self) -> bool:
        """True if non-empty wavelength array is assigned and matches band count."""
        return self.wavelengths is not None and len(self.wavelengths) == self.bands

    @property
    def wavelength_range(self) -> Optional[Tuple[float, float]]:
        """Return (min_wavelength, max_wavelength) or None if wavelengths missing."""
        if not self.has_wavelengths:
            return None
        assert self.wavelengths is not None
        return (float(np.min(self.wavelengths)), float(np.max(self.wavelengths)))

    # -------------------------------------------------------------------------
    # Band Access Helpers
    # -------------------------------------------------------------------------

    def get_band(self, index: int) -> np.ndarray:
        """Extract a single 2D spatial slice (height, width) for band at index.

        Args:
            index: 0-based integer band index in range [0, number_of_bands - 1].

        Returns:
            2D NumPy array with shape (height, width).
        """
        if index < 0 or index >= self.bands:
            raise IndexError(
                f"Band index {index} is out of range for cube with {self.bands} bands "
                f"(valid: 0 to {self.bands - 1})."
            )
        return self.cube[:, :, index]

    def get_band_by_wavelength(self, target_wavelength: float) -> Tuple[int, float, np.ndarray]:
        """Find the band whose center wavelength is closest to target_wavelength.

        Args:
            target_wavelength: Desired spectral wavelength (e.g. 680.0 nm).

        Returns:
            Tuple of (band_index, actual_wavelength, 2D_band_slice).
        """
        if not self.has_wavelengths:
            raise ValueError(
                "Cannot select band by wavelength because wavelength metadata is missing."
            )
        assert self.wavelengths is not None
        diffs = np.abs(self.wavelengths - target_wavelength)
        best_idx = int(np.argmin(diffs))
        actual_wl = float(self.wavelengths[best_idx])
        return best_idx, actual_wl, self.get_band(best_idx)

    def summary(self) -> Dict[str, Any]:
        """Generate a dictionary summary of cube dimensions, statistics, and metadata."""
        wl_range = self.wavelength_range
        return {
            "height": self.height,
            "width": self.width,
            "number_of_bands": self.bands,
            "shape": self.shape,
            "dtype": str(self.dtype),
            "min_val": self.min_val,
            "max_val": self.max_val,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "has_wavelengths": self.has_wavelengths,
            "wavelength_unit": self.wavelength_unit,
            "wavelength_min": wl_range[0] if wl_range else None,
            "wavelength_max": wl_range[1] if wl_range else None,
            "source": self.source,
            "metadata_keys": list(self.metadata.keys()),
        }

    def clone(self) -> HyperspectralCube:
        """Create an independent deep copy of the hyperspectral cube."""
        return HyperspectralCube(
            cube=np.copy(self.cube),
            wavelengths=np.copy(self.wavelengths) if self.wavelengths is not None else None,
            wavelength_unit=self.wavelength_unit,
            metadata=dict(self.metadata),
            source=self.source,
            radiometric_status=self.radiometric_status,
        )

    def slice_bands(self, keep_indices: Sequence[int]) -> HyperspectralCube:
        """Return a new HyperspectralCube containing only the specified band indices.

        Args:
            keep_indices: Sequence of 0-based integer band indices to retain.

        Returns:
            A new HyperspectralCube with sliced spectral bands.
        """
        keep_list = sorted(list(keep_indices))
        if not keep_list:
            raise ValueError("Cannot slice cube: at least one band must be retained.")

        sliced_cube = self.cube[:, :, keep_list]
        sliced_wls = self.wavelengths[keep_list] if self.wavelengths is not None else None

        new_meta = dict(self.metadata)
        new_meta["original_band_count"] = self.bands
        new_meta["retained_band_indices"] = keep_list

        return HyperspectralCube(
            cube=sliced_cube,
            wavelengths=sliced_wls,
            wavelength_unit=self.wavelength_unit,
            metadata=new_meta,
            source=self.source,
            radiometric_status=self.radiometric_status,
        )

    def __repr__(self) -> str:
        wl_info = (
            f"λ=[{self.wavelengths[0]:.1f}..{self.wavelengths[-1]:.1f}{self.wavelength_unit}]"
            if self.has_wavelengths
            else "λ=None"
        )
        return (
            f"<HyperspectralCube shape=({self.height}x{self.width}x{self.bands}) "
            f"dtype={self.dtype} {wl_info} source='{self.source}' status='{self.radiometric_status}'>"
        )
