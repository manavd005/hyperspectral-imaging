"""
Normalization and Standardizing Utilities for Hyperspectral Data Cubes.

Supported Methods:
1. 'none': Preserves original numerical values.
2. 'min_max': Rescales global cube values linearly to [0.0, 1.0].
3. 'per_band_min_max': Rescales each spectral channel independently to [0.0, 1.0].
4. 'standardization': Z-score standardization (zero mean, unit variance) per band: z = (x - mean) / std.
5. 'l2_vector': Normalizes each spatial pixel's spectral signature by its L2 norm.

CRITICAL SCIENTIFIC DIRECTIVE:
    Normalization and standardization adjust numerical scale for statistical modeling
    and machine learning stability. They do NOT convert raw digital numbers or radiance
    into calibrated surface reflectance. Calibration requires solar irradiance models
    and radiometric calibration panels.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
import numpy as np

from src.data.cube import HyperspectralCube


class NormalizationMethod(str, Enum):
    NONE = "none"
    MIN_MAX = "min_max"
    PER_BAND_MIN_MAX = "per_band_min_max"
    STANDARDIZATION = "standardization"
    L2_VECTOR = "l2_vector"


def normalize_cube(
    cube: HyperspectralCube,
    method: NormalizationMethod = NormalizationMethod.NONE,
    eps: float = 1e-8,
) -> HyperspectralCube:
    """Apply normalization to a HyperspectralCube without modifying the original.

    Args:
        cube: HyperspectralCube to normalize.
        method: Chosen NormalizationMethod.
        eps: Small epsilon to prevent division by zero.

    Returns:
        New normalized HyperspectralCube.

    Raises:
        ValueError: If an unrecognized normalization method is provided.
    """
    if isinstance(method, str):
        try:
            method = NormalizationMethod(method.lower())
        except ValueError:
            raise ValueError(
                f"Unknown normalization method '{method}'. "
                f"Available methods: {[m.value for m in NormalizationMethod]}"
            )

    if method == NormalizationMethod.NONE:
        return cube.clone()

    data = np.copy(cube.cube).astype(np.float32)

    # -------------------------------------------------------------------------
    # Option B: Global Min-Max Normalization -> [0, 1]
    # -------------------------------------------------------------------------
    if method == NormalizationMethod.MIN_MAX:
        finite_mask = np.isfinite(data)
        if np.any(finite_mask):
            c_min = float(np.min(data[finite_mask]))
            c_max = float(np.max(data[finite_mask]))
            rng = c_max - c_min
            if rng > eps:
                data[finite_mask] = (data[finite_mask] - c_min) / rng
            else:
                data[finite_mask] = 0.0

    # -------------------------------------------------------------------------
    # Option B.2: Per-Band Min-Max Normalization -> [0, 1]
    # -------------------------------------------------------------------------
    elif method == NormalizationMethod.PER_BAND_MIN_MAX:
        for b in range(cube.bands):
            band = data[:, :, b]
            f_mask = np.isfinite(band)
            if np.any(f_mask):
                b_min = float(np.min(band[f_mask]))
                b_max = float(np.max(band[f_mask]))
                rng = b_max - b_min
                if rng > eps:
                    data[f_mask, b] = (band[f_mask] - b_min) / rng
                else:
                    data[f_mask, b] = 0.0

    # -------------------------------------------------------------------------
    # Option C: Per-Band Standardization (Z-score: mean=0, std=1)
    # -------------------------------------------------------------------------
    elif method == NormalizationMethod.STANDARDIZATION:
        for b in range(cube.bands):
            band = data[:, :, b]
            f_mask = np.isfinite(band)
            if np.any(f_mask):
                b_mean = float(np.mean(band[f_mask]))
                b_std = float(np.std(band[f_mask]))
                if b_std > eps:
                    data[f_mask, b] = (band[f_mask] - b_mean) / b_std
                else:
                    data[f_mask, b] = 0.0

    # -------------------------------------------------------------------------
    # Option D: Spectral L2 Vector Normalization per pixel
    # -------------------------------------------------------------------------
    elif method == NormalizationMethod.L2_VECTOR:
        # Compute L2 norm along spectral dimension (axis=2)
        norm = np.linalg.norm(data, axis=2, keepdims=True)
        valid_norm = norm > eps
        data = np.divide(data, norm, where=valid_norm, out=np.zeros_like(data))

    new_meta = dict(cube.metadata)
    new_meta["normalization"] = {
        "method": method.value,
        "is_radiometric_reflectance": False,
        "note": "Mathematical scaling only; not calibrated physical reflectance.",
    }

    return HyperspectralCube(
        cube=data,
        wavelengths=np.copy(cube.wavelengths) if cube.wavelengths is not None else None,
        wavelength_unit=cube.wavelength_unit,
        metadata=new_meta,
        source=cube.source,
        radiometric_status=cube.radiometric_status,
    )
