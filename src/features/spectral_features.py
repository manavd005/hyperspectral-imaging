"""
Spectral Feature Extraction for Hyperspectral Vegetation Pixels.

Computes per-pixel spectral summary statistics and spectral derivatives
using actual calibrated wavelengths without assuming uniform band spacing.

SCIENTIFIC INVARIANTS:
    - Never assume uniformly spaced wavelengths: all spectral derivatives
      divide by the actual wavelength differences Δλ = λ_{i+1} - λ_i.
    - Missing or non-finite bands are handled explicitly without silent zeroing.
    - If wavelength metadata is unavailable or insufficient, derivative features
      are marked UNAVAILABLE with an explicit scientific reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class FeatureMetadata:
    """Scientific provenance and metadata for an engineered feature."""

    name: str
    category: str
    unit: str
    source_wavelengths_nm: List[float] = field(default_factory=list)
    source_band_indices: List[int] = field(default_factory=list)
    calculation_method: str = ""
    description: str = ""
    is_available: bool = True
    unavailability_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata to a flat dictionary suitable for DataFrames."""
        wl_str = (
            ", ".join(f"{w:.1f}" for w in self.source_wavelengths_nm)
            if self.source_wavelengths_nm
            else "N/A"
        )
        band_str = (
            ", ".join(str(b) for b in self.source_band_indices)
            if self.source_band_indices
            else "N/A"
        )
        return {
            "Feature": self.name,
            "Category": self.category,
            "Status": "Available" if self.is_available else "Unavailable",
            "Unit": self.unit,
            "Source Wavelengths (nm)": wl_str,
            "Source Band Indices": band_str,
            "Calculation Method": self.calculation_method,
            "Notes / Reason": self.unavailability_reason if not self.is_available else self.description,
        }


@dataclass
class FeatureBlockResult:
    """Result container returned by individual feature extractors."""

    data: np.ndarray  # Shape (N_pixels, N_features), float64
    feature_names: List[str]
    metadata: List[FeatureMetadata]
    unavailable_features: List[FeatureMetadata] = field(default_factory=list)


def resolve_radiometric_units(
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> Dict[str, str]:
    """Resolve honest units and phrasing from cube radiometric status and normalization.

    Never labels unknown, raw DN, or mathematically normalized data as physical
    surface reflectance.
    """
    status = (radiometric_status or "Unknown").strip()
    if is_normalized:
        origin = (
            f"normalized from {status}; mathematical scaling only"
            if status != "Unknown"
            else "normalized; uncalibrated mathematical scaling"
        )
        return {
            "summary_unit": f"normalized value ({origin})",
            "d1_unit": "normalized value/nm",
            "d2_unit": "normalized value/nm^2",
            "signal_noun": "normalized spectral value",
            "derivative_note": f"Numerical spectral derivative on normalized values ({origin}, not calibrated reflectance).",
        }

    if status == "Reflectance":
        return {
            "summary_unit": "reflectance",
            "d1_unit": "reflectance/nm",
            "d2_unit": "reflectance/nm^2",
            "signal_noun": "reflectance",
            "derivative_note": "Calibrated reflectance spectral derivative.",
        }
    if status == "Radiance":
        return {
            "summary_unit": "radiance",
            "d1_unit": "radiance/nm",
            "d2_unit": "radiance/nm^2",
            "signal_noun": "radiance",
            "derivative_note": "Numerical radiance spectral derivative (not surface reflectance).",
        }
    if status == "Raw/Digital Number":
        return {
            "summary_unit": "DN",
            "d1_unit": "DN/nm",
            "d2_unit": "DN/nm^2",
            "signal_noun": "raw digital number (DN)",
            "derivative_note": "Numerical spectral derivative of raw digital numbers (not calibrated reflectance).",
        }

    return {
        "summary_unit": "value (uncalibrated)",
        "d1_unit": "value/nm (uncalibrated)",
        "d2_unit": "value/nm^2 (uncalibrated)",
        "signal_noun": "uncalibrated spectral value",
        "derivative_note": f"Numerical spectral derivative (radiometric status: {status}; not calibrated reflectance).",
    }


def _format_wl_tag(wl: float) -> str:
    """Format a wavelength cleanly for feature column names."""
    if np.isclose(wl, round(wl)):
        return str(int(round(wl)))
    return f"{wl:.1f}".replace(".", "p")


def _validate_spectra_and_wavelengths(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate 2D vegetation spectra array and optional 1D wavelength vector."""
    arr = np.asarray(spectra, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D spectra array (n_pixels, bands), got shape {arr.shape}."
        )

    n_bands = arr.shape[1]
    if wavelengths is None:
        return arr, None

    wl_arr = np.asarray(wavelengths, dtype=np.float64)
    if wl_arr.ndim != 1 or len(wl_arr) != n_bands:
        raise ValueError(
            f"Wavelength length ({len(wl_arr) if wl_arr.ndim == 1 else wl_arr.shape}) "
            f"must match spectra band count ({n_bands})."
        )

    return arr, wl_arr


def _get_sorted_valid_wavelength_order(
    wl_arr: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Return ascending band order if wavelengths are finite and strictly distinct."""
    if not np.all(np.isfinite(wl_arr)):
        return None, "Wavelength array contains non-finite (NaN or Inf) values."

    order = np.argsort(wl_arr)
    sorted_wls = wl_arr[order]
    diffs = np.diff(sorted_wls)
    if len(diffs) > 0 and np.any(diffs <= 0.0):
        return None, "Wavelengths contain duplicate or non-increasing values; derivative spacing is undefined."

    return order, None


def compute_spectral_summary_features(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]] = None,
    unit: Optional[str] = None,
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> FeatureBlockResult:
    """Compute per-pixel spectral mean, std, min, max, and range across valid bands.

    Args:
        spectra: 2D array of shape (N_pixels, bands).
        wavelengths: Optional 1D array of wavelengths in nm for provenance metadata.
        unit: Optional explicit unit label overriding radiometric status resolution.
        radiometric_status: Cube radiometric status (e.g., 'Unknown', 'Raw/Digital Number', 'Reflectance').
        is_normalized: Whether mathematical normalization was applied during preprocessing.

    Returns:
        FeatureBlockResult with 5 summary features per pixel.
    """
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels, n_bands = arr.shape
    rad_info = resolve_radiometric_units(radiometric_status=radiometric_status, is_normalized=is_normalized)
    resolved_unit = unit if unit is not None else rad_info["summary_unit"]
    sig_noun = rad_info["signal_noun"]

    if n_bands == 0:
        unavailable = [
            FeatureMetadata(
                name="spectral_summary",
                category="spectral_summary",
                unit=resolved_unit,
                calculation_method="Per-pixel statistics across spectral bands",
                is_available=False,
                unavailability_reason="No spectral bands available in spectra array.",
            )
        ]
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=unavailable,
        )

    # Treat non-finite (NaN/Inf) entries as missing without crashing or zero-filling
    clean = np.where(np.isfinite(arr), arr, np.nan)
    valid_counts = np.sum(np.isfinite(clean), axis=1)
    has_any_valid = valid_counts > 0

    spec_mean = np.full(n_pixels, np.nan, dtype=np.float64)
    spec_std = np.full(n_pixels, np.nan, dtype=np.float64)
    spec_min = np.full(n_pixels, np.nan, dtype=np.float64)
    spec_max = np.full(n_pixels, np.nan, dtype=np.float64)
    spec_range = np.full(n_pixels, np.nan, dtype=np.float64)

    if np.any(has_any_valid):
        valid_rows = clean[has_any_valid]
        spec_mean[has_any_valid] = np.nanmean(valid_rows, axis=1)
        spec_std[has_any_valid] = np.nanstd(valid_rows, axis=1)
        row_min = np.nanmin(valid_rows, axis=1)
        row_max = np.nanmax(valid_rows, axis=1)
        spec_min[has_any_valid] = row_min
        spec_max[has_any_valid] = row_max
        spec_range[has_any_valid] = row_max - row_min

    src_wls = wl_arr.tolist() if wl_arr is not None else []
    src_bands = list(range(n_bands))

    feature_specs = [
        ("spec_mean", spec_mean, f"Mean across finite spectral bands ({sig_noun})", f"Average {sig_noun} across spectrum."),
        ("spec_std", spec_std, f"Standard deviation across finite spectral bands ({sig_noun})", f"Spectral dispersion of {sig_noun} across bands."),
        ("spec_min", spec_min, f"Minimum across finite spectral bands ({sig_noun})", f"Lowest {sig_noun} across spectrum."),
        ("spec_max", spec_max, f"Maximum across finite spectral bands ({sig_noun})", f"Peak {sig_noun} across spectrum."),
        ("spec_range", spec_range, f"spec_max - spec_min across finite spectral bands ({sig_noun})", f"Dynamic range of {sig_noun} across spectrum."),
    ]

    data = np.column_stack([col for _, col, _, _ in feature_specs]) if n_pixels > 0 else np.empty((0, 5), dtype=np.float64)
    names = [name for name, _, _, _ in feature_specs]
    metadata = [
        FeatureMetadata(
            name=name,
            category="spectral_summary",
            unit=resolved_unit,
            source_wavelengths_nm=list(src_wls),
            source_band_indices=list(src_bands),
            calculation_method=method,
            description=desc,
            is_available=True,
        )
        for name, _, method, desc in feature_specs
    ]

    return FeatureBlockResult(data=data, feature_names=names, metadata=metadata)


def compute_first_derivative_features(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]],
    unit: Optional[str] = None,
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> FeatureBlockResult:
    """Compute spectral first derivatives using actual wavelength spacing Δλ.

    For each adjacent sorted band pair (i, i+1):
        d1_i = (S(λ_{i+1}) - S(λ_i)) / (λ_{i+1} - λ_i)

    Never assumes uniform band spacing.
    """
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels, n_bands = arr.shape
    rad_info = resolve_radiometric_units(radiometric_status=radiometric_status, is_normalized=is_normalized)
    resolved_unit = unit if unit is not None else rad_info["d1_unit"]

    if wl_arr is None or n_bands < 2:
        reason = (
            "Wavelength metadata is required to compute spectral derivatives."
            if wl_arr is None
            else f"At least 2 spectral bands are required for first derivatives (found {n_bands})."
        )
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[
                FeatureMetadata(
                    name="spectral_first_derivative",
                    category="first_derivative",
                    unit=resolved_unit,
                    calculation_method="(S_{i+1} - S_i) / (λ_{i+1} - λ_i)",
                    is_available=False,
                    unavailability_reason=reason,
                )
            ],
        )

    order, err = _get_sorted_valid_wavelength_order(wl_arr)
    if order is None:
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[
                FeatureMetadata(
                    name="spectral_first_derivative",
                    category="first_derivative",
                    unit=resolved_unit,
                    source_wavelengths_nm=wl_arr.tolist(),
                    calculation_method="(S_{i+1} - S_i) / (λ_{i+1} - λ_i)",
                    is_available=False,
                    unavailability_reason=err or "Invalid wavelength spacing.",
                )
            ],
        )

    sorted_wls = wl_arr[order]
    sorted_spectra = np.where(np.isfinite(arr[:, order]), arr[:, order], np.nan)
    delta_wl = np.diff(sorted_wls)  # Shape (n_bands - 1,)

    # Exact finite difference per interval using actual Δλ
    d1 = np.diff(sorted_spectra, axis=1) / delta_wl[np.newaxis, :]

    names: List[str] = []
    meta: List[FeatureMetadata] = []
    for i in range(len(delta_wl)):
        w1 = float(sorted_wls[i])
        w2 = float(sorted_wls[i + 1])
        b1 = int(order[i])
        b2 = int(order[i + 1])
        mid_wl = 0.5 * (w1 + w2)
        feat_name = f"d1_{_format_wl_tag(w1)}_{_format_wl_tag(w2)}nm"
        names.append(feat_name)
        meta.append(
            FeatureMetadata(
                name=feat_name,
                category="first_derivative",
                unit=resolved_unit,
                source_wavelengths_nm=[w1, w2],
                source_band_indices=[b1, b2],
                calculation_method=f"(S({w2:.1f}nm) - S({w1:.1f}nm)) / ({w2 - w1:.2f} nm)",
                description=(
                    f"First spectral derivative across {w1:.1f}–{w2:.1f} nm (midpoint {mid_wl:.1f} nm). "
                    f"{rad_info['derivative_note']}"
                ),
                is_available=True,
            )
        )

    return FeatureBlockResult(data=d1, feature_names=names, metadata=meta)


def compute_second_derivative_features(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]],
    unit: Optional[str] = None,
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> FeatureBlockResult:
    """Compute spectral second derivatives on potentially non-uniform wavelengths.

    For consecutive sorted bands (j-1, j, j+1):
        d2_j = (d1_j - d1_{j-1}) / (0.5 * (λ_{j+1} - λ_{j-1}))
    where d1_j = (S_{j+1} - S_j) / (λ_{j+1} - λ_j).

    Exact for quadratic spectra on arbitrary non-uniform wavelength grids.
    """
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels, n_bands = arr.shape
    rad_info = resolve_radiometric_units(radiometric_status=radiometric_status, is_normalized=is_normalized)
    resolved_unit = unit if unit is not None else rad_info["d2_unit"]

    if wl_arr is None or n_bands < 3:
        reason = (
            "Wavelength metadata is required to compute spectral second derivatives."
            if wl_arr is None
            else f"At least 3 spectral bands are required for second derivatives (found {n_bands})."
        )
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[
                FeatureMetadata(
                    name="spectral_second_derivative",
                    category="second_derivative",
                    unit=resolved_unit,
                    calculation_method="Non-uniform central second derivative over consecutive band triplets",
                    is_available=False,
                    unavailability_reason=reason,
                )
            ],
        )

    order, err = _get_sorted_valid_wavelength_order(wl_arr)
    if order is None:
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[
                FeatureMetadata(
                    name="spectral_second_derivative",
                    category="second_derivative",
                    unit=resolved_unit,
                    source_wavelengths_nm=wl_arr.tolist(),
                    calculation_method="Non-uniform central second derivative",
                    is_available=False,
                    unavailability_reason=err or "Invalid wavelength spacing.",
                )
            ],
        )

    sorted_wls = wl_arr[order]
    sorted_spectra = np.where(np.isfinite(arr[:, order]), arr[:, order], np.nan)

    delta_wl = np.diff(sorted_wls)  # (n_bands - 1,)
    d1 = np.diff(sorted_spectra, axis=1) / delta_wl[np.newaxis, :]  # (n_pixels, n_bands - 1)
    mid_wls = 0.5 * (sorted_wls[:-1] + sorted_wls[1:])  # (n_bands - 1,)
    delta_mid = np.diff(mid_wls)  # (n_bands - 2,)

    d2 = np.diff(d1, axis=1) / delta_mid[np.newaxis, :]

    names: List[str] = []
    meta: List[FeatureMetadata] = []
    for j in range(1, n_bands - 1):
        w_prev, w_curr, w_next = float(sorted_wls[j - 1]), float(sorted_wls[j]), float(sorted_wls[j + 1])
        b_prev, b_curr, b_next = int(order[j - 1]), int(order[j]), int(order[j + 1])
        feat_name = f"d2_{_format_wl_tag(w_curr)}nm"
        # Disambiguate if rounded tags collide
        if feat_name in names:
            feat_name = f"d2_{_format_wl_tag(w_curr)}nm_b{b_curr}"
        names.append(feat_name)
        meta.append(
            FeatureMetadata(
                name=feat_name,
                category="second_derivative",
                unit=resolved_unit,
                source_wavelengths_nm=[w_prev, w_curr, w_next],
                source_band_indices=[b_prev, b_curr, b_next],
                calculation_method=(
                    f"Non-uniform second derivative at {w_curr:.1f}nm "
                    f"using [{w_prev:.1f}, {w_curr:.1f}, {w_next:.1f}] nm"
                ),
                description=(
                    f"Spectral curvature (second derivative) centered near {w_curr:.1f} nm. "
                    f"{rad_info['derivative_note']}"
                ),
                is_available=True,
            )
        )

    return FeatureBlockResult(data=d2, feature_names=names, metadata=meta)


def extract_spectral_features(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]] = None,
    include_summary_stats: bool = True,
    include_first_derivative: bool = True,
    include_second_derivative: bool = False,
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> FeatureBlockResult:
    """Extract combined spectral summary and derivative features for vegetation pixels."""
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels = arr.shape[0]

    blocks: List[FeatureBlockResult] = []
    if include_summary_stats:
        blocks.append(
            compute_spectral_summary_features(
                arr,
                wl_arr,
                radiometric_status=radiometric_status,
                is_normalized=is_normalized,
            )
        )
    if include_first_derivative:
        blocks.append(
            compute_first_derivative_features(
                arr,
                wl_arr,
                radiometric_status=radiometric_status,
                is_normalized=is_normalized,
            )
        )
    if include_second_derivative:
        blocks.append(
            compute_second_derivative_features(
                arr,
                wl_arr,
                radiometric_status=radiometric_status,
                is_normalized=is_normalized,
            )
        )

    if not blocks:
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[],
        )

    data_parts = [b.data for b in blocks if b.data.shape[1] > 0]
    combined_data = np.hstack(data_parts) if data_parts else np.empty((n_pixels, 0), dtype=np.float64)
    combined_names = [n for b in blocks for n in b.feature_names]
    combined_meta = [m for b in blocks for m in b.metadata]
    combined_unavail = [u for b in blocks for u in b.unavailable_features]

    return FeatureBlockResult(
        data=combined_data,
        feature_names=combined_names,
        metadata=combined_meta,
        unavailable_features=combined_unavail,
    )
