"""
Red-Edge Spectral Feature Extraction.

Computes scientifically defensible red-edge features for vegetation pixels:
1. Red-Edge Slope: Linear slope (dR/dλ) across the red-to-NIR transition using
   actual calibrated wavelengths.
2. Red-Edge Inflection Position (REIP): Wavelength of maximum first derivative
   in the red-edge transition, computed ONLY when spectral resolution and
   wavelength coverage genuinely support inflection localization.

SCIENTIFIC INVARIANTS:
    - Never assume uniformly spaced wavelengths.
    - Coarse multispectral sensors (e.g. 7-band cubes with 45-55 nm gaps across
      650-750 nm) cannot resolve the red-edge inflection point; REIP MUST be
      reported as UNAVAILABLE rather than fabricated.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import numpy as np

from src.features.spectral_features import (
    FeatureBlockResult,
    FeatureMetadata,
    _get_sorted_valid_wavelength_order,
    _validate_spectra_and_wavelengths,
    resolve_radiometric_units,
)


def _parabolic_peak_nonuniform(
    x1: float, y1: float,
    x2: float, y2: float,
    x3: float, y3: float,
) -> float:
    """Estimate peak x-position via 3-point Lagrange quadratic interpolation."""
    denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
    if abs(denom) < 1e-12:
        return x2

    # Quadratic coefficients y = a*x^2 + b*x + c
    a = (
        x3 * (y2 - y1)
        + x2 * (y1 - y3)
        + x1 * (y3 - y2)
    ) / denom
    b = (
        (x3 ** 2) * (y1 - y2)
        + (x2 ** 2) * (y3 - y1)
        + (x1 ** 2) * (y2 - y3)
    ) / denom

    # Must be concave down (a < 0) for a valid maximum
    if a >= -1e-15:
        return x2

    x_peak = -b / (2.0 * a)
    if x1 <= x_peak <= x3:
        return float(x_peak)
    return x2


def compute_red_edge_slope(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]],
    window_min_nm: float = 650.0,
    window_max_nm: float = 765.0,
    min_span_nm: float = 25.0,
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> FeatureBlockResult:
    """Compute Red-Edge Slope (ordinary least-squares dS/dλ across red-edge bands).

    Requires at least 2 bands within [window_min_nm, window_max_nm] spanning at least
    min_span_nm, including coverage on both the red/lower edge (<= 705 nm) and upper
    red-edge/NIR shoulder (>= 730 nm).
    """
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels = arr.shape[0]
    rad_info = resolve_radiometric_units(radiometric_status=radiometric_status, is_normalized=is_normalized)
    slope_unit = rad_info["d1_unit"]

    def _unavailable(reason: str, src_wls: List[float], src_idx: List[int]) -> FeatureBlockResult:
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[
                FeatureMetadata(
                    name="red_edge_slope",
                    category="red_edge",
                    unit=slope_unit,
                    source_wavelengths_nm=src_wls,
                    source_band_indices=src_idx,
                    calculation_method=f"OLS slope dS/dλ across bands in [{window_min_nm:.0f}, {window_max_nm:.0f}] nm",
                    is_available=False,
                    unavailability_reason=reason,
                )
            ],
        )

    if wl_arr is None:
        return _unavailable("Wavelength metadata is required for red-edge slope.", [], [])

    order, err = _get_sorted_valid_wavelength_order(wl_arr)
    if order is None:
        return _unavailable(err or "Invalid wavelengths.", wl_arr.tolist(), [])

    sorted_wls = wl_arr[order]
    in_win = np.where((sorted_wls >= window_min_nm) & (sorted_wls <= window_max_nm))[0]
    win_wls = sorted_wls[in_win]
    win_orig_idx = [int(order[i]) for i in in_win]

    if len(win_wls) < 2:
        return _unavailable(
            f"Red-edge slope unavailable: found {len(win_wls)} band(s) in "
            f"[{window_min_nm:.0f}, {window_max_nm:.0f}] nm; at least 2 are required.",
            win_wls.tolist(),
            win_orig_idx,
        )

    span = float(win_wls[-1] - win_wls[0])
    has_lower = bool(np.any(win_wls <= 705.0))
    has_upper = bool(np.any(win_wls >= 730.0))

    if span < min_span_nm or not has_lower or not has_upper:
        return _unavailable(
            f"Red-edge slope unavailable: bands {np.round(win_wls, 1).tolist()} nm do not adequately "
            f"span both the red/lower edge (<=705 nm) and upper red-edge shoulder (>=730 nm) "
            f"with >= {min_span_nm:.0f} nm span.",
            win_wls.tolist(),
            win_orig_idx,
        )

    sub_spectra = np.where(np.isfinite(arr[:, win_orig_idx]), arr[:, win_orig_idx], np.nan)
    slopes = np.full(n_pixels, np.nan, dtype=np.float64)

    if n_pixels > 0:
        all_finite = np.all(np.isfinite(sub_spectra), axis=1)
        if np.any(all_finite):
            x = win_wls
            x_centered = x - np.mean(x)
            denom = float(np.sum(x_centered ** 2))
            if denom > 0.0:
                y = sub_spectra[all_finite]
                y_centered = y - np.mean(y, axis=1, keepdims=True)
                slopes[all_finite] = (y_centered @ x_centered) / denom

        # Handle pixels with partial NaNs if >=2 finite bands still span >= min_span_nm
        partial_rows = np.where(~all_finite & (np.sum(np.isfinite(sub_spectra), axis=1) >= 2))[0]
        for r_idx in partial_rows:
            valid = np.isfinite(sub_spectra[r_idx])
            xv = win_wls[valid]
            if float(xv[-1] - xv[0]) >= min_span_nm and np.any(xv <= 705.0) and np.any(xv >= 730.0):
                yv = sub_spectra[r_idx, valid]
                xc = xv - np.mean(xv)
                den = float(np.sum(xc ** 2))
                if den > 0.0:
                    slopes[r_idx] = float(np.sum(xc * (yv - np.mean(yv))) / den)

    data = slopes.reshape(-1, 1) if n_pixels > 0 else np.empty((0, 1), dtype=np.float64)
    meta = [
        FeatureMetadata(
            name="red_edge_slope",
            category="red_edge",
            unit=slope_unit,
            source_wavelengths_nm=[float(w) for w in win_wls],
            source_band_indices=win_orig_idx,
            calculation_method=(
                f"OLS linear slope across {len(win_wls)} bands "
                f"({win_wls[0]:.1f}–{win_wls[-1]:.1f} nm) using actual wavelengths"
            ),
            description=(
                f"Rate of {rad_info['signal_noun']} change across the red-to-NIR edge. "
                f"{rad_info['derivative_note']}"
            ),
            is_available=True,
        )
    ]

    return FeatureBlockResult(data=data, feature_names=["red_edge_slope"], metadata=meta)


def compute_reip(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]],
    window_min_nm: float = 665.0,
    window_max_nm: float = 765.0,
    min_bands: int = 5,
    max_spacing_nm: float = 20.0,
    required_lower_nm: float = 685.0,
    required_upper_nm: float = 745.0,
) -> FeatureBlockResult:
    """Compute Red-Edge Inflection Position (REIP) in nanometers when defensible.

    REIP corresponds to the wavelength of maximum first derivative dR/dλ within
    the red-edge transition (~680-750 nm). Requires:
      - At least `min_bands` bands inside [window_min_nm, window_max_nm]
      - Coverage from <= `required_lower_nm` to >= `required_upper_nm`
      - Maximum adjacent band spacing inside the window <= `max_spacing_nm`
    """
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels = arr.shape[0]

    def _unavailable(reason: str, src_wls: List[float], src_idx: List[int]) -> FeatureBlockResult:
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[
                FeatureMetadata(
                    name="reip_nm",
                    category="red_edge",
                    unit="nm",
                    source_wavelengths_nm=src_wls,
                    source_band_indices=src_idx,
                    calculation_method=(
                        f"Peak first derivative dR/dλ with 3-point parabolic refinement "
                        f"across [{window_min_nm:.0f}, {window_max_nm:.0f}] nm"
                    ),
                    is_available=False,
                    unavailability_reason=reason,
                )
            ],
        )

    if wl_arr is None:
        return _unavailable("REIP unavailable: wavelength metadata is missing.", [], [])

    order, err = _get_sorted_valid_wavelength_order(wl_arr)
    if order is None:
        return _unavailable(f"REIP unavailable: {err}", wl_arr.tolist(), [])

    sorted_wls = wl_arr[order]
    in_win = np.where((sorted_wls >= window_min_nm) & (sorted_wls <= window_max_nm))[0]
    win_wls = sorted_wls[in_win]
    win_orig_idx = [int(order[i]) for i in in_win]

    if len(win_wls) < min_bands:
        return _unavailable(
            f"REIP unavailable: only {len(win_wls)} band(s) ({np.round(win_wls, 1).tolist()} nm) "
            f"exist in the red-edge region [{window_min_nm:.0f}, {window_max_nm:.0f}] nm; "
            f"at least {min_bands} narrowband channels are required to locate the inflection point.",
            win_wls.tolist(),
            win_orig_idx,
        )

    if float(win_wls[0]) > required_lower_nm or float(win_wls[-1]) < required_upper_nm:
        return _unavailable(
            f"REIP unavailable: red-edge bands ({win_wls[0]:.1f}–{win_wls[-1]:.1f} nm) do not cover "
            f"the required transition span (<={required_lower_nm:.0f} nm to >={required_upper_nm:.0f} nm).",
            win_wls.tolist(),
            win_orig_idx,
        )

    spacings = np.diff(win_wls)
    max_gap = float(np.max(spacings))
    if max_gap > max_spacing_nm:
        return _unavailable(
            f"REIP unavailable: maximum wavelength gap in red-edge window is {max_gap:.1f} nm, "
            f"exceeding the {max_spacing_nm:.1f} nm resolution limit required for defensible inflection detection.",
            win_wls.tolist(),
            win_orig_idx,
        )

    sub_spectra = np.where(np.isfinite(arr[:, win_orig_idx]), arr[:, win_orig_idx], np.nan)
    reip_vals = np.full(n_pixels, np.nan, dtype=np.float64)

    if n_pixels > 0:
        d1 = np.diff(sub_spectra, axis=1) / spacings[np.newaxis, :]
        mid_wls = 0.5 * (win_wls[:-1] + win_wls[1:])
        n_intervals = len(mid_wls)

        valid_pixels = np.all(np.isfinite(d1), axis=1)
        for idx in np.where(valid_pixels)[0]:
            row_d1 = d1[idx]
            peak_i = int(np.argmax(row_d1))
            if row_d1[peak_i] <= 0.0:
                continue

            if 0 < peak_i < n_intervals - 1:
                y1, y2, y3 = float(row_d1[peak_i - 1]), float(row_d1[peak_i]), float(row_d1[peak_i + 1])
                if y1 < y2 and y3 < y2:
                    reip_vals[idx] = _parabolic_peak_nonuniform(
                        float(mid_wls[peak_i - 1]), y1,
                        float(mid_wls[peak_i]), y2,
                        float(mid_wls[peak_i + 1]), y3,
                    )
                else:
                    reip_vals[idx] = float(mid_wls[peak_i])
            else:
                reip_vals[idx] = float(mid_wls[peak_i])

    data = reip_vals.reshape(-1, 1) if n_pixels > 0 else np.empty((0, 1), dtype=np.float64)
    meta = [
        FeatureMetadata(
            name="reip_nm",
            category="red_edge",
            unit="nm",
            source_wavelengths_nm=[float(w) for w in win_wls],
            source_band_indices=win_orig_idx,
            calculation_method=(
                f"Argmax of non-uniform first derivative dR/dλ with 3-point parabolic refinement "
                f"across {len(win_wls)} bands ({win_wls[0]:.1f}–{win_wls[-1]:.1f} nm)"
            ),
            description="Wavelength of maximum red-edge slope (chlorophyll inflection position).",
            is_available=True,
        )
    ]

    return FeatureBlockResult(data=data, feature_names=["reip_nm"], metadata=meta)


def extract_red_edge_features(
    spectra: np.ndarray,
    wavelengths: Optional[Sequence[float]],
    include_slope: bool = True,
    include_reip: bool = True,
    radiometric_status: str = "Unknown",
    is_normalized: bool = False,
) -> FeatureBlockResult:
    """Extract all supported red-edge features for vegetation pixels."""
    arr, wl_arr = _validate_spectra_and_wavelengths(spectra, wavelengths)
    n_pixels = arr.shape[0]

    blocks: List[FeatureBlockResult] = []
    if include_slope:
        blocks.append(
            compute_red_edge_slope(
                arr,
                wl_arr,
                radiometric_status=radiometric_status,
                is_normalized=is_normalized,
            )
        )
    if include_reip:
        blocks.append(compute_reip(arr, wl_arr))

    if not blocks:
        return FeatureBlockResult(
            data=np.empty((n_pixels, 0), dtype=np.float64),
            feature_names=[],
            metadata=[],
            unavailable_features=[],
        )

    data_parts = [b.data for b in blocks if b.data.shape[1] > 0]
    combined_data = np.hstack(data_parts) if data_parts else np.empty((n_pixels, 0), dtype=np.float64)

    return FeatureBlockResult(
        data=combined_data,
        feature_names=[n for b in blocks for n in b.feature_names],
        metadata=[m for b in blocks for m in b.metadata],
        unavailable_features=[u for b in blocks for u in b.unavailable_features],
    )
