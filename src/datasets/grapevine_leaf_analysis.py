"""
Exploratory Candidate Leaf Masking & Leaf-Level Descriptive Spectral Analysis
for the Authenticated 8-Cube Grapevine POC (Task 7E, DOI: 10.57745/WW7TY7).

SCIENTIFIC & INTEGRITY GUARDRAILS:
    - Descriptive & exploratory only: NOT pixel-level ground-truth segmentation,
      NOT disease classification, NOT statistical hypothesis testing, and NOT
      a generalizable cultivar/site biomarker study.
    - Uses existing NDVI / band-selection / morphology utilities cleanly without
      modifying or duplicating core vegetation-index formulas.
    - Processes one cube at a time with verify_and_load_grapevine_reflectance_cube(..., use_memmap=False).
    - Never modifies source .dat / .hdr cubes or input cube arrays; retains all
      204 spectral bands while explicitly flagging detector edges (<406 nm, >=985 nm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import scipy
from scipy import ndimage

from src.data.cube import HyperspectralCube
import src.datasets.grapevine as grapevine_mod
from src.vegetation.indices import IndexStatus, calculate_index_suite, calculate_ndvi
from src.vegetation.masking import refine_mask_morphology
from src.vegetation.wavelength_selection import extract_band_by_wavelength

MASK_LABEL_NAMES: Dict[int, str] = {
    0: "background",
    1: "calibration_puck",
    2: "uncertain",
    3: "candidate_leaf",
    4: "potential_specular_glare",
}


@dataclass(frozen=True)
class GrapevineMaskConfig:
    """Documented, label-independent rules for 5-class exploratory Grapevine masking.

    Thresholds are grounded in Task 7D image-wide observations across all 8 cubes:
    - Tray border pixels consistently satisfy NDVI <= 0.418 and NIR (798.77 nm) <= 0.151.
    - The in-scene Spectralon white puck has neutral reflectance VIS_mean >= 0.55 and NDVI <= 0.081.
    - Detector edges (<406 nm, >=985 nm) exhibit elevated noise, so broadband glare
      detection requires multi-band overshoot across calibrated interior wavelengths [410, 985) nm.
    """

    target_blue_nm: float = 450.0
    target_green_nm: float = 550.0
    target_red_nm: float = 665.0
    target_nir_nm: float = 800.0
    wavelength_tolerance_nm: float = 20.0

    # Calibration puck separation
    puck_vis_mean_min: float = 0.50
    puck_ndvi_max: float = 0.20
    puck_dilation_radius: int = 2
    puck_holder_vis_max: float = 0.08
    puck_holder_dilation_radius: int = 4
    min_puck_component_pixels: int = 100

    # Leaf vs background separation (v2: background_nir_max raised 0.16 -> 0.27 after
    # Task 7E v1 visual QC showed bottom-tray halogen gradient reaches NIR 0.236-0.266)
    leaf_ndvi_min: float = 0.45
    leaf_nir_min: float = 0.18
    background_ndvi_max: float = 0.42
    background_nir_max: float = 0.27
    background_vis_max: float = 0.35

    # Spatial morphology refinement on candidate leaf
    apply_morphology: bool = True
    opening_radius: int = 1
    closing_radius: int = 1
    min_leaf_component_pixels: int = 100

    # Specular glare indicator over interior calibrated wavelengths
    glare_interior_min_nm: float = 410.0
    glare_interior_max_nm: float = 985.0
    glare_min_gt_one_bands: int = 3
    glare_broadband_vis_min: float = 0.35
    glare_broadband_nir_min: float = 0.90

    # Low-SNR edge band flagging (preserved, never dropped)
    low_snr_blue_edge_nm: float = 406.0
    low_snr_nir_edge_nm: float = 985.0


@dataclass
class CandidateMaskResult:
    """Complete mutually-exclusive 5-class mask partition for a single cube."""

    label_map: np.ndarray  # uint8 (H, W) with values in {0, 1, 2, 3, 4}
    candidate_leaf: np.ndarray  # Non-glare candidate leaf (label 3)
    potential_specular_glare: np.ndarray  # Specular glare on candidate leaf (label 4)
    candidate_leaf_total: np.ndarray  # Union of labels {3, 4}
    calibration_puck: np.ndarray  # Label 1
    uncertain: np.ndarray  # Label 2
    background: np.ndarray  # Label 0
    rgb_bands_nm: Tuple[float, float, float]
    ndvi_map: np.ndarray
    selected_wavelengths: Dict[str, float] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    def verify_exclusivity_and_coverage(self) -> None:
        """Assert every pixel belongs to strictly one of the 5 mask classes."""
        masks = (
            self.background,
            self.calibration_puck,
            self.uncertain,
            self.candidate_leaf,
            self.potential_specular_glare,
        )
        sum_map = np.zeros(self.label_map.shape, dtype=np.int32)
        for m in masks:
            sum_map += m.astype(np.int32)
        if not np.all(sum_map == 1):
            raise AssertionError("Candidate mask categories are not mutually exclusive and exhaustive.")


def build_grapevine_candidate_leaf_mask(
    cube: HyperspectralCube,
    config: Optional[GrapevineMaskConfig] = None,
) -> CandidateMaskResult:
    """Build an exploratory 5-category mask (background, puck, uncertain, leaf, glare).

    Never modifies ``cube.cube`` and never uses biological symptom labels.
    """
    cfg = config or GrapevineMaskConfig()
    h, w, _ = cube.shape
    total_pixels = h * w

    sel_b, blue_band = extract_band_by_wavelength(
        cube, cfg.target_blue_nm, role="BLUE", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_g, green_band = extract_band_by_wavelength(
        cube, cfg.target_green_nm, role="GREEN", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_r, red_band = extract_band_by_wavelength(
        cube, cfg.target_red_nm, role="RED", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_n, nir_band = extract_band_by_wavelength(
        cube, cfg.target_nir_nm, role="NIR", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    for sel in (sel_b, sel_g, sel_r, sel_n):
        if not sel.is_available:
            raise ValueError(f"Required band missing for masking: {sel.reason}")

    assert blue_band is not None and green_band is not None and red_band is not None and nir_band is not None
    ndvi_res = calculate_ndvi(cube, tolerance_nm=cfg.wavelength_tolerance_nm)
    if not ndvi_res.is_available or ndvi_res.index_map is None:
        raise ValueError(f"NDVI unavailable for masking: {ndvi_res.unavailability_reason}")
    ndvi_map = ndvi_res.index_map

    arr = cube.cube
    b64 = blue_band.astype(np.float64)
    g64 = green_band.astype(np.float64)
    r64 = red_band.astype(np.float64)
    n64 = nir_band.astype(np.float64)
    vis_mean = (b64 + g64 + r64) / 3.0
    finite_core = np.isfinite(vis_mean) & np.isfinite(n64) & np.isfinite(ndvi_map)

    # 1. Calibration puck detection (position-independent neutral bright reflector)
    puck_seed = finite_core & (vis_mean >= cfg.puck_vis_mean_min) & (ndvi_map < cfg.puck_ndvi_max)
    min_puck_px = min(cfg.min_puck_component_pixels, max(1, total_pixels // 500))
    if np.any(puck_seed):
        puck_core = refine_mask_morphology(
            puck_seed,
            apply_opening=False,
            apply_closing=True,
            closing_radius=1,
            min_component_size=min_puck_px,
        )
    else:
        puck_core = puck_seed

    if np.any(puck_core):
        puck_edge = ndimage.binary_dilation(
            puck_core, iterations=cfg.puck_dilation_radius
        ) & finite_core & (ndvi_map < 0.35)
        puck_holder = ndimage.binary_dilation(
            puck_core, iterations=cfg.puck_holder_dilation_radius
        ) & finite_core & (vis_mean < cfg.puck_holder_vis_max) & (ndvi_map < 0.45)
        calibration_puck = puck_core | puck_edge | puck_holder
    else:
        calibration_puck = np.zeros((h, w), dtype=bool)

    # 2. Candidate leaf detection (using tray-calibrated NDVI & NIR separation)
    leaf_spectral = (
        finite_core
        & (~calibration_puck)
        & (ndvi_map >= cfg.leaf_ndvi_min)
        & (n64 >= cfg.leaf_nir_min)
    )
    min_leaf_px = min(cfg.min_leaf_component_pixels, max(1, total_pixels // 250))
    if cfg.apply_morphology and np.any(leaf_spectral):
        candidate_leaf_total = refine_mask_morphology(
            leaf_spectral,
            apply_opening=(min(h, w) >= 16 and cfg.opening_radius > 0),
            opening_radius=cfg.opening_radius,
            apply_closing=(cfg.closing_radius > 0),
            closing_radius=cfg.closing_radius,
            min_component_size=min_leaf_px,
        )
        # Ensure morphology never bleeds into calibration_puck or reintroduces non-finite pixels
        candidate_leaf_total = candidate_leaf_total & finite_core & (~calibration_puck)
    else:
        candidate_leaf_total = leaf_spectral

    # 3. Specular glare within candidate_leaf_total (never equates single edge-band >1.0 with glare)
    wls = np.asarray(cube.wavelengths, dtype=np.float64) if cube.wavelengths is not None else np.array([])
    interior_mask = (wls >= cfg.glare_interior_min_nm) & (wls < cfg.glare_interior_max_nm)
    if np.count_nonzero(interior_mask) >= cfg.glare_min_gt_one_bands:
        int_arr = arr[:, :, interior_mask]
        int_gt1_count = np.sum(np.isfinite(int_arr) & (int_arr > 1.0), axis=2)
        multi_band_glare = int_gt1_count >= cfg.glare_min_gt_one_bands
    elif cube.bands >= 1:
        # Fallback for tiny synthetic cubes with narrow band counts
        finite_arr = np.isfinite(arr) & (arr > 1.0)
        multi_band_glare = np.sum(finite_arr, axis=2) >= min(cfg.glare_min_gt_one_bands, max(1, cube.bands // 2))
    else:
        multi_band_glare = np.zeros((h, w), dtype=bool)

    broadband_glare = finite_core & (vis_mean >= cfg.glare_broadband_vis_min) & (n64 >= cfg.glare_broadband_nir_min)
    potential_specular_glare = candidate_leaf_total & (multi_band_glare | broadband_glare)
    candidate_leaf = candidate_leaf_total & (~potential_specular_glare)

    # 4. Background vs uncertain over remaining pixels
    remaining = ~(calibration_puck | candidate_leaf_total)
    background = (
        remaining
        & finite_core
        & (ndvi_map < cfg.background_ndvi_max)
        & (n64 < cfg.background_nir_max)
        & (vis_mean < cfg.background_vis_max)
    )
    uncertain = remaining & (~background)

    label_map = np.zeros((h, w), dtype=np.uint8)
    label_map[background] = 0
    label_map[calibration_puck] = 1
    label_map[uncertain] = 2
    label_map[candidate_leaf] = 3
    label_map[potential_specular_glare] = 4

    # Connected component stats on candidate_leaf_total (4-connected)
    labeled_leaf, n_leaf_comp = ndimage.label(candidate_leaf_total)
    if n_leaf_comp > 0:
        comp_sizes = np.bincount(labeled_leaf.ravel())[1:]
        largest_comp_px = int(np.max(comp_sizes))
        largest_comp_pct_of_leaf = float(largest_comp_px / int(candidate_leaf_total.sum()) * 100.0)
    else:
        largest_comp_px = 0
        largest_comp_pct_of_leaf = 0.0

    leaf_total_cnt = int(candidate_leaf_total.sum())
    leaf_non_glare_cnt = int(candidate_leaf.sum())
    glare_cnt = int(potential_specular_glare.sum())
    puck_cnt = int(calibration_puck.sum())
    bg_cnt = int(background.sum())
    unc_cnt = int(uncertain.sum())

    stats = {
        "total_pixels": total_pixels,
        "candidate_leaf_total_pixels": leaf_total_cnt,
        "candidate_leaf_total_pct": float(leaf_total_cnt / total_pixels * 100.0) if total_pixels else 0.0,
        "candidate_leaf_non_glare_pixels": leaf_non_glare_cnt,
        "candidate_leaf_non_glare_pct": float(leaf_non_glare_cnt / total_pixels * 100.0) if total_pixels else 0.0,
        "potential_specular_glare_pixels": glare_cnt,
        "potential_specular_glare_pct_of_image": float(glare_cnt / total_pixels * 100.0) if total_pixels else 0.0,
        "glare_pct_within_candidate_leaf": float(glare_cnt / leaf_total_cnt * 100.0) if leaf_total_cnt else 0.0,
        "calibration_puck_pixels": puck_cnt,
        "calibration_puck_pct": float(puck_cnt / total_pixels * 100.0) if total_pixels else 0.0,
        "background_pixels": bg_cnt,
        "background_pct": float(bg_cnt / total_pixels * 100.0) if total_pixels else 0.0,
        "uncertain_pixels": unc_cnt,
        "uncertain_pct": float(unc_cnt / total_pixels * 100.0) if total_pixels else 0.0,
        "leaf_connected_components_4conn": int(n_leaf_comp),
        "largest_leaf_component_pixels": largest_comp_px,
        "largest_leaf_component_pct_of_leaf": largest_comp_pct_of_leaf,
    }

    res = CandidateMaskResult(
        label_map=label_map,
        candidate_leaf=candidate_leaf,
        potential_specular_glare=potential_specular_glare,
        candidate_leaf_total=candidate_leaf_total,
        calibration_puck=calibration_puck,
        uncertain=uncertain,
        background=background,
        rgb_bands_nm=(
            float(sel_r.selected_wavelength),
            float(sel_g.selected_wavelength),
            float(sel_b.selected_wavelength),
        ),
        ndvi_map=ndvi_map,
        selected_wavelengths={
            "BLUE_nm": float(sel_b.selected_wavelength),
            "GREEN_nm": float(sel_g.selected_wavelength),
            "RED_nm": float(sel_r.selected_wavelength),
            "NIR_nm": float(sel_n.selected_wavelength),
        },
        stats=stats,
    )
    res.verify_exclusivity_and_coverage()
    return res


def compute_masked_spectral_statistics(
    cube: HyperspectralCube,
    mask: np.ndarray,
    config: Optional[GrapevineMaskConfig] = None,
) -> pd.DataFrame:
    """Compute per-band descriptive statistics strictly over pixels where ``mask`` is True.

    Retains all spectral bands and flags low-SNR detector edge bands cleanly.
    """
    cfg = config or GrapevineMaskConfig()
    if mask.shape != (cube.height, cube.width):
        raise ValueError(f"Mask shape {mask.shape} != cube spatial shape {(cube.height, cube.width)}.")
    if cube.wavelengths is None or len(cube.wavelengths) != cube.bands:
        raise ValueError("Cube must carry a complete wavelength array matching band count.")

    wls = np.asarray(cube.wavelengths, dtype=np.float64)
    rows_idx, cols_idx = np.where(mask)
    spectra = cube.cube[rows_idx, cols_idx, :]  # (N_masked, bands)

    out_rows: List[Dict[str, Any]] = []
    for b_idx in range(cube.bands):
        wl = float(wls[b_idx])
        is_blue_edge = wl < cfg.low_snr_blue_edge_nm
        is_nir_edge = wl >= cfg.low_snr_nir_edge_nm
        col_vals = spectra[:, b_idx]
        finite_vals = col_vals[np.isfinite(col_vals)].astype(np.float64, copy=False)
        n_valid = int(finite_vals.size)

        if n_valid > 0:
            p05, p25, p50, p75, p95 = (
                float(x) for x in np.percentile(finite_vals, (5.0, 25.0, 50.0, 75.0, 95.0))
            )
            b_mean = float(np.mean(finite_vals))
            b_std = float(np.std(finite_vals))
        else:
            p05 = p25 = p50 = p75 = p95 = b_mean = b_std = float("nan")

        out_rows.append(
            {
                "band_index": b_idx,
                "wavelength_nm": wl,
                "is_flagged_edge_band": bool(is_blue_edge or is_nir_edge),
                "edge_flag_reason": (
                    "blue_edge_lt_406nm" if is_blue_edge else ("nir_edge_ge_985nm" if is_nir_edge else "")
                ),
                "valid_pixel_count": n_valid,
                "mean": b_mean,
                "median": p50,
                "std": b_std,
                "p05": p05,
                "p25": p25,
                "p75": p75,
                "p95": p95,
            }
        )

    return pd.DataFrame(out_rows)


def compute_masked_index_statistics(
    cube: HyperspectralCube,
    candidate_leaf_total: np.ndarray,
    candidate_leaf_no_glare: np.ndarray,
    image_id: str,
    tolerance_nm: float = 20.0,
) -> List[Dict[str, Any]]:
    """Compute existing vegetation indices restricted separately to all candidate leaf and glare-excluded leaf."""
    suite = calculate_index_suite(cube, tolerance_nm=tolerance_nm)
    subsets = (
        ("candidate_leaf_all", candidate_leaf_total),
        ("candidate_leaf_excluding_glare_exploratory", candidate_leaf_no_glare),
    )
    rows: List[Dict[str, Any]] = []

    for subset_name, mask in subsets:
        mask_total = int(np.count_nonzero(mask))
        for idx_name, res in suite.items():
            roles = list(res.band_selections.keys())
            sel_indices = "|".join(str(res.band_selections[r].band_index) for r in roles)
            sel_wls = "|".join(
                str(round(float(res.band_selections[r].selected_wavelength), 2))
                if res.band_selections[r].selected_wavelength is not None
                else "None"
                for r in roles
            )

            stats = res.get_statistics_for_mask(mask) if res.is_available else None
            valid_cnt = int(stats.valid_pixel_count) if stats is not None else 0
            finite_pct = float(valid_cnt / mask_total * 100.0) if (mask_total > 0 and res.is_available) else 0.0

            rows.append(
                {
                    "image_id": image_id,
                    "pixel_subset": subset_name,
                    "index": idx_name,
                    "formula": res.formula,
                    "status": res.status.value,
                    "selected_band_indices": sel_indices,
                    "selected_wavelengths_nm": sel_wls,
                    "tolerance_nm": tolerance_nm,
                    "unavailability_reason": res.unavailability_reason,
                    "mask_pixel_count": mask_total,
                    "valid_candidate_leaf_count": valid_cnt,
                    "finite_pct": finite_pct,
                    "min": stats.min_val if stats else float("nan"),
                    "p05": stats.p05_val if stats else float("nan"),
                    "p25": stats.p25_val if stats else float("nan"),
                    "median": stats.median_val if stats else float("nan"),
                    "mean": stats.mean_val if stats else float("nan"),
                    "std": stats.std_val if stats else float("nan"),
                    "p75": stats.p75_val if stats else float("nan"),
                    "p95": stats.p95_val if stats else float("nan"),
                    "max": stats.max_val if stats else float("nan"),
                }
            )

    return rows


def _make_rgb_composite(cube: HyperspectralCube, config: GrapevineMaskConfig) -> np.ndarray:
    """Build display-only stretched visible composite (663.81, 548.55, 449.35 nm)."""
    _, red = extract_band_by_wavelength(cube, config.target_red_nm, tolerance_nm=config.wavelength_tolerance_nm)
    _, green = extract_band_by_wavelength(cube, config.target_green_nm, tolerance_nm=config.wavelength_tolerance_nm)
    _, blue = extract_band_by_wavelength(cube, config.target_blue_nm, tolerance_nm=config.wavelength_tolerance_nm)
    assert red is not None and green is not None and blue is not None
    rgb = np.stack([red, green, blue], axis=2).astype(np.float32)
    # Mild display stretch anchored at 0.0..0.45 so leaves and puck both stay visible
    return np.clip(rgb / 0.45, 0.0, 1.0)


def _save_per_cube_6panel_figure(
    rgb: np.ndarray,
    mask_res: CandidateMaskResult,
    entry: grapevine_mod.GrapevineAcquisitionSpec,
    out_path: Path,
) -> Path:
    """Save 6-panel visual validation figure for one cube."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=150)

    # 1. RGB composite
    axes[0, 0].imshow(rgb, origin="upper")
    axes[0, 0].set_title(
        f"1. Visible Composite\n({mask_res.rgb_bands_nm[0]:.1f}/{mask_res.rgb_bands_nm[1]:.1f}/{mask_res.rgb_bands_nm[2]:.1f} nm)",
        fontsize=9,
    )

    # 2. NDVI image
    im_ndvi = axes[0, 1].imshow(mask_res.ndvi_map, cmap="RdYlGn", vmin=-0.1, vmax=0.95, origin="upper")
    axes[0, 1].set_title("2. NDVI Map", fontsize=9)
    fig.colorbar(im_ndvi, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # 3. Candidate leaf overlay (all candidate leaf = non-glare + glare)
    ov_leaf = rgb.copy()
    ov_leaf[mask_res.candidate_leaf_total] = ov_leaf[mask_res.candidate_leaf_total] * 0.45 + np.array([0.0, 0.85, 0.25]) * 0.55
    axes[0, 2].imshow(ov_leaf, origin="upper")
    axes[0, 2].set_title(
        f"3. Candidate Leaf Overlay\n({mask_res.stats['candidate_leaf_total_pixels']:,} px, {mask_res.stats['candidate_leaf_total_pct']:.2f}%)",
        fontsize=9,
    )

    # 4. Calibration puck overlay
    ov_puck = rgb.copy()
    ov_puck[mask_res.calibration_puck] = np.array([0.0, 0.90, 1.0])
    axes[1, 0].imshow(ov_puck, origin="upper")
    axes[1, 0].set_title(
        f"4. Calibration Puck Overlay\n({mask_res.stats['calibration_puck_pixels']:,} px, {mask_res.stats['calibration_puck_pct']:.2f}%)",
        fontsize=9,
    )

    # 5. Background & uncertain overlay
    ov_bgu = np.zeros((*mask_res.label_map.shape, 3), dtype=np.float32)
    ov_bgu[mask_res.background] = [0.18, 0.22, 0.30]
    ov_bgu[mask_res.uncertain] = [1.0, 0.78, 0.0]
    ov_bgu[mask_res.candidate_leaf_total] = [0.10, 0.45, 0.18]
    ov_bgu[mask_res.calibration_puck] = [0.75, 0.85, 0.95]
    axes[1, 1].imshow(ov_bgu, origin="upper")
    axes[1, 1].set_title(
        f"5. Background (slate) & Uncertain (gold)\nUncertain: {mask_res.stats['uncertain_pixels']:,} px ({mask_res.stats['uncertain_pct']:.2f}%)",
        fontsize=9,
    )

    # 6. Potential specular glare overlay
    ov_glare = rgb.copy()
    ov_glare[mask_res.candidate_leaf] = ov_glare[mask_res.candidate_leaf] * 0.60 + np.array([0.0, 0.55, 0.20]) * 0.40
    ov_glare[mask_res.potential_specular_glare] = np.array([1.0, 0.08, 0.58])
    axes[1, 2].imshow(ov_glare, origin="upper")
    axes[1, 2].set_title(
        f"6. Potential Specular Glare (magenta)\n{mask_res.stats['potential_specular_glare_pixels']:,} px ({mask_res.stats['glare_pct_within_candidate_leaf']:.2f}% of leaf)",
        fontsize=9,
    )

    for ax in axes.ravel():
        ax.set_xticks([0, 255, 511])
        ax.set_yticks([0, 255, 511])

    fig.suptitle(
        f"Task 7E Mask Validation — {entry.image_id} ({entry.plot_location} | {entry.variety} | {entry.symptom})",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_8cube_mask_comparison(
    label_items: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray, Dict[str, Any]]],
    out_path: Path,
) -> Path:
    """Save 8-sample 5-category segmentation comparison figure."""
    palette = np.array(
        [
            [0.16, 0.19, 0.25],  # 0: background
            [0.00, 0.85, 0.95],  # 1: calibration_puck
            [1.00, 0.78, 0.00],  # 2: uncertain
            [0.18, 0.70, 0.30],  # 3: candidate_leaf
            [0.95, 0.12, 0.55],  # 4: potential_specular_glare
        ],
        dtype=np.float32,
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=150)
    for idx, ax in enumerate(axes.ravel()):
        if idx < len(label_items):
            entry, lmap, st = label_items[idx]
            ax.imshow(palette[lmap], origin="upper")
            ax.set_title(
                f"{entry.image_id}: {entry.variety} ({entry.symptom})\n"
                f"Leaf={st['candidate_leaf_total_pct']:.1f}%, Glare={st['glare_pct_within_candidate_leaf']:.1f}%, Unc={st['uncertain_pct']:.1f}%",
                fontsize=8.5,
            )
            ax.set_xticks([0, 255, 511])
            ax.set_yticks([0, 255, 511])
        else:
            ax.axis("off")

    legend_handles = [
        Patch(facecolor=palette[0], label="background"),
        Patch(facecolor=palette[1], label="calibration_puck"),
        Patch(facecolor=palette[2], label="uncertain"),
        Patch(facecolor=palette[3], label="candidate_leaf (non-glare)"),
        Patch(facecolor=palette[4], label="potential_specular_glare"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=9)
    fig.suptitle("Task 7E — 8-Sample Exploratory 5-Class Mask Comparison", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_leaf_spectral_figures(
    leaf_spectral_by_sample: List[
        Tuple[
            grapevine_mod.GrapevineAcquisitionSpec,
            pd.DataFrame,  # candidate_leaf_all
            pd.DataFrame,  # candidate_leaf_no_glare
            pd.DataFrame,  # full_scene
        ]
    ],
    fig_dir: Path,
    cfg: GrapevineMaskConfig,
) -> Dict[str, str]:
    """Create all Section 6 leaf-level & glare comparison visualizations."""
    colors = ["#c0392b", "#27ae60", "#2980b9", "#8e44ad", "#16a085", "#d35400", "#e74c3c", "#2ecc71"]
    styles = {"flavescence dorée": ("-", 2.0), "healthy": ("--", 2.0), "water stress": (":", 2.2)}

    def _shade_edge_bands(ax: Any) -> None:
        ax.axvspan(395.0, cfg.low_snr_blue_edge_nm, color="gray", alpha=0.16)
        ax.axvspan(cfg.low_snr_nir_edge_nm, 1006.0, color="gray", alpha=0.16)

    # A & B. All-sample leaf mean & median spectra
    out_paths: Dict[str, str] = {}
    for stat_col, fname, title in (
        ("mean", "01_leaf_mean_spectra_all_samples.png", "Candidate Leaf — Mean Reflectance Spectra vs. Actual Wavelength"),
        ("median", "02_leaf_median_spectra_all_samples.png", "Candidate Leaf — Median Reflectance Spectra vs. Actual Wavelength"),
    ):
        fig, ax = plt.subplots(figsize=(11.5, 6), dpi=150)
        _shade_edge_bands(ax)
        for idx, (entry, df_all, _, _) in enumerate(leaf_spectral_by_sample):
            ls, lw = styles.get(entry.symptom, ("-", 1.6))
            ax.plot(
                df_all["wavelength_nm"],
                df_all[stat_col],
                linestyle=ls,
                linewidth=lw,
                color=colors[idx % len(colors)],
                label=f"{entry.image_id} ({entry.plot_location} | {entry.variety} | {entry.symptom})",
            )
        ax.set_xlabel("Actual Specim IQ Wavelength (nm)  [Shaded: flagged edge regions <406 & >=985 nm]")
        ax.set_ylabel(f"Candidate-Leaf {stat_col.capitalize()} Reflectance")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        p = fig_dir / fname
        fig.tight_layout()
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        out_paths[fname] = str(p)

    # C. Per-sample leaf mean with 25th-75th IQR
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150, sharex=True, sharey=True)
    for ax, (entry, df_all, _, _) in zip(axes.ravel(), leaf_spectral_by_sample):
        _shade_edge_bands(ax)
        wls = df_all["wavelength_nm"]
        ax.fill_between(wls, df_all["p25"], df_all["p75"], color="#27ae60", alpha=0.25, label="Leaf 25th–75th IQR")
        ax.plot(wls, df_all["mean"], color="#145a32", linewidth=1.6, label="Leaf Mean")
        ax.plot(wls, df_all["median"], color="#e67e22", linestyle="--", linewidth=1.2, label="Leaf Median")
        ax.set_title(f"{entry.image_id}: {entry.variety} ({entry.symptom})\n{entry.plot_location}", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.supxlabel("Actual Specim IQ Wavelength (nm)  [Shaded: flagged detector edges]")
    fig.supylabel("Reflectance")
    fig.suptitle("Candidate Leaf Mean Spectra with 25th–75th Percentile IQR", fontsize=12)
    p = fig_dir / "03_leaf_mean_iqr_grid.png"
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    out_paths[p.name] = str(p)

    # D. With glare vs excluding glare mean spectra
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150, sharex=True, sharey=True)
    for ax, (entry, df_all, df_noglare, _) in zip(axes.ravel(), leaf_spectral_by_sample):
        _shade_edge_bands(ax)
        wls = df_all["wavelength_nm"]
        ax.plot(wls, df_all["mean"], color="#c0392b", linewidth=1.6, label="All Candidate Leaf")
        ax.plot(wls, df_noglare["mean"], color="#2980b9", linestyle="--", linewidth=1.5, label="Excl. Potential Glare")
        ax.set_title(f"{entry.image_id}: {entry.variety} ({entry.symptom})", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.supxlabel("Actual Specim IQ Wavelength (nm)")
    fig.supylabel("Mean Reflectance")
    fig.suptitle("Candidate Leaf Mean Spectra — With vs. Without Potential Specular Glare", fontsize=12)
    p = fig_dir / "04_leaf_glare_vs_noglare_grid.png"
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    out_paths[p.name] = str(p)

    # E. Full-scene vs candidate-leaf mean spectrum comparison
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150, sharex=True, sharey=True)
    for ax, (entry, df_all, _, df_full) in zip(axes.ravel(), leaf_spectral_by_sample):
        _shade_edge_bands(ax)
        wls = df_all["wavelength_nm"]
        ax.plot(wls, df_full["mean"], color="#7f8c8d", linestyle=":", linewidth=1.6, label="Full Scene (Tray+Puck+Leaf)")
        ax.plot(wls, df_all["mean"], color="#1e8449", linewidth=1.7, label="Candidate Leaf Only")
        ax.set_title(f"{entry.image_id}: {entry.variety} ({entry.symptom})", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.supxlabel("Actual Specim IQ Wavelength (nm)")
    fig.supylabel("Mean Reflectance")
    fig.suptitle("Full-Scene vs. Candidate-Leaf Mean Spectrum Comparison", fontsize=12)
    p = fig_dir / "05_full_scene_vs_leaf_mean_grid.png"
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    out_paths[p.name] = str(p)

    return out_paths


def run_grapevine_poc_leaf_analysis(
    data_root: str | Path,
    output_dir: str | Path,
    config: Optional[GrapevineMaskConfig] = None,
    save_masks: bool = True,
) -> Dict[str, Any]:
    """Sequentially load, mask, visually validate, and analyze all 8 Grapevine POC cubes."""
    cfg = config or GrapevineMaskConfig()
    data_root_p = Path(data_root)
    out_dir_p = Path(output_dir)
    fig_dir = out_dir_p / "figures"
    panels_dir = fig_dir / "per_sample_panels"
    masks_dir = out_dir_p / "masks"
    fig_dir.mkdir(parents=True, exist_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)
    if save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)

    mask_summary_rows: List[Dict[str, Any]] = []
    glare_rows: List[Dict[str, Any]] = []
    leaf_spectral_dfs: List[pd.DataFrame] = []
    index_rows: List[Dict[str, Any]] = []
    label_items: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray, Dict[str, Any]]] = []
    leaf_spectral_plot_data: List[
        Tuple[grapevine_mod.GrapevineAcquisitionSpec, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = []
    panel_paths: Dict[str, str] = {}

    for entry in grapevine_mod.GRAPEVINE_POC_SAMPLE_MANIFEST:
        dat_path = data_root_p / entry.directory_name / entry.relative_directory / entry.dat_filename
        hdr_path = data_root_p / entry.directory_name / entry.relative_directory / entry.hdr_filename

        cube = grapevine_mod.verify_and_load_grapevine_reflectance_cube(
            dat_path,
            hdr_path=hdr_path,
            use_memmap=False,
            dat_file_id=entry.dat_file_id,
            hdr_file_id=entry.hdr_file_id,
            dataset_root=data_root_p,
        )

        # Snapshot array bytes/hash check to guarantee zero array mutation
        raw_checksum_before = cube.cube.tobytes()

        mask_res = build_grapevine_candidate_leaf_mask(cube, config=cfg)
        full_mask = np.ones((cube.height, cube.width), dtype=bool)

        df_leaf_all = compute_masked_spectral_statistics(cube, mask_res.candidate_leaf_total, config=cfg)
        df_leaf_all.insert(0, "pixel_subset", "candidate_leaf_all")
        df_leaf_all.insert(0, "image_id", entry.image_id)

        df_leaf_noglare = compute_masked_spectral_statistics(cube, mask_res.candidate_leaf, config=cfg)
        df_leaf_noglare.insert(0, "pixel_subset", "candidate_leaf_excluding_glare_exploratory")
        df_leaf_noglare.insert(0, "image_id", entry.image_id)

        df_full = compute_masked_spectral_statistics(cube, full_mask, config=cfg)
        df_full.insert(0, "pixel_subset", "full_scene")
        df_full.insert(0, "image_id", entry.image_id)

        leaf_spectral_dfs.extend([df_leaf_all, df_leaf_noglare, df_full])

        if np.any(mask_res.potential_specular_glare):
            df_glare_spec = compute_masked_spectral_statistics(
                cube, mask_res.potential_specular_glare, config=cfg
            )
            df_glare_spec.insert(0, "pixel_subset", "potential_specular_glare")
            df_glare_spec.insert(0, "image_id", entry.image_id)
            leaf_spectral_dfs.append(df_glare_spec)
            glare_interior = df_glare_spec[~df_glare_spec["is_flagged_edge_band"]]
            glare_nir_peak = float(df_glare_spec["mean"].max())
            glare_vis_mean = float(
                df_glare_spec[
                    (df_glare_spec["wavelength_nm"] >= 450.0) & (df_glare_spec["wavelength_nm"] <= 680.0)
                ]["mean"].mean()
            )
            glare_int_mean = float(glare_interior["mean"].mean())
        else:
            glare_nir_peak = float("nan")
            glare_vis_mean = float("nan")
            glare_int_mean = float("nan")

        # Mean NIR difference with vs without glare across 740-985nm
        nir_mask = (df_leaf_all["wavelength_nm"] >= 740.0) & (df_leaf_all["wavelength_nm"] < 985.0)
        mean_nir_all = float(df_leaf_all.loc[nir_mask, "mean"].mean())
        mean_nir_noglare = float(df_leaf_noglare.loc[nir_mask, "mean"].mean())

        glare_rows.append(
            {
                "image_id": entry.image_id,
                "directory_name": entry.directory_name,
                "variety": entry.variety,
                "plot_location": entry.plot_location,
                "symptom": entry.symptom,
                "candidate_leaf_total_pixels": mask_res.stats["candidate_leaf_total_pixels"],
                "potential_specular_glare_pixels": mask_res.stats["potential_specular_glare_pixels"],
                "glare_pct_within_candidate_leaf": mask_res.stats["glare_pct_within_candidate_leaf"],
                "glare_mean_vis_450_680": glare_vis_mean,
                "glare_mean_interior_406_985": glare_int_mean,
                "glare_peak_band_mean": glare_nir_peak,
                "leaf_nir_mean_all": mean_nir_all,
                "leaf_nir_mean_excl_glare": mean_nir_noglare,
                "leaf_nir_mean_shift_due_to_glare": mean_nir_all - mean_nir_noglare,
            }
        )

        # Vegetation indices on both leaf subsets
        idx_rows = compute_masked_index_statistics(
            cube,
            candidate_leaf_total=mask_res.candidate_leaf_total,
            candidate_leaf_no_glare=mask_res.candidate_leaf,
            image_id=entry.image_id,
            tolerance_nm=cfg.wavelength_tolerance_nm,
        )
        index_rows.extend(idx_rows)

        # Save per-sample 6-panel visual validation
        rgb = _make_rgb_composite(cube, cfg)
        panel_p = _save_per_cube_6panel_figure(
            rgb,
            mask_res,
            entry,
            panels_dir / f"{entry.image_id}_{entry.directory_name}_6panel.png",
        )
        panel_paths[entry.image_id] = str(panel_p)

        if save_masks:
            np.savez_compressed(
                masks_dir / f"{entry.directory_name}_{entry.image_id}_mask.npz",
                label_map=mask_res.label_map,
            )

        mask_row = {
            "image_id": entry.image_id,
            "directory_name": entry.directory_name,
            "variety": entry.variety,
            "plot_location": entry.plot_location,
            "symptom": entry.symptom,
            "dualex_chl": entry.dualex_chl,
            "dualex_flav": entry.dualex_flav,
            "dualex_nbi": entry.dualex_nbi,
            **mask_res.stats,
        }
        mask_summary_rows.append(mask_row)
        label_items.append((entry, mask_res.label_map, mask_res.stats))
        leaf_spectral_plot_data.append((entry, df_leaf_all, df_leaf_noglare, df_full))

        if cube.cube.tobytes() != raw_checksum_before:
            raise RuntimeError(f"Input array mutation detected during Task 7E analysis for {entry.image_id}.")

        del cube
        gc.collect()

    mask_summary_df = pd.DataFrame(mask_summary_rows)
    glare_df = pd.DataFrame(glare_rows)
    all_spectral_df = pd.concat(leaf_spectral_dfs, ignore_index=True)
    all_indices_df = pd.DataFrame(index_rows)

    mask_csv = out_dir_p / "candidate_mask_summary.csv"
    spectral_csv = out_dir_p / "per_sample_leaf_spectral_statistics.csv"
    index_csv = out_dir_p / "per_sample_leaf_index_statistics.csv"
    glare_csv = out_dir_p / "glare_assessment.csv"

    mask_summary_df.to_csv(mask_csv, index=False)
    all_spectral_df.to_csv(spectral_csv, index=False)
    all_indices_df.to_csv(index_csv, index=False)
    glare_df.to_csv(glare_csv, index=False)

    comp_fig = _plot_8cube_mask_comparison(label_items, fig_dir / "00_eight_sample_mask_comparison.png")
    spec_figs = _plot_leaf_spectral_figures(leaf_spectral_plot_data, fig_dir, cfg)

    metadata = {
        "analysis_date_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset_doi": grapevine_mod.GRAPEVINE_DATASET_DOI,
        "analysis_module": "src/datasets/grapevine_leaf_analysis.py",
        "mask_labels": MASK_LABEL_NAMES,
        "mask_config": {
            "puck_vis_mean_min": cfg.puck_vis_mean_min,
            "puck_ndvi_max": cfg.puck_ndvi_max,
            "puck_dilation_radius": cfg.puck_dilation_radius,
            "puck_holder_vis_max": cfg.puck_holder_vis_max,
            "puck_holder_dilation_radius": cfg.puck_holder_dilation_radius,
            "leaf_ndvi_min": cfg.leaf_ndvi_min,
            "leaf_nir_min": cfg.leaf_nir_min,
            "background_ndvi_max": cfg.background_ndvi_max,
            "background_nir_max": cfg.background_nir_max,
            "background_vis_max": cfg.background_vis_max,
            "opening_radius": cfg.opening_radius,
            "closing_radius": cfg.closing_radius,
            "min_leaf_component_pixels": cfg.min_leaf_component_pixels,
            "glare_interior_band_range_nm": [cfg.glare_interior_min_nm, cfg.glare_interior_max_nm],
            "glare_min_gt_one_bands": cfg.glare_min_gt_one_bands,
            "glare_broadband_vis_min": cfg.glare_broadband_vis_min,
            "glare_broadband_nir_min": cfg.glare_broadband_nir_min,
            "flagged_edge_bands_nm": {
                "blue_lt": cfg.low_snr_blue_edge_nm,
                "nir_ge": cfg.low_snr_nir_edge_nm,
            },
        },
        "transformations_applied": "None (read-only verified reflectance, use_memmap=False, all 204 bands retained)",
        "exclusions": "None for cubes (0/8 excluded); within each cube, background, calibration_puck, and uncertain pixels excluded from leaf summaries; flagged edge bands (<406 nm, >=985 nm) retained and flagged",
        "figures": {
            "eight_sample_mask_comparison": str(comp_fig),
            "per_sample_panels": panel_paths,
            **spec_figs,
        },
        "outputs": {
            "candidate_mask_summary_csv": str(mask_csv),
            "per_sample_leaf_spectral_statistics_csv": str(spectral_csv),
            "per_sample_leaf_index_statistics_csv": str(index_csv),
            "glare_assessment_csv": str(glare_csv),
        },
    }
    (out_dir_p / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "mask_summary_df": mask_summary_df,
        "glare_df": glare_df,
        "all_spectral_df": all_spectral_df,
        "all_indices_df": all_indices_df,
        "metadata": metadata,
    }
