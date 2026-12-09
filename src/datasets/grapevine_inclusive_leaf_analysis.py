"""
Task 7E-R2 — Exploratory Multi-Cue Inclusive Grapevine Leaf Mask & Analysis.

Builds an independently named, multi-cue inclusive segmentation
(`build_grapevine_inclusive_candidate_leaf_mask`) on top of the frozen Task 7E
conservative baseline (`build_grapevine_candidate_leaf_mask`), without
modifying the conservative module, saved Task 7E outputs, or raw cubes.

SCIENTIFIC & DIAGNOSTIC BOUNDARIES:
    - All pixel classes are exploratory optical/spatial candidates, NOT
      biological ground truth or lesion annotations.
    - Preserves separate classes for background, calibration_puck,
      uncertain, conservative_candidate_leaf, inclusive_leaf_extension,
      potential_specular_glare, and internal_shadow_candidate.
    - Never performs ML training, disease classification, or significance tests.
    - NDWI (Gao 1996, ~1240 nm) stays Unavailable for Specim IQ (<= 1003.58 nm).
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
from src.datasets.grapevine_leaf_analysis import (
    GrapevineMaskConfig,
    _make_rgb_composite,
    build_grapevine_candidate_leaf_mask,
    compute_masked_index_statistics,
    compute_masked_spectral_statistics,
)
from src.vegetation.wavelength_selection import extract_band_by_wavelength


INCLUSIVE_MASK_LABEL_NAMES: Dict[int, str] = {
    0: "background",
    1: "calibration_puck",
    2: "uncertain",
    3: "conservative_candidate_leaf",
    4: "inclusive_leaf_extension",
    5: "potential_specular_glare",
    6: "internal_shadow_candidate",
}


@dataclass(frozen=True)
class GrapevineInclusiveMaskConfig:
    """Deterministic multi-cue configuration for Task 7E-R2 inclusive segmentation."""

    conservative_config: GrapevineMaskConfig = field(default_factory=GrapevineMaskConfig)

    # Spectral wavelength targets for multi-cue vegetation & pigment inflection checks
    target_red_edge_nm: float = 705.0
    wavelength_tolerance_nm: float = 20.0

    # Multi-cue spectral eligibility for inclusive_leaf_extension
    # Designed to recover red/chlorotic/anthocyanin-enriched leaf tissue and thin
    # petioles/serrations stripped by opening(1) while rejecting tray gradients and pucks.
    ext_ndvi_min: float = 0.25
    ext_nir_min: float = 0.28
    ext_vis_max: float = 0.35
    ext_blue_max: float = 0.22
    ext_red_edge_blue_diff_min: float = 0.08
    ext_nir_red_diff_min: float = 0.12
    ext_nir_green_diff_min: float = 0.15

    # Spatial bounds on inclusive extension (no blind dilation: must be connected/enclosed)
    ext_max_distance_px: float = 24.0

    # Internal leaf-fold / self-shadow candidate (must lie strictly inside filled silhouette)
    internal_shadow_ndvi_min: float = 0.40
    internal_shadow_nir_min: float = 0.02
    internal_shadow_nir_max: float = 0.28


@dataclass
class InclusiveCandidateMaskResult:
    """Complete 7-class mutually-exclusive inclusive mask partition alongside conservative baseline."""

    label_map: np.ndarray  # uint8 (H, W) with values in {0..6}
    background: np.ndarray  # Label 0
    calibration_puck: np.ndarray  # Label 1
    uncertain: np.ndarray  # Label 2
    conservative_candidate_leaf: np.ndarray  # Label 3 (non-glare conservative)
    inclusive_leaf_extension: np.ndarray  # Label 4 (non-glare recovered extension)
    potential_specular_glare: np.ndarray  # Label 5 (specular glare within inclusive leaf total)
    internal_shadow_candidate: np.ndarray  # Label 6 (enclosed dark high-NDVI fold inside leaf silhouette)

    # Derived comparison & analysis unions
    conservative_leaf_total: np.ndarray  # Exact Task 7E conservative leaf (with glare)
    inclusive_leaf_total: np.ndarray  # Labels {3, 4, 5}: conservative + extension + glare
    inclusive_leaf_no_glare: np.ndarray  # Labels {3, 4}: inclusive excluding glare
    recovered_pixels: np.ndarray  # inclusive_leaf_total & (~conservative_leaf_total)

    ndvi_map: np.ndarray
    rgb_bands_nm: Tuple[float, float, float]
    stats: Dict[str, Any] = field(default_factory=dict)

    def verify_exclusivity_and_coverage(self) -> None:
        """Assert every pixel belongs to strictly one of the 7 inclusive mask classes."""
        masks = (
            self.background,
            self.calibration_puck,
            self.uncertain,
            self.conservative_candidate_leaf,
            self.inclusive_leaf_extension,
            self.potential_specular_glare,
            self.internal_shadow_candidate,
        )
        sum_map = np.zeros(self.label_map.shape, dtype=np.int32)
        for m in masks:
            sum_map += m.astype(np.int32)
        if not np.all(sum_map == 1):
            raise AssertionError("Inclusive mask categories are not mutually exclusive and exhaustive.")


def _evaluate_glare_mask(
    cube: HyperspectralCube,
    candidate_union: np.ndarray,
    vis_mean: np.ndarray,
    nir_band: np.ndarray,
    finite_core: np.ndarray,
    cfg: GrapevineMaskConfig,
) -> np.ndarray:
    """Evaluate Task 7E physical specular glare indicator strictly inside ``candidate_union``."""
    arr = cube.cube
    wls = np.asarray(cube.wavelengths, dtype=np.float64) if cube.wavelengths is not None else np.array([])
    interior_mask = (wls >= cfg.glare_interior_min_nm) & (wls < cfg.glare_interior_max_nm)
    if np.count_nonzero(interior_mask) >= cfg.glare_min_gt_one_bands:
        int_arr = arr[:, :, interior_mask]
        int_gt1_count = np.sum(np.isfinite(int_arr) & (int_arr > 1.0), axis=2)
        multi_band_glare = int_gt1_count >= cfg.glare_min_gt_one_bands
    elif cube.bands >= 1:
        finite_arr = np.isfinite(arr) & (arr > 1.0)
        multi_band_glare = np.sum(finite_arr, axis=2) >= min(
            cfg.glare_min_gt_one_bands, max(1, cube.bands // 2)
        )
    else:
        multi_band_glare = np.zeros((cube.height, cube.width), dtype=bool)

    broadband_glare = (
        finite_core
        & (vis_mean >= cfg.glare_broadband_vis_min)
        & (nir_band >= cfg.glare_broadband_nir_min)
    )
    return candidate_union & (multi_band_glare | broadband_glare)


def build_grapevine_inclusive_candidate_leaf_mask(
    cube: HyperspectralCube,
    config: Optional[GrapevineInclusiveMaskConfig] = None,
) -> InclusiveCandidateMaskResult:
    """Build an exploratory 7-class inclusive leaf mask preserving conservative baseline.

    Precedence order:
        1. ``calibration_puck`` (locked from frozen Task 7E detector)
        2. ``conservative_leaf_total`` (frozen Task 7E NDVI>=0.45 & NIR>=0.18 + morphology)
        3. ``inclusive_leaf_extension`` (multi-cue spectral + 8-connected/enclosed propagation)
        4. ``potential_specular_glare`` (evaluated inside inclusive_leaf_total)
        5. ``internal_shadow_candidate`` (enclosed inside filled silhouette, NDVI>=0.40, dark NIR)
        6. ``background`` (frozen low-NDVI, NIR<0.27, VIS<0.35 tray rule over remaining)
        7. ``uncertain`` (all unresolved remaining pixels, including cast tray shadows)

    Never mutates ``cube.cube``.
    """
    cfg = config or GrapevineInclusiveMaskConfig()
    base_cfg = cfg.conservative_config
    h, w, _ = cube.shape
    total_pixels = h * w

    # Run untouched Task 7E conservative baseline first for deterministic baseline + puck + NDVI
    cons_res = build_grapevine_candidate_leaf_mask(cube, config=base_cfg)

    _, blue_band = extract_band_by_wavelength(
        cube, base_cfg.target_blue_nm, role="BLUE", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    _, green_band = extract_band_by_wavelength(
        cube, base_cfg.target_green_nm, role="GREEN", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    _, red_band = extract_band_by_wavelength(
        cube, base_cfg.target_red_nm, role="RED", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_re, re_band = extract_band_by_wavelength(
        cube, cfg.target_red_edge_nm, role="RED_EDGE", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    _, nir_band = extract_band_by_wavelength(
        cube, base_cfg.target_nir_nm, role="NIR", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    for b in (blue_band, green_band, red_band, re_band, nir_band):
        if b is None:
            raise ValueError(f"Required band missing for inclusive masking (RED_EDGE={sel_re.reason}).")

    b64 = blue_band.astype(np.float64)
    g64 = green_band.astype(np.float64)
    r64 = red_band.astype(np.float64)
    re64 = re_band.astype(np.float64)
    n64 = nir_band.astype(np.float64)
    vis_mean = (b64 + g64 + r64) / 3.0
    ndvi_map = cons_res.ndvi_map
    finite_core = np.isfinite(vis_mean) & np.isfinite(n64) & np.isfinite(re64) & np.isfinite(ndvi_map)

    puck = cons_res.calibration_puck
    cons_total = cons_res.candidate_leaf_total

    # 3. Multi-cue spectral & spatial extension (requires BOTH spectral & spatial leaf evidence)
    spectral_red_edge_inflection = (
        ((re64 - b64) >= cfg.ext_red_edge_blue_diff_min)
        & ((n64 - r64) >= cfg.ext_nir_red_diff_min)
        & ((n64 - g64) >= cfg.ext_nir_green_diff_min)
    )
    dist_from_cons = (
        ndimage.distance_transform_edt(~cons_total) if np.any(cons_total) else np.full((h, w), np.inf)
    )
    ext_eligible = (
        finite_core
        & (~puck)
        & (~cons_total)
        & (ndvi_map >= cfg.ext_ndvi_min)
        & (n64 >= cfg.ext_nir_min)
        & (vis_mean < cfg.ext_vis_max)
        & (b64 < cfg.ext_blue_max)
        & (n64 >= g64)
        & spectral_red_edge_inflection
        & (dist_from_cons <= cfg.ext_max_distance_px)
    )

    struct8 = np.ones((3, 3), dtype=bool)
    if np.any(cons_total) and np.any(ext_eligible):
        propagated = ndimage.binary_propagation(
            cons_total, mask=(cons_total | ext_eligible), structure=struct8
        )
        connected_ext = propagated & (~cons_total)
        filled_step = ndimage.binary_fill_holes(cons_total | connected_ext)
        enclosed_ext = filled_step & (~(cons_total | connected_ext)) & ext_eligible
        recovered_pixels = (connected_ext | enclosed_ext) & (~puck)
    else:
        recovered_pixels = np.zeros((h, w), dtype=bool)

    inclusive_leaf_total = cons_total | recovered_pixels

    # 4. Physical specular glare strictly inside inclusive_leaf_total
    potential_specular_glare = _evaluate_glare_mask(
        cube=cube,
        candidate_union=inclusive_leaf_total,
        vis_mean=vis_mean,
        nir_band=n64,
        finite_core=finite_core,
        cfg=base_cfg,
    )
    conservative_candidate_leaf = cons_total & (~potential_specular_glare)
    inclusive_leaf_extension = recovered_pixels & (~potential_specular_glare)
    inclusive_leaf_no_glare = inclusive_leaf_total & (~potential_specular_glare)

    # 5. Internal shadow candidates strictly inside filled silhouette of inclusive_leaf_total
    filled_inclusive = ndimage.binary_fill_holes(inclusive_leaf_total) if np.any(inclusive_leaf_total) else np.zeros((h, w), dtype=bool)
    enclosed_remaining = filled_inclusive & (~inclusive_leaf_total) & (~puck)
    internal_shadow_candidate = (
        enclosed_remaining
        & finite_core
        & (ndvi_map >= cfg.internal_shadow_ndvi_min)
        & (n64 >= cfg.internal_shadow_nir_min)
        & (n64 < cfg.internal_shadow_nir_max)
    )

    # 6. Frozen tray background & residual uncertain over remaining pixels
    remaining = ~(puck | inclusive_leaf_total | internal_shadow_candidate)
    background = (
        remaining
        & finite_core
        & (ndvi_map < base_cfg.background_ndvi_max)
        & (n64 < base_cfg.background_nir_max)
        & (vis_mean < base_cfg.background_vis_max)
    )
    uncertain = remaining & (~background)

    label_map = np.zeros((h, w), dtype=np.uint8)
    label_map[background] = 0
    label_map[puck] = 1
    label_map[uncertain] = 2
    label_map[conservative_candidate_leaf] = 3
    label_map[inclusive_leaf_extension] = 4
    label_map[potential_specular_glare] = 5
    label_map[internal_shadow_candidate] = 6

    # Connected component & spatial distribution metrics
    labeled_inc, n_inc_comp = ndimage.label(inclusive_leaf_total)
    if n_inc_comp > 0:
        comp_sizes = np.bincount(labeled_inc.ravel())[1:]
        largest_inc_px = int(np.max(comp_sizes))
        largest_inc_pct = float(largest_inc_px / int(inclusive_leaf_total.sum()) * 100.0)
    else:
        largest_inc_px = 0
        largest_inc_pct = 0.0

    cons_filled = ndimage.binary_fill_holes(cons_total) if np.any(cons_total) else np.zeros((h, w), dtype=bool)
    rec_in_holes = int(np.count_nonzero(recovered_pixels & cons_filled))
    rec_exterior = int(np.count_nonzero(recovered_pixels & (~cons_filled)))
    rec_max_dist = float(dist_from_cons[recovered_pixels].max()) if np.any(recovered_pixels) else 0.0
    rec_median_dist = float(np.median(dist_from_cons[recovered_pixels])) if np.any(recovered_pixels) else 0.0

    cons_cnt = int(cons_total.sum())
    inc_cnt = int(inclusive_leaf_total.sum())
    rec_cnt = int(recovered_pixels.sum())
    inc_noglare_cnt = int(inclusive_leaf_no_glare.sum())
    glare_cnt = int(potential_specular_glare.sum())
    shad_cnt = int(internal_shadow_candidate.sum())
    puck_cnt = int(puck.sum())
    bg_cnt = int(background.sum())
    unc_cnt = int(uncertain.sum())

    stats: Dict[str, Any] = {
        "total_pixels": total_pixels,
        "conservative_leaf_total_pixels": cons_cnt,
        "conservative_leaf_total_pct": cons_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "inclusive_leaf_total_pixels": inc_cnt,
        "inclusive_leaf_total_pct": inc_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "inclusive_leaf_non_glare_pixels": inc_noglare_cnt,
        "recovered_pixels": rec_cnt,
        "recovered_pct_of_image": rec_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "recovered_pct_of_conservative_leaf": rec_cnt / max(1, cons_cnt) * 100.0,
        "recovered_interior_hole_pixels": rec_in_holes,
        "recovered_exterior_margin_pixels": rec_exterior,
        "recovered_median_dist_px": rec_median_dist,
        "recovered_max_dist_px": rec_max_dist,
        "internal_shadow_candidate_pixels": shad_cnt,
        "internal_shadow_candidate_pct": shad_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "potential_specular_glare_pixels": glare_cnt,
        "glare_pct_within_inclusive_leaf": glare_cnt / max(1, inc_cnt) * 100.0,
        "calibration_puck_pixels": puck_cnt,
        "calibration_puck_pct": puck_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "background_pixels": bg_cnt,
        "background_pct": bg_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "uncertain_pixels": unc_cnt,
        "uncertain_pct": unc_cnt / total_pixels * 100.0 if total_pixels else 0.0,
        "inclusive_connected_components_4conn": int(n_inc_comp),
        "largest_inclusive_component_pixels": largest_inc_px,
        "largest_inclusive_component_pct_of_leaf": largest_inc_pct,
    }

    res = InclusiveCandidateMaskResult(
        label_map=label_map,
        background=background,
        calibration_puck=puck,
        uncertain=uncertain,
        conservative_candidate_leaf=conservative_candidate_leaf,
        inclusive_leaf_extension=inclusive_leaf_extension,
        potential_specular_glare=potential_specular_glare,
        internal_shadow_candidate=internal_shadow_candidate,
        conservative_leaf_total=cons_total,
        inclusive_leaf_total=inclusive_leaf_total,
        inclusive_leaf_no_glare=inclusive_leaf_no_glare,
        recovered_pixels=recovered_pixels,
        ndvi_map=ndvi_map,
        rgb_bands_nm=cons_res.rgb_bands_nm,
        stats=stats,
    )
    res.verify_exclusivity_and_coverage()
    return res


def _save_inclusive_comparison_panel(
    rgb: np.ndarray,
    inc_res: InclusiveCandidateMaskResult,
    entry: grapevine_mod.GrapevineAcquisitionSpec,
    out_path: Path,
) -> Path:
    """Save 4-panel conservative vs. inclusive mask validation overlay for one cube."""
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.6), dpi=150)

    # 1. RGB composite
    axes[0].imshow(rgb, origin="upper")
    axes[0].set_title(
        f"1. Visible ({inc_res.rgb_bands_nm[0]:.1f}/{inc_res.rgb_bands_nm[1]:.1f}/{inc_res.rgb_bands_nm[2]:.1f} nm)",
        fontsize=9,
    )

    # 2. Original conservative Task 7E segmentation
    cons_rgb = np.full((*inc_res.label_map.shape, 3), [0.16, 0.20, 0.28], dtype=np.float32)
    cons_rgb[inc_res.calibration_puck] = [0.55, 0.82, 0.95]
    cons_rgb[inc_res.conservative_leaf_total] = [0.15, 0.62, 0.28]
    cons_rgb[inc_res.conservative_leaf_total & inc_res.potential_specular_glare] = [0.95, 0.12, 0.58]
    cons_unc = ~(inc_res.calibration_puck | inc_res.conservative_leaf_total | inc_res.background)
    cons_rgb[cons_unc & (~inc_res.internal_shadow_candidate)] = [1.0, 0.78, 0.05]
    cons_rgb[inc_res.internal_shadow_candidate] = [1.0, 0.78, 0.05]
    axes[1].imshow(cons_rgb, origin="upper")
    axes[1].set_title(
        f"2. Conservative (Task 7E)\nLeaf: {inc_res.stats['conservative_leaf_total_pixels']:,} px ({inc_res.stats['conservative_leaf_total_pct']:.2f}%)",
        fontsize=8.5,
    )

    # 3. Inclusive 7-class mask
    palette = np.array(
        [
            [0.16, 0.20, 0.28],  # 0 background
            [0.55, 0.82, 0.95],  # 1 calibration_puck
            [1.00, 0.78, 0.05],  # 2 uncertain
            [0.15, 0.62, 0.28],  # 3 conservative_candidate_leaf
            [0.00, 0.88, 0.96],  # 4 inclusive_leaf_extension (cyan)
            [0.95, 0.12, 0.58],  # 5 potential_specular_glare (magenta)
            [0.48, 0.25, 0.78],  # 6 internal_shadow_candidate (purple)
        ],
        dtype=np.float32,
    )
    axes[2].imshow(palette[inc_res.label_map], origin="upper")
    axes[2].set_title(
        f"3. Inclusive (Task 7E-R2)\n+Cyan Rec: {inc_res.stats['recovered_pixels']:,}, Purple Shad: {inc_res.stats['internal_shadow_candidate_pixels']:,}",
        fontsize=8.5,
    )

    # 4. RGB blended overlay highlighting extension + internal shadows directly on leaf photo
    blend = rgb.copy()
    blend[inc_res.conservative_candidate_leaf] = (
        blend[inc_res.conservative_candidate_leaf] * 0.65 + np.array([0.10, 0.65, 0.25]) * 0.35
    )
    blend[inc_res.inclusive_leaf_extension] = np.array([0.00, 0.90, 1.00])
    blend[inc_res.internal_shadow_candidate] = np.array([0.65, 0.30, 0.95])
    blend[inc_res.potential_specular_glare] = np.array([1.00, 0.10, 0.58])
    axes[3].imshow(blend, origin="upper")
    axes[3].set_title(
        f"4. RGB Overlay Check\nInc={inc_res.stats['inclusive_leaf_total_pixels']:,} px ({inc_res.stats['inclusive_leaf_total_pct']:.2f}%)",
        fontsize=8.5,
    )

    for ax in axes:
        ax.set_xticks([0, 255, 511])
        ax.set_yticks([0, 255, 511])

    handles = [
        Patch(facecolor=palette[0], label="background"),
        Patch(facecolor=palette[1], label="calibration_puck"),
        Patch(facecolor=palette[2], label="uncertain"),
        Patch(facecolor=palette[3], label="conservative_leaf"),
        Patch(facecolor=palette[4], label="inclusive_extension"),
        Patch(facecolor=palette[5], label="glare"),
        Patch(facecolor=palette[6], label="internal_shadow"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7.5)
    fig.suptitle(
        f"Task 7E-R2 Conservative vs. Inclusive Mask — {entry.image_id} ({entry.plot_location} | {entry.variety} | {entry.symptom})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_all_8_comparison(
    items: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, InclusiveCandidateMaskResult]],
    out_path: Path,
) -> Path:
    """Save 8-cube side-by-side grid comparing conservative vs inclusive masks."""
    palette = np.array(
        [
            [0.16, 0.20, 0.28],  # 0 background
            [0.55, 0.82, 0.95],  # 1 puck
            [1.00, 0.78, 0.05],  # 2 uncertain
            [0.15, 0.62, 0.28],  # 3 conservative leaf
            [0.00, 0.88, 0.96],  # 4 recovered extension
            [0.95, 0.12, 0.58],  # 5 glare
            [0.48, 0.25, 0.78],  # 6 internal shadow
        ],
        dtype=np.float32,
    )
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), dpi=150)
    for ax, (entry, inc_res) in zip(axes.ravel(), items):
        ax.imshow(palette[inc_res.label_map], origin="upper")
        st = inc_res.stats
        ax.set_title(
            f"{entry.image_id} ({entry.variety} | {entry.symptom})\n"
            f"Rec=+{st['recovered_pixels']:,} ({st['recovered_pct_of_conservative_leaf']:.1f}%), Shad={st['internal_shadow_candidate_pixels']:,}, Unc={st['uncertain_pct']:.1f}%",
            fontsize=8.0,
        )
        ax.set_xticks([0, 255, 511])
        ax.set_yticks([0, 255, 511])

    handles = [
        Patch(facecolor=palette[0], label="background"),
        Patch(facecolor=palette[1], label="calibration_puck"),
        Patch(facecolor=palette[2], label="uncertain"),
        Patch(facecolor=palette[3], label="conservative_leaf"),
        Patch(facecolor=palette[4], label="inclusive_extension"),
        Patch(facecolor=palette[5], label="potential_specular_glare"),
        Patch(facecolor=palette[6], label="internal_shadow_candidate"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8.0)
    fig.suptitle("Task 7E-R2 — 8-Sample 7-Class Inclusive Mask Comparison", fontsize=12.5)
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_spectral_sensitivity_grid(
    spec_plot_data: List[
        Tuple[
            grapevine_mod.GrapevineAcquisitionSpec,
            pd.DataFrame,  # conservative
            pd.DataFrame,  # inclusive_all
            Optional[pd.DataFrame],  # recovered
            Optional[pd.DataFrame],  # internal_shadow
        ]
    ],
    out_path: Path,
    cfg: GrapevineMaskConfig,
) -> Path:
    """Plot Part E per-cube spectral curves on shared reflectance scale [0, 0.95]."""
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.8), dpi=150, sharex=True, sharey=True)
    for ax, (entry, df_cons, df_inc, df_rec, df_shad) in zip(axes.ravel(), spec_plot_data):
        wls = df_cons["wavelength_nm"]
        ax.axvspan(395.0, cfg.low_snr_blue_edge_nm, color="gray", alpha=0.16)
        ax.axvspan(cfg.low_snr_nir_edge_nm, 1006.0, color="gray", alpha=0.16)
        ax.plot(wls, df_cons["mean"], color="#1b7837", lw=1.7, label="Conservative Leaf")
        ax.plot(wls, df_inc["mean"], color="#006d77", ls="--", lw=1.5, label="Inclusive Leaf")
        if df_rec is not None:
            ax.plot(wls, df_rec["mean"], color="#d73027", lw=1.3, label=f"Recovered ({int(df_rec['valid_pixel_count'].iloc[0])})")
        if df_shad is not None:
            ax.plot(wls, df_shad["mean"], color="#542788", lw=1.3, label=f"Int.Shadow ({int(df_shad['valid_pixel_count'].iloc[0])})")
        ax.set_ylim(0.0, 0.95)
        ax.set_title(f"{entry.image_id}: {entry.variety} ({entry.symptom})", fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.8, loc="upper left")

    fig.supxlabel("Actual Specim IQ Wavelength (nm)  [Shaded: flagged edge bands <406 & >=985 nm]")
    fig.supylabel("Mean Reflectance")
    fig.suptitle("Task 7E-R2 Spectral Comparison: Conservative vs. Inclusive, Recovered, Internal Shadow", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_grapevine_poc_inclusive_analysis(
    data_root: str | Path,
    output_dir: str | Path,
    config: Optional[GrapevineInclusiveMaskConfig] = None,
    save_masks: bool = True,
) -> Dict[str, Any]:
    """Run Task 7E-R2 sequential inclusive evaluation across all 8 verified cubes."""
    cfg = config or GrapevineInclusiveMaskConfig()
    base_cfg = cfg.conservative_config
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
    recovered_rows: List[Dict[str, Any]] = []
    spectral_dfs: List[pd.DataFrame] = []
    index_rows: List[Dict[str, Any]] = []
    comparison_items: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, InclusiveCandidateMaskResult]] = []
    spec_plot_data: List[Any] = []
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
        raw_before = cube.cube.tobytes()

        inc_res = build_grapevine_inclusive_candidate_leaf_mask(cube, config=cfg)

        # Spectral stats for Part E
        df_cons = compute_masked_spectral_statistics(cube, inc_res.conservative_leaf_total, config=base_cfg)
        df_cons.insert(0, "pixel_subset", "conservative_leaf_all")
        df_cons.insert(0, "image_id", entry.image_id)

        df_inc_all = compute_masked_spectral_statistics(cube, inc_res.inclusive_leaf_total, config=base_cfg)
        df_inc_all.insert(0, "pixel_subset", "inclusive_leaf_all")
        df_inc_all.insert(0, "image_id", entry.image_id)

        df_inc_noglare = compute_masked_spectral_statistics(cube, inc_res.inclusive_leaf_no_glare, config=base_cfg)
        df_inc_noglare.insert(0, "pixel_subset", "inclusive_leaf_excluding_glare")
        df_inc_noglare.insert(0, "image_id", entry.image_id)

        spectral_dfs.extend([df_cons, df_inc_all, df_inc_noglare])

        df_rec: Optional[pd.DataFrame] = None
        if np.any(inc_res.recovered_pixels):
            df_rec = compute_masked_spectral_statistics(cube, inc_res.recovered_pixels, config=base_cfg)
            df_rec.insert(0, "pixel_subset", "recovered_pixels")
            df_rec.insert(0, "image_id", entry.image_id)
            spectral_dfs.append(df_rec)

        df_shad: Optional[pd.DataFrame] = None
        if int(inc_res.internal_shadow_candidate.sum()) >= 20:
            df_shad = compute_masked_spectral_statistics(cube, inc_res.internal_shadow_candidate, config=base_cfg)
            df_shad.insert(0, "pixel_subset", "internal_shadow_candidate")
            df_shad.insert(0, "image_id", entry.image_id)
            spectral_dfs.append(df_shad)

        # Summary row for recovered & internal-shadow spectral key bands
        def _band_mean(df_sub: Optional[pd.DataFrame], wl_target: float) -> float:
            if df_sub is None:
                return float("nan")
            idx_nearest = int((df_sub["wavelength_nm"] - wl_target).abs().idxmin())
            return float(df_sub.loc[idx_nearest, "mean"])

        recovered_rows.append(
            {
                "image_id": entry.image_id,
                "variety": entry.variety,
                "symptom": entry.symptom,
                "recovered_pixels": inc_res.stats["recovered_pixels"],
                "recovered_interior_hole_pixels": inc_res.stats["recovered_interior_hole_pixels"],
                "recovered_exterior_margin_pixels": inc_res.stats["recovered_exterior_margin_pixels"],
                "recovered_median_dist_px": inc_res.stats["recovered_median_dist_px"],
                "recovered_max_dist_px": inc_res.stats["recovered_max_dist_px"],
                "rec_green_549_mean": _band_mean(df_rec, 548.55),
                "rec_red_664_mean": _band_mean(df_rec, 663.81),
                "rec_red_edge_706_mean": _band_mean(df_rec, 705.57),
                "rec_nir_799_mean": _band_mean(df_rec, 798.77),
                "cons_nir_799_mean": _band_mean(df_cons, 798.77),
                "inc_nir_799_mean": _band_mean(df_inc_all, 798.77),
                "inc_noglare_nir_799_mean": _band_mean(df_inc_noglare, 798.77),
                "internal_shadow_pixels": inc_res.stats["internal_shadow_candidate_pixels"],
                "shadow_nir_799_mean": _band_mean(df_shad, 798.77),
            }
        )

        # Vegetation indices: conservative vs inclusive (with & without glare)
        cons_idx = compute_masked_index_statistics(
            cube,
            candidate_leaf_total=inc_res.conservative_leaf_total,
            candidate_leaf_no_glare=inc_res.conservative_candidate_leaf,
            image_id=entry.image_id,
            tolerance_nm=base_cfg.wavelength_tolerance_nm,
        )
        inc_idx = compute_masked_index_statistics(
            cube,
            candidate_leaf_total=inc_res.inclusive_leaf_total,
            candidate_leaf_no_glare=inc_res.inclusive_leaf_no_glare,
            image_id=entry.image_id,
            tolerance_nm=base_cfg.wavelength_tolerance_nm,
        )
        for r in cons_idx:
            if r["pixel_subset"] == "candidate_leaf_all":
                r["pixel_subset"] = "conservative_leaf_all"
                index_rows.append(r)
        for r in inc_idx:
            if r["pixel_subset"] == "candidate_leaf_all":
                r["pixel_subset"] = "inclusive_leaf_all"
            elif r["pixel_subset"] == "candidate_leaf_excluding_glare_exploratory":
                r["pixel_subset"] = "inclusive_leaf_excluding_glare"
            index_rows.append(r)

        rgb = _make_rgb_composite(cube, base_cfg)
        panel_p = _save_inclusive_comparison_panel(
            rgb, inc_res, entry, panels_dir / f"{entry.image_id}_{entry.directory_name}_r2_comparison.png"
        )
        panel_paths[entry.image_id] = str(panel_p)

        if save_masks:
            np.savez_compressed(
                masks_dir / f"{entry.directory_name}_{entry.image_id}_inclusive_mask.npz",
                label_map=inc_res.label_map,
            )

        mask_summary_rows.append(
            {
                "image_id": entry.image_id,
                "directory_name": entry.directory_name,
                "variety": entry.variety,
                "plot_location": entry.plot_location,
                "symptom": entry.symptom,
                **inc_res.stats,
            }
        )
        comparison_items.append((entry, inc_res))
        spec_plot_data.append((entry, df_cons, df_inc_all, df_rec, df_shad))

        if cube.cube.tobytes() != raw_before:
            raise RuntimeError(f"Cube mutation detected in Task 7E-R2 for {entry.image_id}.")

        del cube
        gc.collect()

    mask_df = pd.DataFrame(mask_summary_rows)
    rec_df = pd.DataFrame(recovered_rows)
    spec_df = pd.concat(spectral_dfs, ignore_index=True)
    idx_df = pd.DataFrame(index_rows)

    mask_df.to_csv(out_dir_p / "inclusive_mask_summary.csv", index=False)
    rec_df.to_csv(out_dir_p / "recovered_region_summary.csv", index=False)
    spec_df.to_csv(out_dir_p / "inclusive_spectral_comparison.csv", index=False)
    idx_df.to_csv(out_dir_p / "inclusive_index_sensitivity.csv", index=False)

    comp_grid = _plot_all_8_comparison(
        comparison_items, fig_dir / "00_conservative_vs_inclusive_8cubes.png"
    )
    spec_grid = _plot_spectral_sensitivity_grid(
        spec_plot_data, fig_dir / "01_spectral_sensitivity_8cubes.png", base_cfg
    )

    meta = {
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
        "analysis_module": "src/datasets/grapevine_inclusive_leaf_analysis.py",
        "mask_labels": INCLUSIVE_MASK_LABEL_NAMES,
        "config": {
            "ext_ndvi_min": cfg.ext_ndvi_min,
            "ext_nir_min": cfg.ext_nir_min,
            "ext_vis_max": cfg.ext_vis_max,
            "ext_blue_max": cfg.ext_blue_max,
            "ext_red_edge_blue_diff_min": cfg.ext_red_edge_blue_diff_min,
            "ext_nir_red_diff_min": cfg.ext_nir_red_diff_min,
            "ext_nir_green_diff_min": cfg.ext_nir_green_diff_min,
            "ext_max_distance_px": cfg.ext_max_distance_px,
            "internal_shadow_ndvi_min": cfg.internal_shadow_ndvi_min,
            "internal_shadow_nir_min": cfg.internal_shadow_nir_min,
            "internal_shadow_nir_max": cfg.internal_shadow_nir_max,
        },
        "figures": {
            "comparison_8cubes": str(comp_grid),
            "spectral_grid_8cubes": str(spec_grid),
            "per_sample_panels": panel_paths,
        },
    }
    (out_dir_p / "inclusive_analysis_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "mask_summary_df": mask_df,
        "recovered_df": rec_df,
        "spectral_df": spec_df,
        "index_df": idx_df,
        "metadata": meta,
    }
