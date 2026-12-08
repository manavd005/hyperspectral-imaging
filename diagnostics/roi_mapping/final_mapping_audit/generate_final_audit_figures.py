"""
Generate high-resolution NDVI-independent diagnostic comparison images for
the Final Evidence Audit:
- Summary figure across 14 VNIR and 14 SWIR groups
- 4 VNIR comparison figures: 01_G, 08_D, 14_D, 39_D
- 4 SWIR comparison figures: 01_D, 14_D, 34_G, 43_D
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
DIAG_DIR = REPO_ROOT / "diagnostics" / "roi_mapping"
sys.path.insert(0, str(DIAG_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspect_roi_geometry import load_hyspex_bil, parse_hdr  # noqa: E402
from generate_diagnostics import norm_stretch  # noqa: E402
from run_geometric_evidence_audit import (  # noqa: E402
    SWIR_DIR,
    VNIR_DIR,
    evaluate_offset_grid,
    extract_csv_profile,
    extract_physical_leaf_profile,
    load_leaf_csv,
)

OUT_DIR = Path(__file__).resolve().parent
VNIR_VIS_GROUPS = ["01_G", "08_D", "14_D", "39_D"]
SWIR_VIS_GROUPS = ["01_D", "14_D", "34_G", "43_D"]


def load_evidence_table() -> Dict[tuple, dict]:
    table = {}
    with (OUT_DIR / "transformation_evidence.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[(row["sensor"], row["group_id"])] = row
    return table


def make_summary_figure(table: Dict[tuple, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)

    vnir_rows = [v for (s, _), v in table.items() if s == "VNIR"]
    swir_rows = [v for (s, _), v in table.items() if s == "SWIR"]

    # Panel A: VNIR dc_best & dm_best_dc with tolerance band across 14 groups
    ax = axes[0, 0]
    gids = [r["group_id"] for r in vnir_rows]
    xs = np.arange(len(gids))
    best_dcs = [float(r["best_dc"]) for r in vnir_rows]
    dm_dcs = [float(r["dm_best_dc"]) for r in vnir_rows]
    lo_tol = [float(r["best_dc"]) - float(r["dc_tol_band_min"]) for r in vnir_rows]
    hi_tol = [float(r["dc_tol_band_max"]) - float(r["best_dc"]) for r in vnir_rows]
    ax.errorbar(xs, best_dcs, yerr=[lo_tol, hi_tol], fmt="o", color="#1f77b4", ecolor="#7fb3d5", elinewidth=3, capsize=4, label="VNIR raw best dc (+-0.5px tol)")
    ax.scatter(xs + 0.18, dm_dcs, marker="^", color="#d62728", s=55, zorder=5, label="VNIR demeaned shape best dc")
    ax.axhline(113, color="#2ca02c", ls="--", lw=1.5, label="Audit-2 median dc=113")
    ax.axhline(np.median(best_dcs), color="#1f77b4", ls=":", lw=1.5, label=f"Geo median dc={int(np.median(best_dcs))}")
    ax.set_xticks(xs)
    ax.set_xticklabels(gids, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Horizontal crop offset dc (pixels)")
    ax.set_title("A. VNIR Per-Group Optimal Crop Offset dc (14 Groups)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Orientation proof (Identity vs Flipped centerline shape correlation)
    ax = axes[0, 1]
    v_win = [float(r["best_corr_y"]) for r in vnir_rows]
    v_alt = [float(r["alt_orient_corr_y"]) for r in vnir_rows]
    s_win = [float(r["best_corr_y"]) for r in swir_rows]
    s_alt = [float(r["alt_orient_corr_y"]) for r in swir_rows]
    ax.scatter(v_alt, v_win, c="#1f77b4", s=65, marker="o", label="VNIR: Identity (y) vs Flipped (x)")
    ax.scatter(s_alt, s_win, c="#ff7f0e", s=65, marker="s", label="SWIR: Flipped (y) vs Unflipped (x)")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.axvline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlim(-1.05, 0.25)
    ax.set_ylim(0.5, 1.05)
    ax.set_xlabel("Alternative (wrong) orientation centerline Pearson r")
    ax.set_ylabel("Verified orientation centerline Pearson r")
    ax.set_title("B. NDVI-Independent Orientation Separation (All 28 Cubes)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    # Panel C: SWIR dc_best & dm_best_dc in physically valid range [-13, 0]
    ax = axes[1, 0]
    gids_s = [r["group_id"] for r in swir_rows]
    xs_s = np.arange(len(gids_s))
    s_raw = [float(r["best_dc"]) for r in swir_rows]
    s_dm = [float(r["dm_best_dc"]) for r in swir_rows]
    ax.scatter(xs_s - 0.12, s_raw, c="#ff7f0e", s=60, label="SWIR raw best dc (includes shadow bias)")
    ax.scatter(xs_s + 0.12, s_dm, c="#9467bd", marker="^", s=65, label="SWIR demeaned shape best dc")
    ax.axhspan(-13, 0, color="#ff7f0e", alpha=0.08, label="Physically valid inside-cube dc [-13..0]")
    ax.axhline(0, color="k", ls="--", lw=1.2)
    ax.axhline(-13, color="k", ls=":", lw=1.2)
    ax.set_xticks(xs_s)
    ax.set_xticklabels(gids_s, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-15, 2)
    ax.set_ylabel("SWIR crop offset dc (pixels)")
    ax.set_title("C. SWIR Crop Offset dc Before & After Edge-Bias Removal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    # Panel D: Centerline RMSE raw vs demeaned vs wrong orientation
    ax = axes[1, 1]
    labels = ["VNIR\nBest dc", "VNIR\nFixed dc=113", "VNIR\nWrong Flip", "SWIR\nBest dc", "SWIR\nFixed dc=0", "SWIR\nUnflipped"]
    means = [
        np.mean([float(r["best_rmse_y_px"]) for r in vnir_rows]),
        np.mean([float(r["fixed_rmse_y_px"]) for r in vnir_rows]),
        np.mean([float(r["alt_orient_best_rmse_y_px"]) for r in vnir_rows]),
        np.mean([float(r["best_rmse_y_px"]) for r in swir_rows]),
        np.mean([float(r["fixed_rmse_y_px"]) for r in swir_rows]),
        np.mean([float(r["alt_orient_best_rmse_y_px"]) for r in swir_rows]),
    ]
    colors = ["#1f77b4", "#6baed6", "#d62728", "#ff7f0e", "#fdae6b", "#d62728"]
    bars = ax.bar(np.arange(len(labels)), means, color=colors, edgecolor="black", alpha=0.88)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean centerline RMSE (px, log scale)")
    ax.set_title("D. Geometric Centerline RMSE Across Mapping Hypotheses")
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m * 1.08, f"{m:.2f}px", ha="center", va="bottom", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Final Coordinate Mapping Audit Summary (14 VNIR + 14 SWIR Groups, NDVI-Independent)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "00_multi_group_geometric_summary.png", dpi=160)
    plt.close(fig)


def make_vnir_group_figure(gid: str, row_meta: dict) -> None:
    gdir = VNIR_DIR / gid
    hdr = parse_hdr(gdir / f"{gid}.hdr")
    cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
    gray = cube.mean(axis=2, dtype=np.float64)
    wls = np.array(hdr["wavelengths"], dtype=float)
    b550 = int(np.argmin(np.abs(wls - 550.0)))
    img550 = norm_stretch(cube[:, :, b550], 1, 99)
    jpg = np.asarray(Image.open(gdir / f"{gid}.jpg"))

    best_dc = int(row_meta["best_dc"])
    fixed_dc = int(row_meta["fixed_ref_dc"])
    samples = hdr["samples"]

    coords_list = [load_leaf_csv(gdir / f"{gid}_leaf{i}.csv") for i in (1, 2, 3)]
    csv_profs = [extract_csv_profile(c, min_count=3) for c in coords_list]
    phys_profs = [
        extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=14, min_width=3)
        for cp in csv_profs
    ]

    # Pick leaf with largest vertical curvature/tilt for zoomed detail
    zoom_idx = int(np.argmax([cp["y_std"] for cp in csv_profs]))
    cp_z = csv_profs[zoom_idx]
    pp_z = phys_profs[zoom_idx]

    fig = plt.figure(figsize=(16, 11), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.28, wspace=0.22)

    # Panel 1: Native cube 550nm structural image + raw CSV vs best_dc crop box & outlines
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img550, cmap="gray", aspect="auto")
    colors_leaf = ["#00ffff", "#ff00ff", "#ffff00"]
    for i, (cp, col) in enumerate(zip(csv_profs, colors_leaf)):
        ok = np.isfinite(cp["y_csv"])
        # Raw untransformed col1-1 (red dashed)
        if i == 0:
            ax1.plot(cp["cols"][ok] - 1, cp["y_csv"][ok], color="#ff3b30", ls="--", lw=1.1, label="Raw CSV (col0-1, col1-1)")
        else:
            ax1.plot(cp["cols"][ok] - 1, cp["y_csv"][ok], color="#ff3b30", ls="--", lw=1.1)
        # Shifted best_dc (bright green/cyan)
        ax1.plot((cp["cols"][ok] - 1) + best_dc, cp["y_csv"][ok], color=col, lw=1.4, label=f"Leaf {i+1} shifted (+{best_dc})")
    ax1.axvline(best_dc, color="#00ff88", ls="-", lw=1.2, alpha=0.8, label=f"Crop box [{best_dc}..{best_dc+780}]")
    ax1.axvline(best_dc + 780, color="#00ff88", ls="-", lw=1.2, alpha=0.8)
    ax1.set_title(f"1. Native VNIR Cube 550nm ({hdr['lines']}x{samples})\nRaw CSV vs Geo-Fit dc=+{best_dc}")
    ax1.set_xlabel("Native sample col (0..1023)")
    ax1.set_ylabel("Native line row (0..1369)")
    ax1.legend(fontsize=7.2, loc="lower right", framealpha=0.85)

    # Panel 2: Original .jpg preview (1024x1370x3) showing transposed native layout
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(jpg, aspect="auto")
    ax2.axhline(best_dc, color="#00ff88", ls="--", lw=1.2, label=f"jpg row = {best_dc}")
    ax2.axhline(best_dc + 780, color="#00ff88", ls="--", lw=1.2, label=f"jpg row = {best_dc+780}")
    ax2.set_title(f"2. Native Preview {gid}.jpg ({jpg.shape[0]}x{jpg.shape[1]}x{jpg.shape[2]})\ncube.transpose(1,0,2), r={row_meta['jpg_corr']}")
    ax2.set_xlabel("JPG col = native line (0..1369)")
    ax2.set_ylabel("JPG row = native sample (0..1023)")
    ax2.legend(fontsize=7.5, loc="lower right", framealpha=0.85)

    # Panel 3: Geometric RMSE_y(dc) and Demeaned RMSE_dm(dc) curves (NO NDVI!)
    ax3 = fig.add_subplot(gs[0, 2])
    dc_grid = np.arange(80, 141)
    rmses_raw = np.zeros_like(dc_grid, dtype=float)
    rmses_dm = np.zeros_like(dc_grid, dtype=float)
    for cp, pp in zip(csv_profs, phys_profs):
        g = evaluate_offset_grid(pp["y_phys"], pp["w_phys"], cp, samples, False, range(80, 141))
        rmses_raw += g["rmse_y"] ** 2
        rmses_dm += g["rmse_dm"] ** 2
    rmses_raw = np.sqrt(rmses_raw / 3.0)
    rmses_dm = np.sqrt(rmses_dm / 3.0)
    ax3.plot(dc_grid, rmses_raw, color="#1f77b4", lw=2, label="Raw centerline RMSE_y(dc)")
    ax3.plot(dc_grid, rmses_dm, color="#d62728", lw=2, ls="--", label="Demeaned shape RMSE_dm(dc)")
    ax3.axvline(best_dc, color="#1f77b4", ls=":", lw=1.4, label=f"Best raw dc={best_dc} ({row_meta['best_rmse_y_px']}px)")
    ax3.axvline(fixed_dc, color="#2ca02c", ls="-.", lw=1.4, label=f"Fixed dc={fixed_dc} ({row_meta['fixed_rmse_y_px']}px)")
    ax3.set_title("3. Pure Geometric Centerline Error vs dc\n(Independent of NDVI)")
    ax3.set_xlabel("Candidate sample shift dc (pixels)")
    ax3.set_ylabel("Centerline RMSE (pixels)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7.5, loc="upper right")

    # Panel 4: Zoomed physical leaf boundary overlay (Leaf z+1) comparing dc_best vs dc=113
    ax4 = fig.add_subplot(gs[1, 0:2])
    y0 = max(0, cp_z["r_min_0b"] - 14)
    y1 = min(hdr["lines"], cp_z["r_max_0b"] + 15)
    ax4.imshow(norm_stretch(gray[y0:y1, :], 2, 98), cmap="gray", aspect="auto", extent=[0, samples - 1, y1 - 0.5, y0 - 0.5])
    xs_phys = np.arange(samples)
    ok_p = np.isfinite(pp_z["y_phys"])
    ax4.plot(xs_phys[ok_p], pp_z["y_phys"][ok_p], color="#ffffff", lw=2.0, alpha=0.85, label="Physical leaf centerline (Otsu gray)")
    ok_c = np.isfinite(cp_z["y_csv"])
    ax4.plot((cp_z["cols"][ok_c] - 1) + best_dc, cp_z["y_csv"][ok_c], color="#00ff88", lw=1.6, ls="-", label=f"CSV centerline @ dc=+{best_dc}")
    ax4.plot((cp_z["cols"][ok_c] - 1) + fixed_dc, cp_z["y_csv"][ok_c], color="#ff9500", lw=1.4, ls="--", label=f"CSV centerline @ dc=+{fixed_dc}")
    # Also draw top & bottom CSV boundary @ best_dc
    cols_z = coords_list[zoom_idx]
    ax4.scatter((cols_z[:, 1] - 1) + best_dc, cols_z[:, 0] - 1, s=0.15, color="#00ffff", alpha=0.25)
    ax4.set_xlim(50, 970)
    ax4.set_title(
        f"4. Zoomed Leaf {zoom_idx+1} Geometry & Centerlines (y_std={cp_z['y_std']:.1f}px) | "
        f"corr_y={row_meta['best_corr_y']} (flipped={row_meta['alt_orient_corr_y']}), w_corr={row_meta['best_corr_w']}"
    )
    ax4.set_xlabel("Native sample coordinate (x)")
    ax4.set_ylabel("Native line row (y)")
    ax4.legend(fontsize=8, loc="best", framealpha=0.85)

    # Panel 5: Left & Right end alignment check (pen marks / crop edges)
    ax5 = fig.add_subplot(gs[1, 2])
    ok_w = (pp_z["w_phys"] > 0)
    ax5.plot(xs_phys[ok_w], pp_z["w_phys"][ok_w], color="#333333", lw=1.8, label="Physical leaf width w_phys(x)")
    ax5.plot((cp_z["cols"][ok_c] - 1) + best_dc, cp_z["w_csv"][ok_c], color="#00aa55", lw=1.6, label=f"CSV width @ dc=+{best_dc}")
    ax5.plot((cp_z["cols"][ok_c] - 1) + fixed_dc, cp_z["w_csv"][ok_c], color="#ff7f0e", lw=1.3, ls="--", label=f"CSV width @ dc=+{fixed_dc}")
    ax5.axvline(best_dc, color="#00aa55", ls=":", lw=1.2)
    ax5.axvline(best_dc + 780, color="#00aa55", ls=":", lw=1.2)
    ax5.set_title(f"5. Leaf {zoom_idx+1} Thickness Profile Alignment\n(w_corr={row_meta['best_corr_w']}, rmse_w={row_meta['best_rmse_w_px']}px)")
    ax5.set_xlabel("Native sample coordinate (x)")
    ax5.set_ylabel("Leaf thickness (pixels)")
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=7.5, loc="lower center")

    fig.suptitle(
        f"VNIR Geometric Evidence: {gid} | cube_row = col0-1 (dr={row_meta['row_best_dr']}), "
        f"cube_col = (col1-1)+{best_dc} [tol {row_meta['dc_tol_band_min']}..{row_meta['dc_tol_band_max']}] | "
        f"col1=[{row_meta['csv_cmin']}..{row_meta['csv_cmax']}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT_DIR / f"vnir_comparison_{gid}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_swir_group_figure(gid: str, row_meta: dict) -> None:
    gdir = SWIR_DIR / gid
    hdr = parse_hdr(gdir / f"{gid}.hdr")
    cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
    gray = cube.mean(axis=2, dtype=np.float64)
    wls = np.array(hdr["wavelengths"], dtype=float)
    b1650 = int(np.argmin(np.abs(wls - 1650.0)))
    img1650 = norm_stretch(cube[:, :, b1650], 1, 99)
    jpg = np.asarray(Image.open(gdir / f"{gid}.jpg"))

    best_dc = int(row_meta["best_dc"])
    dm_dc = int(row_meta["dm_best_dc"])
    samples = hdr["samples"]

    coords_list = [load_leaf_csv(gdir / f"{gid}_leaf{i}.csv") for i in (1, 2, 3)]
    csv_profs = [extract_csv_profile(c, min_count=1) for c in coords_list]
    phys_profs = [
        extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=5, min_width=1)
        for cp in csv_profs
    ]
    zoom_idx = int(np.argmax([cp["y_std"] for cp in csv_profs]))
    cp_z = csv_profs[zoom_idx]
    pp_z = phys_profs[zoom_idx]

    fig = plt.figure(figsize=(16, 11), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.28, wspace=0.22)

    # Panel 1: Native SWIR cube 1650nm showing unflipped vs flipped CSV
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img1650, cmap="gray", aspect="auto")
    colors_leaf = ["#00ffff", "#ff00ff", "#ffff00"]
    for i, (cp, col) in enumerate(zip(csv_profs, colors_leaf)):
        ok = np.isfinite(cp["y_csv"])
        if i == 0:
            ax1.plot(cp["cols"][ok] - 1, cp["y_csv"][ok], color="#ff3b30", ls="--", lw=1.2, label="Unflipped CSV (col1-1)")
        else:
            ax1.plot(cp["cols"][ok] - 1, cp["y_csv"][ok], color="#ff3b30", ls="--", lw=1.2)
        ax1.plot((samples - cp["cols"][ok]) + dm_dc, cp["y_csv"][ok], color=col, lw=1.5, label=f"Leaf {i+1} flipped (320-c1+{dm_dc})")
    ax1.axvline(13 + dm_dc, color="#00ff88", ls=":", lw=1.2)
    ax1.axvline(319 + dm_dc, color="#00ff88", ls=":", lw=1.2)
    ax1.set_title(f"1. Native SWIR Cube 1650nm ({hdr['lines']}x{samples})\nUnflipped vs Flipped (320-col1+{dm_dc})")
    ax1.set_xlabel("Native sample col (0..319)")
    ax1.set_ylabel("Native line row (0..419)")
    ax1.legend(fontsize=7.2, loc="lower right", framealpha=0.85)

    # Panel 2: SWIR .jpg preview (rot90 k=1 -> flips sample axis)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(jpg, cmap="gray", aspect="auto")
    for i, (cp, col) in enumerate(zip(csv_profs, colors_leaf)):
        ok = np.isfinite(cp["y_csv"])
        # Since jpg_row = 319 - x_nat and x_nat = 320 - col1 + dc -> jpg_row = col1 - 1 - dc!
        ax2.plot(cp["y_csv"][ok], (cp["cols"][ok] - 1) - dm_dc, color=col, lw=1.3, label=f"Leaf {i+1} on JPG (r={row_meta['jpg_corr']})")
    ax2.set_title(f"2. Native Preview {gid}.jpg ({jpg.shape[0]}x{jpg.shape[1]})\nrot90(band, k=1): jpg_row = 319 - sample")
    ax2.set_xlabel("JPG col = native line (0..419)")
    ax2.set_ylabel("JPG row = 319 - sample (0..319)")
    ax2.legend(fontsize=7.2, loc="lower right", framealpha=0.85)

    # Panel 3: RMSE vs dc across [-13, 0] + comparison against unflipped
    ax3 = fig.add_subplot(gs[0, 2])
    dc_grid = np.arange(-13, 1)
    rmses_raw = np.zeros_like(dc_grid, dtype=float)
    rmses_dm = np.zeros_like(dc_grid, dtype=float)
    for cp, pp in zip(csv_profs, phys_profs):
        g = evaluate_offset_grid(pp["y_phys"], pp["w_phys"], cp, samples, True, range(-13, 1))
        rmses_raw += g["rmse_y"] ** 2
        rmses_dm += g["rmse_dm"] ** 2
    rmses_raw = np.sqrt(rmses_raw / 3.0)
    rmses_dm = np.sqrt(rmses_dm / 3.0)
    ax3.plot(dc_grid, rmses_raw, color="#ff7f0e", lw=2, marker="o", ms=4, label="Flipped raw RMSE_y(dc)")
    ax3.plot(dc_grid, rmses_dm, color="#9467bd", lw=2, ls="--", marker="^", ms=4, label="Flipped demeaned RMSE_dm(dc)")
    ax3.axhline(float(row_meta["alt_orient_best_rmse_y_px"]), color="#d62728", ls=":", lw=1.6, label=f"Unflipped min RMSE={row_meta['alt_orient_best_rmse_y_px']}px")
    ax3.set_title("3. SWIR Flipped Error in Valid Range [-13..0]\nvs Unflipped Baseline")
    ax3.set_xlabel("SWIR shift dc (inside-cube range [-13..0])")
    ax3.set_ylabel("Centerline RMSE (pixels)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7.5, loc="center left")

    # Panel 4: Zoomed physical leaf overlay comparing Unflipped vs Flipped dc=0 vs Flipped dc=-13
    ax4 = fig.add_subplot(gs[1, 0:2])
    y0 = max(0, cp_z["r_min_0b"] - 6)
    y1 = min(hdr["lines"], cp_z["r_max_0b"] + 7)
    ax4.imshow(norm_stretch(gray[y0:y1, :], 2, 98), cmap="gray", aspect="auto", extent=[0, samples - 1, y1 - 0.5, y0 - 0.5])
    xs_phys = np.arange(samples)
    ok_p = np.isfinite(pp_z["y_phys"])
    ax4.plot(xs_phys[ok_p], pp_z["y_phys"][ok_p], color="#ffffff", lw=2.2, alpha=0.85, label="Physical leaf centerline")
    ok_c = np.isfinite(cp_z["y_csv"])
    ax4.plot(cp_z["cols"][ok_c] - 1, cp_z["y_csv"][ok_c], color="#ff3b30", lw=1.6, ls=":", label=f"Unflipped (r={row_meta['alt_orient_corr_y']})")
    ax4.plot((samples - cp_z["cols"][ok_c]) + 0, cp_z["y_csv"][ok_c], color="#00ff88", lw=1.8, ls="-", label="Flipped @ dc=0")
    ax4.plot((samples - cp_z["cols"][ok_c]) - 13, cp_z["y_csv"][ok_c], color="#ff9500", lw=1.5, ls="--", label="Flipped @ dc=-13")
    ax4.set_xlim(0, samples - 1)
    ax4.set_title(
        f"4. Zoomed Leaf {zoom_idx+1} Geometry (y_std={cp_z['y_std']:.1f}px) | "
        f"Flipped corr_y={row_meta['best_corr_y']} vs Unflipped={row_meta['alt_orient_corr_y']}"
    )
    ax4.set_xlabel("Native sample coordinate (x)")
    ax4.set_ylabel("Native line row (y)")
    ax4.legend(fontsize=8, loc="best", framealpha=0.85)

    # Panel 5: Width & bias summary box
    ax5 = fig.add_subplot(gs[1, 2])
    ok_w = pp_z["w_phys"] > 0
    ax5.plot(xs_phys[ok_w], pp_z["w_phys"][ok_w], color="#333333", lw=1.8, label="Physical width w_phys(x)")
    ax5.plot((samples - cp_z["cols"][ok_c]) + dm_dc, cp_z["w_csv"][ok_c], color="#00aa55", lw=1.6, label=f"CSV width flipped @ dc={dm_dc}")
    ax5.plot(cp_z["cols"][ok_c] - 1, cp_z["w_csv"][ok_c], color="#ff3b30", lw=1.2, ls=":", label="CSV width unflipped")
    ax5.set_title(f"5. Leaf {zoom_idx+1} Width Profile\n(w_corr={row_meta['best_corr_w']}, bias@0={row_meta['fixed_bias_y_px']}px)")
    ax5.set_xlabel("Native sample coordinate (x)")
    ax5.set_ylabel("Leaf thickness (pixels)")
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=7.5, loc="lower center")

    fig.suptitle(
        f"SWIR Geometric Evidence: {gid} | cube_row = col0-1 (dr={row_meta['row_best_dr']}), "
        f"cube_col = 320-col1+dc (raw_dc={best_dc}, dm_dc={dm_dc}, range [-13..0]) | col1=[{row_meta['csv_cmin']}..{row_meta['csv_cmax']}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT_DIR / f"swir_comparison_{gid}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    table = load_evidence_table()
    make_summary_figure(table)
    print("Saved 00_multi_group_geometric_summary.png")
    for gid in VNIR_VIS_GROUPS:
        make_vnir_group_figure(gid, table[("VNIR", gid)])
        print(f"Saved vnir_comparison_{gid}.png")
    for gid in SWIR_VIS_GROUPS:
        make_swir_group_figure(gid, table[("SWIR", gid)])
        print(f"Saved swir_comparison_{gid}.png")


if __name__ == "__main__":
    main()
