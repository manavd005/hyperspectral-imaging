"""
Audit 2 — Complete Offset Analysis (-2, -1, 0, +1, +2) and All Diagnostic Figures.

Generates:
    - diagnostics/roi_mapping/audit_2/coordinate_offset_analysis.csv
    - diagnostics/roi_mapping/audit_2/01_vnir_native_cube_01D_overlays.png
    - diagnostics/roi_mapping/audit_2/02_swir_native_cube_01D_overlays.png
    - diagnostics/roi_mapping/audit_2/03_offset_boundary_analysis.png
    - diagnostics/roi_mapping/audit_2/04_problematic_vnir_cubes.png
    - diagnostics/roi_mapping/audit_2/05_jpg_band_correlation_verification.png
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, str(Path(__file__).parent.parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr
from verify_orientation_and_spectra import dihedral_variants
from generate_diagnostics import make_false_color, norm_stretch
from audit_2.run_offset_and_jpg_audit import otsu_threshold, verify_jpg_band_correlations

DATA_ROOT = Path("minor project data")
OUT_DIR = Path("diagnostics/roi_mapping/audit_2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_comprehensive_offset_table() -> pd.DataFrame:
    """Evaluate row offsets -2..+2 for both naive and column-corrected mappings."""
    rows_out: List[Dict[str, Any]] = []

    configs = [
        ("VNIR", "20210311VNIR", "naive_unshifted", 0, False),
        ("VNIR", "20210311VNIR", "crop_shifted_dc113", 113, False),
        ("SWIR", "20210311SWIR", "naive_unflipped", 0, False),
        ("SWIR", "20210311SWIR", "flipped_crop_dc_neg13", -13, True),
        ("SWIR", "20210311SWIR", "flipped_dc0", 0, True),
    ]

    for sensor, folder, col_mode, dc_val, do_flip in configs:
        for gid in ("01_D", "01_G", "39_D"):
            grp = DATA_ROOT / folder / gid
            hdr = parse_hdr(grp / f"{gid}.hdr")
            cube = load_hyspex_bil(grp / f"{gid}.hyspex", hdr)
            wls = hdr["wavelengths"]
            H, W, _ = cube.shape

            if sensor == "VNIR":
                i_nir = int(np.argmin(np.abs(wls - 800.0)))
                i_red = int(np.argmin(np.abs(wls - 670.0)))
                nir = cube[:, :, i_nir].astype(np.float64)
                red = cube[:, :, i_red].astype(np.float64)
                idx_map = np.where((nir + red) > 0, (nir - red) / (nir + red), np.nan)
                fg_band = nir
                fg_thresh = otsu_threshold(fg_band[220:1050, :])
                vis_mask = fg_band >= fg_thresh
                metric_name = "NDVI"
            else:
                i_1260 = int(np.argmin(np.abs(wls - 1260.0)))
                i_1450 = int(np.argmin(np.abs(wls - 1450.0)))
                b1 = cube[:, :, i_1260].astype(np.float64)
                b2 = cube[:, :, i_1450].astype(np.float64)
                idx_map = np.where((b1 + b2) > 0, (b1 - b2) / (b1 + b2), np.nan)
                fg_band = b1
                fg_thresh = otsu_threshold(fg_band[60:315, :])
                vis_mask = fg_band >= fg_thresh
                metric_name = "SWIR_1260_1450_ratio"

            for k in (1, 2, 3):
                lp = grp / f"{gid}_leaf{k}.csv"
                if not lp.exists():
                    continue
                pts = np.loadtxt(lp, delimiter=",", dtype=np.int64)
                base_r = pts[:, 0] - 1
                base_c = (W - pts[:, 1] + dc_val) if do_flip else (pts[:, 1] - 1 + dc_val)

                # Track per-col top & bottom rim for boundary alignment check
                col_to_rs: Dict[int, List[int]] = {}
                for r_i, c_i in zip(base_r, base_c):
                    col_to_rs.setdefault(int(c_i), []).append(int(r_i))
                scols = np.array(sorted(col_to_rs.keys()))
                top_r = np.array([min(col_to_rs[int(c)]) for c in scols])
                bot_r = np.array([max(col_to_rs[int(c)]) for c in scols])

                for delta_r in (-2, -1, 0, 1, 2):
                    rr = base_r + delta_r
                    cc = base_c
                    in_b = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                    rr_v = rr[in_b]
                    cc_v = cc[in_b]
                    pct_vis = float(np.mean(vis_mask[rr_v, cc_v]) * 100.0) if len(rr_v) else 0.0
                    vals = idx_map[rr_v, cc_v]
                    fin = vals[np.isfinite(vals)]

                    top_in = float(np.mean(vis_mask[np.clip(top_r + delta_r, 0, H - 1), np.clip(scols, 0, W - 1)]) * 100.0)
                    bot_in = float(np.mean(vis_mask[np.clip(bot_r + delta_r, 0, H - 1), np.clip(scols, 0, W - 1)]) * 100.0)

                    rows_out.append({
                        "sensor": sensor,
                        "group_id": gid,
                        "col_mapping_mode": col_mode,
                        "leaf": f"leaf{k}",
                        "row_offset": delta_r,
                        "valid_pixels": int(len(rr_v)),
                        "total_csv_pixels": int(len(pts)),
                        "pct_inside_visible_leaf": round(pct_vis, 2),
                        "top_rim_inside_pct": round(top_in, 2),
                        "bot_rim_inside_pct": round(bot_in, 2),
                        "rim_symmetry_abs_diff": round(abs(top_in - bot_in), 2),
                        "metric": metric_name,
                        "mean": round(float(np.mean(fin)), 4) if fin.size else np.nan,
                        "std": round(float(np.std(fin)), 4) if fin.size else np.nan,
                        "p05": round(float(np.percentile(fin, 5)), 4) if fin.size else np.nan,
                        "p25": round(float(np.percentile(fin, 25)), 4) if fin.size else np.nan,
                        "median": round(float(np.median(fin)), 4) if fin.size else np.nan,
                        "p75": round(float(np.percentile(fin, 75)), 4) if fin.size else np.nan,
                        "p95": round(float(np.percentile(fin, 95)), 4) if fin.size else np.nan,
                        "pct_ndvi_ge_0_35": round(float(np.mean(fin >= 0.35) * 100.0), 2) if sensor == "VNIR" and fin.size else np.nan,
                    })

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_DIR / "coordinate_offset_analysis.csv", index=False)
    return df


def plot_native_overlays(sensor: str, folder: str, out_name: str, corrected_dc: int, do_flip: bool) -> None:
    grp = DATA_ROOT / folder / "01_D"
    hdr = parse_hdr(grp / "01_D.hdr")
    cube = load_hyspex_bil(grp / "01_D.hyspex", hdr)
    H, W, B = cube.shape
    fc = make_false_color(cube, hdr["wavelengths"], sensor)
    colors = {1: "#ef4444", 2: "#22c55e", 3: "#38bdf8"}

    fig, axes = plt.subplots(1, 3, figsize=(17, 7))

    # Panel 1: Native false-color cube only
    axes[0].imshow(fc)
    axes[0].set_title(
        f"Native {sensor} Cube (01_D.hyspex)\nDims (H×W×B): ({H}×{W}×{B}) | Transform: None",
        fontsize=9.5, fontweight="bold",
    )
    axes[0].set_xlabel(f"Sample / Column (0..{W-1})")
    axes[0].set_ylabel(f"Line / Row (0..{H-1})")

    # Panel 2: Naive 1-based mapping (row=col0-1, col=col1-1) + bounding boxes
    axes[1].imshow(fc)
    for k in (1, 2, 3):
        pts = np.loadtxt(grp / f"01_D_leaf{k}.csv", delimiter=",", dtype=int)
        rr, cc = pts[:, 0] - 1, pts[:, 1] - 1
        rmin, rmax, cmin, cmax = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
        axes[1].scatter(cc, rr, s=0.15 if sensor == "VNIR" else 1.2, alpha=0.4, color=colors[k],
                        label=f"leaf{k} (n={len(pts):,}, box=[{rmin}:{rmax}, {cmin}:{cmax}])")
        rect = patches.Rectangle((cmin, rmin), cmax - cmin, rmax - rmin, linewidth=1.2, edgecolor=colors[k], facecolor="none", linestyle="--")
        axes[1].add_patch(rect)
    axes[1].set_title(
        f"Naive Mapping on Native {sensor} Cube\n"
        "row = col0 - 1, col = col1 - 1 (NO crop/flip correction)",
        fontsize=9.5, fontweight="bold",
    )
    axes[1].set_xlabel(f"Sample / Column (0..{W-1})")
    axes[1].legend(fontsize=7.5, markerscale=8 if sensor == "VNIR" else 3, loc="lower left")

    # Panel 3: Corrected mapping with bounding boxes
    axes[2].imshow(fc)
    if sensor == "VNIR":
        t_desc = f"row = col0 - 1, col = (col1 - 1) + {corrected_dc}"
    else:
        t_desc = f"row = col0 - 1, col = ({W} - col1) + ({corrected_dc})"
    for k in (1, 2, 3):
        pts = np.loadtxt(grp / f"01_D_leaf{k}.csv", delimiter=",", dtype=int)
        rr = pts[:, 0] - 1
        cc = (W - pts[:, 1] + corrected_dc) if do_flip else (pts[:, 1] - 1 + corrected_dc)
        rmin, rmax, cmin, cmax = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
        axes[2].scatter(cc, rr, s=0.15 if sensor == "VNIR" else 1.2, alpha=0.45, color=colors[k],
                        label=f"leaf{k} (n={len(pts):,}, box=[{rmin}:{rmax}, {cmin}:{cmax}])")
        rect = patches.Rectangle((cmin, rmin), cmax - cmin, rmax - rmin, linewidth=1.2, edgecolor=colors[k], facecolor="none", linestyle="--")
        axes[2].add_patch(rect)
    axes[2].set_title(
        f"Corrected Mapping on Native {sensor} Cube\n{t_desc}",
        fontsize=9.5, fontweight="bold",
    )
    axes[2].set_xlabel(f"Sample / Column (0..{W-1})")
    axes[2].legend(fontsize=7.5, markerscale=8 if sensor == "VNIR" else 3, loc="lower left")

    plt.tight_layout()
    plt.savefig(OUT_DIR / out_name, dpi=160)
    plt.close(fig)


def plot_offset_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    leaf_colors = {"leaf1": "#ef4444", "leaf2": "#22c55e", "leaf3": "#3b82f6"}

    # 1. VNIR 01_D corrected (dc=113): % inside visible leaf vs row offset
    sub_v = df[(df["sensor"] == "VNIR") & (df["group_id"] == "01_D") & (df["col_mapping_mode"] == "crop_shifted_dc113")]
    for lf in ("leaf1", "leaf2", "leaf3"):
        s = sub_v[sub_v["leaf"] == lf]
        axes[0, 0].plot(s["row_offset"], s["pct_inside_visible_leaf"], marker="o", color=leaf_colors[lf], linewidth=2, label=f"{lf} (dc=+113)")
        axes[0, 0].plot(s["row_offset"], s["mean"] * 100, marker="s", linestyle="--", color=leaf_colors[lf], alpha=0.55)
    axes[0, 0].axvline(0, color="#0f172a", linestyle=":", linewidth=1.5, label="delta=0 (col0-1)")
    axes[0, 0].set_title("VNIR 01_D (dc=+113): Visible Leaf % (solid) & Mean NDVI×100 (dashed)", fontsize=9.5, fontweight="bold")
    axes[0, 0].set_xlabel("Row Offset vs (col0 - 1)")
    axes[0, 0].set_ylabel("Percentage / NDVI×100")
    axes[0, 0].set_xticks([-2, -1, 0, 1, 2])
    axes[0, 0].grid(True, linestyle="--", alpha=0.4)
    axes[0, 0].legend(fontsize=8)

    # 2. SWIR 01_D flipped (307-col1): % inside visible leaf vs row offset
    sub_s = df[(df["sensor"] == "SWIR") & (df["group_id"] == "01_D") & (df["col_mapping_mode"] == "flipped_crop_dc_neg13")]
    for lf in ("leaf1", "leaf2", "leaf3"):
        s = sub_s[sub_s["leaf"] == lf]
        axes[0, 1].plot(s["row_offset"], s["pct_inside_visible_leaf"], marker="o", color=leaf_colors[lf], linewidth=2, label=f"{lf} (307-col1)")
    axes[0, 1].axvline(0, color="#0f172a", linestyle=":", linewidth=1.5, label="delta=0 (col0-1)")
    axes[0, 1].set_title("SWIR 01_D (307-col1): Visible Leaf % vs Row Offset", fontsize=9.5, fontweight="bold")
    axes[0, 1].set_xlabel("Row Offset vs (col0 - 1)")
    axes[0, 1].set_ylabel("% Inside Visible Leaf (Otsu 1260nm)")
    axes[0, 1].set_xticks([-2, -1, 0, 1, 2])
    axes[0, 1].grid(True, linestyle="--", alpha=0.4)
    axes[0, 1].legend(fontsize=8)

    # 3. Perpendicular cross-section profile of VNIR 01_D leaf2 at dc=+113 vs dc=0
    grp_v = DATA_ROOT / "20210311VNIR" / "01_D"
    vhdr = parse_hdr(grp_v / "01_D.hdr")
    vcube = load_hyspex_bil(grp_v / "01_D.hyspex", vhdr)
    nir = vcube[:, :, int(np.argmin(np.abs(vhdr["wavelengths"] - 800.0)))].astype(float)
    pts_v = np.loadtxt(grp_v / "01_D_leaf2.csv", delimiter=",", dtype=int)
    d_v: Dict[int, List[int]] = {}
    for r, c in pts_v:
        d_v.setdefault(int(c - 1), []).append(int(r - 1))
    cols_v = np.array(sorted(d_v.keys()))[200:550]
    top_v = np.array([min(d_v[int(c)]) for c in cols_v])
    w_v = int(np.median([max(d_v[int(c)]) - min(d_v[int(c)]) + 1 for c in cols_v]))
    rel = np.arange(-5, w_v + 6)
    prof_naive = [float(nir[top_v + ro, cols_v].mean()) for ro in rel]
    prof_corr = [float(nir[top_v + ro, cols_v + 113].mean()) for ro in rel]

    axes[1, 0].plot(rel, prof_naive, color="#94a3b8", linestyle="--", linewidth=1.8, label="Naive (dc=0)")
    axes[1, 0].plot(rel, prof_corr, color="#10b981", linewidth=2.2, label="Corrected (dc=+113)")
    axes[1, 0].axvspan(0, w_v - 1, color="#22c55e", alpha=0.15, label=f"CSV mask span [0..{w_v-1}]")
    axes[1, 0].set_title("VNIR 01_D leaf2 Cross-Section Profile (800 nm NIR)", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_xlabel("Row Offset Relative to CSV Top Edge (col0 - 1)")
    axes[1, 0].set_ylabel("Mean NIR DN")
    axes[1, 0].grid(True, linestyle="--", alpha=0.4)
    axes[1, 0].legend(fontsize=8)

    # 4. Perpendicular cross-section profile of SWIR 01_D leaf1 (flipped vs unflipped)
    grp_s = DATA_ROOT / "20210311SWIR" / "01_D"
    shdr = parse_hdr(grp_s / "01_D.hdr")
    scube = load_hyspex_bil(grp_s / "01_D.hyspex", shdr)
    b1260 = scube[:, :, int(np.argmin(np.abs(shdr["wavelengths"] - 1260.0)))].astype(float)
    pts_s = np.loadtxt(grp_s / "01_D_leaf1.csv", delimiter=",", dtype=int)
    d_s: Dict[int, List[int]] = {}
    for r, c in pts_s:
        d_s.setdefault(int(c - 1), []).append(int(r - 1))
    cols_s = np.array(sorted(d_s.keys()))[60:240]
    top_s = np.array([min(d_s[int(c)]) for c in cols_s])
    w_s = int(np.median([max(d_s[int(c)]) - min(d_s[int(c)]) + 1 for c in cols_s]))
    rel_s = np.arange(-4, w_s + 5)
    prof_s_naive = [float(b1260[top_s + ro, cols_s].mean()) for ro in rel_s]
    prof_s_flip = [float(b1260[top_s + ro, 306 - cols_s].mean()) for ro in rel_s]

    axes[1, 1].plot(rel_s, prof_s_naive, color="#94a3b8", linestyle="--", linewidth=1.8, label="Unflipped (dc=0)")
    axes[1, 1].plot(rel_s, prof_s_flip, color="#3b82f6", linewidth=2.2, label="Flipped (307 - col1)")
    axes[1, 1].axvspan(0, w_s - 1, color="#3b82f6", alpha=0.15, label=f"CSV mask span [0..{w_s-1}]")
    axes[1, 1].set_title("SWIR 01_D leaf1 Cross-Section Profile (1260 nm)", fontsize=9.5, fontweight="bold")
    axes[1, 1].set_xlabel("Row Offset Relative to CSV Top Edge (col0 - 1)")
    axes[1, 1].set_ylabel("Mean 1260 nm DN")
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_offset_boundary_analysis.png", dpi=160)
    plt.close(fig)


def plot_problematic_vnir_cubes() -> None:
    prob_groups = ["09_G", "10_G", "13_G", "14_G", "15_G", "16_G", "19_G", "25_G"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    for ax, gid in zip(axes.ravel(), prob_groups):
        grp = DATA_ROOT / "20210311VNIR" / gid
        hdr = parse_hdr(grp / f"{gid}.hdr")
        cube = load_hyspex_bil(grp / f"{gid}.hyspex", hdr)
        band_nir = cube[:, :, int(np.argmin(np.abs(hdr["wavelengths"] - 800.0)))].astype(float)
        line_max = np.array([int(cube[r].max()) for r in range(cube.shape[0])])
        nz = np.where(line_max > 0)[0]
        last_nz = int(nz[-1]) if len(nz) else -1

        ax.imshow(norm_stretch(band_nir), cmap="inferno", aspect="auto")
        if last_nz >= 0 and last_nz < 1369:
            ax.axhline(last_nz, color="#22d3ee", linewidth=1.8, linestyle="--", label=f"Zero cutoff (line {last_nz})")
        # Overlay any valid leaf CSVs
        for k in (1, 2, 3):
            lp = grp / f"{gid}_leaf{k}.csv"
            if lp.exists() and b"\x00" not in lp.read_bytes():
                pts = np.loadtxt(lp, delimiter=",", dtype=int)
                ax.scatter(pts[:, 1] - 1 + 113, pts[:, 0] - 1, s=0.1, color="#22c55e", alpha=0.5)
        ax.set_title(f"VNIR {gid}\nNon-zero lines: 0..{last_nz if last_nz>=0 else 'NONE'} / 1369", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Sample")
        ax.set_ylabel("Line")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_problematic_vnir_cubes.png", dpi=150)
    plt.close(fig)


def plot_jpg_verification() -> None:
    jpg_verif = verify_jpg_band_correlations()

    vnir_grp = DATA_ROOT / "20210311VNIR" / "01_D"
    vhdr = parse_hdr(vnir_grp / "01_D.hdr")
    vcube = load_hyspex_bil(vnir_grp / "01_D.hyspex", vhdr)
    vjpg = np.asarray(Image.open(vnir_grp / "01_D.jpg"))
    v_def = np.dstack([norm_stretch(vcube[:, :, b - 1], 1, 99) for b in vhdr["default_bands"]])
    v_T = np.transpose(v_def, (1, 0, 2))

    swir_grp = DATA_ROOT / "20210311SWIR" / "01_D"
    shdr = parse_hdr(swir_grp / "01_D.hdr")
    scube = load_hyspex_bil(swir_grp / "01_D.hyspex", shdr)
    sjpg = np.asarray(Image.open(swir_grp / "01_D.jpg"))
    s_b45 = norm_stretch(scube[:, :, 44], 1, 99)
    s_rot = np.rot90(s_b45, k=1)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes[0, 0].imshow(vjpg)
    axes[0, 0].set_title("VNIR 01_D.jpg (1024×1370×3)", fontsize=9.5, fontweight="bold")
    axes[0, 1].imshow(v_T)
    axes[0, 1].set_title(
        f"VNIR Cube Transposed {vhdr['default_bands']}\n"
        f"r_RGB = {jpg_verif['VNIR_01_D']['comparisons']['1_based (idx-1)::transpose']['corr_rgb_all']}",
        fontsize=9.5, fontweight="bold",
    )
    diff_v = np.abs(vjpg.astype(float) / 255.0 - v_T).mean(axis=2)
    axes[0, 2].imshow(diff_v, cmap="magma")
    axes[0, 2].set_title("VNIR |JPG - Transposed Cube| Diff", fontsize=9.5, fontweight="bold")

    axes[1, 0].imshow(sjpg, cmap="gray")
    axes[1, 0].set_title("SWIR 01_D.jpg (320×420 Grayscale)", fontsize=9.5, fontweight="bold")
    axes[1, 1].imshow(s_rot, cmap="gray")
    axes[1, 1].set_title(
        "SWIR Cube Band 45 (1228.2nm) Rot90 CCW\n"
        f"r = {jpg_verif['SWIR_01_D']['comparisons']['band_45_1based (1228.2nm)::rot90_ccw']}",
        fontsize=9.5, fontweight="bold",
    )
    diff_s = np.abs(sjpg.astype(float) / 255.0 - s_rot)
    axes[1, 2].imshow(diff_s, cmap="magma")
    axes[1, 2].set_title("SWIR |JPG - Rot90_CCW(Band 45)| Diff", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_jpg_band_correlation_verification.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = run_comprehensive_offset_table()
    plot_native_overlays("VNIR", "20210311VNIR", "01_vnir_native_cube_01D_overlays.png", corrected_dc=113, do_flip=False)
    plot_native_overlays("SWIR", "20210311SWIR", "02_swir_native_cube_01D_overlays.png", corrected_dc=-13, do_flip=True)
    plot_offset_analysis(df)
    plot_problematic_vnir_cubes()
    plot_jpg_verification()
    print("Audit 2 visualizations and offset table complete.")


if __name__ == "__main__":
    main()
