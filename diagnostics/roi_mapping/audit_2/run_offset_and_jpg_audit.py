"""
Audit 2 — Part 2:
1. Systematic Coordinate Offset Analysis (-2, -1, 0, +1, +2) relative to
   1-based -> 0-based (col0 - 1, col1 - 1) on VNIR and SWIR 01_D (and 01_G, 39_D).
2. Independent Leaf Edge Cross-Section & Physical Foreground Alignment.
3. Quantitative Default-Band Correlation Verification for VNIR & SWIR JPG Previews.
4. Misplaced file payload checks (VNIR 31_G/32_G.hyspex, SWIR 18_G/18_D.hyspex).

Outputs:
    - diagnostics/roi_mapping/audit_2/coordinate_offset_analysis.csv
    - diagnostics/roi_mapping/audit_2/offset_and_jpg_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr
from verify_orientation_and_spectra import dihedral_variants

DATA_ROOT = Path("minor project data")
OUT_DIR = Path("diagnostics/roi_mapping/audit_2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu threshold on 1D finite float values without external dependency."""
    vals = values[np.isfinite(values)]
    hist, bin_edges = np.histogram(vals, bins=256)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(1.0, weight1)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(1.0, weight2[::-1]))[::-1]
    var_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(bin_centers[idx])


def analyze_offsets_for_group(sensor: str, folder: str, group_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    grp = DATA_ROOT / folder / group_id
    hdr = parse_hdr(grp / f"{group_id}.hdr")
    cube = load_hyspex_bil(grp / f"{group_id}.hyspex", hdr)
    wls = hdr["wavelengths"]
    H, W, _ = cube.shape

    if sensor == "VNIR":
        i_nir = int(np.argmin(np.abs(wls - 800.0)))
        i_red = int(np.argmin(np.abs(wls - 670.0)))
        nir = cube[:, :, i_nir].astype(np.float64)
        red = cube[:, :, i_red].astype(np.float64)
        index_map = np.where((nir + red) > 0, (nir - red) / (nir + red), np.nan)
        # Physical leaf-vs-black-tray contrast band: 800nm NIR inside tray zone (rows 200..1050, cols 0..781)
        fg_band = nir
        tray_zone = fg_band[220:1050, :781]
        fg_thresh = otsu_threshold(tray_zone)
        vis_leaf_mask = fg_band >= fg_thresh
        index_label = "NDVI"
    else:
        i_1260 = int(np.argmin(np.abs(wls - 1260.0)))
        i_1450 = int(np.argmin(np.abs(wls - 1450.0)))
        b1260 = cube[:, :, i_1260].astype(np.float64)
        b1450 = cube[:, :, i_1450].astype(np.float64)
        index_map = np.where((b1260 + b1450) > 0, (b1260 - b1450) / (b1260 + b1450), np.nan)
        fg_band = b1260
        tray_zone = fg_band[60:315, :307]
        fg_thresh = otsu_threshold(tray_zone)
        vis_leaf_mask = fg_band >= fg_thresh
        index_label = "SWIR_1260_1450_ratio"

    rows_out: List[Dict[str, Any]] = []
    boundary_profiles: Dict[str, Any] = {"fg_otsu_threshold": round(fg_thresh, 2), "leaves": {}}

    for k in (1, 2, 3):
        lp = grp / f"{group_id}_leaf{k}.csv"
        if not lp.exists():
            continue
        pts = np.loadtxt(lp, delimiter=",", dtype=np.int64)
        base_r = pts[:, 0] - 1  # 1-based -> 0-based
        base_c = pts[:, 1] - 1

        # Compute physical leaf edge rows per column inside [min_r - 5, max_r + 5]
        col_to_rs: Dict[int, List[int]] = {}
        for r_i, c_i in zip(base_r, base_c):
            col_to_rs.setdefault(int(c_i), []).append(int(r_i))

        # Check rim intensity just outside vs inside at delta=0
        sample_cols = sorted(col_to_rs.keys())
        top_edges = np.array([min(col_to_rs[c]) for c in sample_cols])
        bot_edges = np.array([max(col_to_rs[c]) for c in sample_cols])

        # Compute symmetric physical center vs CSV center at every column using fg_band >= fg_thresh
        csv_centers = 0.5 * (top_edges + bot_edges)
        phys_top = []
        phys_bot = []
        for c_i, t_r, b_r in zip(sample_cols, top_edges, bot_edges):
            lo = max(0, t_r - 8)
            hi = min(H - 1, b_r + 8)
            col_fg = np.where(vis_leaf_mask[lo:hi + 1, c_i])[0]
            if len(col_fg) > 0:
                phys_top.append(lo + int(col_fg[0]))
                phys_bot.append(lo + int(col_fg[-1]))
        if phys_top:
            phys_centers = 0.5 * (np.array(phys_top) + np.array(phys_bot))
            # Match lengths if all columns had foreground
            mean_center_diff = float(np.mean(phys_centers - csv_centers[:len(phys_centers)])) if len(phys_centers) == len(csv_centers) else None
        else:
            mean_center_diff = None

        # Cross-section profile averaged across middle 50% of columns relative to top_edge
        mid_slice = slice(len(sample_cols) // 4, 3 * len(sample_cols) // 4)
        rel_offsets = list(range(-4, int(np.median(bot_edges - top_edges)) + 6))
        prof_vals = []
        for ro in rel_offsets:
            rr = np.clip(top_edges[mid_slice] + ro, 0, H - 1)
            cc = np.array(sample_cols[mid_slice])
            prof_vals.append(round(float(fg_band[rr, cc].mean()), 1))

        boundary_profiles["leaves"][f"leaf{k}"] = {
            "median_width_px": float(np.median(bot_edges - top_edges + 1)),
            "mean_phys_center_minus_csv_center_px": round(mean_center_diff, 3) if mean_center_diff is not None else None,
            "rel_offsets_from_top_edge": rel_offsets,
            "mean_fg_intensity_profile": prof_vals,
        }

        for delta_r in (-2, -1, 0, 1, 2):
            rr = base_r + delta_r
            cc = base_c
            in_bounds = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            rr_v = rr[in_bounds]
            cc_v = cc[in_bounds]

            pct_in_vis = float(np.mean(vis_leaf_mask[rr_v, cc_v]) * 100.0) if len(rr_v) > 0 else 0.0
            vals = index_map[rr_v, cc_v]
            fin = vals[np.isfinite(vals)]

            # Also measure edge alignment: fraction of top-1 rim pixels outside leaf vs top rim pixels inside leaf
            top_in = float(np.mean(vis_leaf_mask[np.clip(top_edges + delta_r, 0, H - 1), sample_cols]) * 100.0)
            top_outside = float(np.mean(vis_leaf_mask[np.clip(top_edges + delta_r - 1, 0, H - 1), sample_cols]) * 100.0)
            bot_in = float(np.mean(vis_leaf_mask[np.clip(bot_edges + delta_r, 0, H - 1), sample_cols]) * 100.0)
            bot_outside = float(np.mean(vis_leaf_mask[np.clip(bot_edges + delta_r + 1, 0, H - 1), sample_cols]) * 100.0)

            rows_out.append({
                "sensor": sensor,
                "group_id": group_id,
                "leaf": f"leaf{k}",
                "row_offset_vs_1based": delta_r,
                "mapping_formula": f"row=(col0-1)+({delta_r:+d}), col=col1-1",
                "total_csv_pixels": int(len(pts)),
                "valid_in_bounds_pixels": int(len(rr_v)),
                "pct_inside_visible_leaf_otsu": round(pct_in_vis, 2),
                "top_rim_inside_pct": round(top_in, 2),
                "top_minus1_outside_pct": round(top_outside, 2),
                "bot_rim_inside_pct": round(bot_in, 2),
                "bot_plus1_outside_pct": round(bot_outside, 2),
                "index_metric": index_label,
                "index_mean": round(float(np.mean(fin)), 4) if fin.size else np.nan,
                "index_std": round(float(np.std(fin)), 4) if fin.size else np.nan,
                "index_p05": round(float(np.percentile(fin, 5)), 4) if fin.size else np.nan,
                "index_p25": round(float(np.percentile(fin, 25)), 4) if fin.size else np.nan,
                "index_median": round(float(np.median(fin)), 4) if fin.size else np.nan,
                "index_p75": round(float(np.percentile(fin, 75)), 4) if fin.size else np.nan,
                "index_p95": round(float(np.percentile(fin, 95)), 4) if fin.size else np.nan,
                "pct_ndvi_ge_0_35": round(float(np.mean(fin >= 0.35) * 100.0), 2) if sensor == "VNIR" and fin.size else np.nan,
            })

    return rows_out, boundary_profiles


def verify_jpg_band_correlations() -> Dict[str, Any]:
    """Verify exact default-band correlations for VNIR and SWIR JPGs."""
    res: Dict[str, Any] = {}

    # VNIR
    vnir_grp = DATA_ROOT / "20210311VNIR" / "01_D"
    vhdr = parse_hdr(vnir_grp / "01_D.hdr")
    vcube = load_hyspex_bil(vnir_grp / "01_D.hyspex", vhdr)
    vjpg = np.asarray(Image.open(vnir_grp / "01_D.jpg")).astype(np.float64)
    def_v = vhdr.get("default_bands", [80, 52, 15])
    vwls = vhdr["wavelengths"]

    vnir_res: Dict[str, Any] = {
        "default_bands_hdr": def_v,
        "wavelengths_1based_nm": [round(float(vwls[b - 1]), 2) for b in def_v],
        "wavelengths_0based_nm": [round(float(vwls[b]), 2) for b in def_v],
        "comparisons": {},
    }
    for indexing, idxs in [("1_based (idx-1)", [b - 1 for b in def_v]), ("0_based (idx)", def_v)]:
        rgb = vcube[:, :, idxs].astype(np.float64)
        rgb_norm = np.zeros_like(rgb)
        for ch in range(3):
            p1, p99 = np.percentile(rgb[:, :, ch], [1, 99])
            rgb_norm[:, :, ch] = np.clip((rgb[:, :, ch] - p1) / max(1.0, p99 - p1) * 255.0, 0, 255)
        for sym in ("transpose", "rot90_ccw", "rot270_ccw (90CW)", "transpose_rot180 (anti-diag)"):
            cand = dihedral_variants(rgb_norm)[sym]
            r_all = float(np.corrcoef(cand.ravel(), vjpg.ravel())[0, 1])
            r_ch = [round(float(np.corrcoef(cand[:, :, c].ravel(), vjpg[:, :, c].ravel())[0, 1]), 4) for c in range(3)]
            vnir_res["comparisons"][f"{indexing}::{sym}"] = {
                "corr_rgb_all": round(r_all, 4),
                "corr_per_channel_RGB": r_ch,
            }
    res["VNIR_01_D"] = vnir_res

    # SWIR
    swir_grp = DATA_ROOT / "20210311SWIR" / "01_D"
    shdr = parse_hdr(swir_grp / "01_D.hdr")
    scube = load_hyspex_bil(swir_grp / "01_D.hyspex", shdr)
    sjpg = np.asarray(Image.open(swir_grp / "01_D.jpg")).astype(np.float64)
    def_s = shdr.get("default_bands", [80, 200, 45])
    swls = shdr["wavelengths"]

    swir_res: Dict[str, Any] = {
        "default_bands_hdr": def_s,
        "wavelengths_1based_nm": [round(float(swls[b - 1]), 2) for b in def_s],
        "comparisons": {},
    }
    band_candidates = {
        f"band_{def_s[0]}_1based ({swls[def_s[0]-1]:.1f}nm)": scube[:, :, def_s[0] - 1].astype(np.float64),
        f"band_{def_s[1]}_1based ({swls[def_s[1]-1]:.1f}nm)": scube[:, :, def_s[1] - 1].astype(np.float64),
        f"band_{def_s[2]}_1based ({swls[def_s[2]-1]:.1f}nm)": scube[:, :, def_s[2] - 1].astype(np.float64),
        f"band_{def_s[2]}_0based ({swls[def_s[2]]:.1f}nm)": scube[:, :, def_s[2]].astype(np.float64),
        "mean_3_default_bands_1based": scube[:, :, [b - 1 for b in def_s]].mean(axis=2).astype(np.float64),
    }
    for bname, b2d in band_candidates.items():
        p1, p99 = np.percentile(b2d, [1, 99])
        bn = np.clip((b2d - p1) / max(1.0, p99 - p1) * 255.0, 0, 255)
        for sym in ("rot90_ccw", "transpose", "rot270_ccw (90CW)", "transpose_rot180 (anti-diag)"):
            cand = dihedral_variants(bn)[sym]
            r = float(np.corrcoef(cand.ravel(), sjpg.ravel())[0, 1])
            swir_res["comparisons"][f"{bname}::{sym}"] = round(r, 4)
    res["SWIR_01_D"] = swir_res
    return res


def check_misplaced_payloads() -> Dict[str, Any]:
    checks = {}
    for label, p in [
        ("VNIR_31_G/32_G", DATA_ROOT / "20210311VNIR" / "31_G" / "32_G"),
        ("SWIR_18_G/18_D", DATA_ROOT / "20210311SWIR" / "18_G" / "18_D"),
    ]:
        hdr = parse_hdr(Path(f"{p}.hdr"))
        cube = load_hyspex_bil(Path(f"{p}.hyspex"), hdr)
        lmax = np.array([int(cube[r].max()) for r in range(cube.shape[0])])
        checks[label] = {
            "shape": list(cube.shape),
            "zero_lines_count": int(np.sum(lmax == 0)),
            "payload_valid_non_zero": bool(np.sum(lmax == 0) == 0),
        }
    return checks


def main() -> None:
    all_rows: List[Dict[str, Any]] = []
    profiles: Dict[str, Any] = {}

    for sensor, folder in [("VNIR", "20210311VNIR"), ("SWIR", "20210311SWIR")]:
        for gid in ("01_D", "01_G", "39_D"):
            rows, prof = analyze_offsets_for_group(sensor, folder, gid)
            all_rows.extend(rows)
            profiles[f"{sensor}_{gid}"] = prof

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "coordinate_offset_analysis.csv", index=False)

    jpg_verif = verify_jpg_band_correlations()
    misplaced_verif = check_misplaced_payloads()

    out = {
        "boundary_profiles_01D": {
            "VNIR_01_D": profiles["VNIR_01_D"],
            "SWIR_01_D": profiles["SWIR_01_D"],
            "VNIR_01_G": profiles["VNIR_01_G"],
            "VNIR_39_D": profiles["VNIR_39_D"],
        },
        "jpg_verification": jpg_verif,
        "misplaced_payloads": misplaced_verif,
    }
    (OUT_DIR / "offset_and_jpg_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Offset rows:", len(df))
    print(df[df["group_id"] == "01_D"][["sensor", "leaf", "row_offset_vs_1based", "pct_inside_visible_leaf_otsu", "top_rim_inside_pct", "top_minus1_outside_pct", "bot_rim_inside_pct", "bot_plus1_outside_pct", "index_mean"]].to_string(index=False))
    print("\nMisplaced payloads:", json.dumps(misplaced_verif, indent=2))
    print("\nJPG verification summary:", json.dumps(jpg_verif, indent=2))


if __name__ == "__main__":
    main()
