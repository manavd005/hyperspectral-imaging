"""
Final Evidence Audit: NDVI-Independent Geometric & Structural Proof for
VNIR and SWIR Coordinate Transformations on the Wheat Septoria Dataset.

Measures pure spatial/structural alignment (panchromatic gray intensity,
horizontal row-profile correlation, leaf centerline y(x), demeaned curve-shape
RMSE, leaf width w(x), width correlation, tray fixture landmarks, and JPG
orientation equivalence) across 14 representative VNIR and SWIR groups without
optimizing NDVI or vegetation indices.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
DIAG_DIR = REPO_ROOT / "diagnostics" / "roi_mapping"
sys.path.insert(0, str(DIAG_DIR))

from inspect_roi_geometry import load_hyspex_bil, parse_hdr  # noqa: E402

DATA_ROOT = REPO_ROOT / "minor project data"
VNIR_DIR = DATA_ROOT / "20210311VNIR"
SWIR_DIR = DATA_ROOT / "20210311SWIR"
OUT_DIR = Path(__file__).resolve().parent

GROUPS = [
    "01_G",
    "01_D",
    "03_G",
    "05_D",
    "07_G",
    "08_D",
    "12_D",
    "14_D",
    "29_G",
    "34_G",
    "37_D",
    "39_D",
    "43_D",
    "48_D",
]


def load_leaf_csv(csv_path: Path) -> np.ndarray:
    """Load (col0, col1) integer coordinates from a leaf ROI CSV."""
    rows: List[Tuple[int, int]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 2:
                continue
            try:
                r = int(float(parts[0]))
                c = int(float(parts[1]))
            except ValueError:
                continue
            rows.append((r, c))
    return np.asarray(rows, dtype=np.int32)


def otsu_threshold(values: np.ndarray) -> float:
    """Pure grayscale Otsu threshold (no spectral indices)."""
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 0.0
    lo, hi = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.0))
    if hi <= lo:
        return lo
    hist, bin_edges = np.histogram(np.clip(vals, lo, hi), bins=256, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    var_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(centers[idx])


def extract_physical_leaf_profile(
    gray_img: np.ndarray,
    r_min_0b: int,
    r_max_0b: int,
    pad_rows: int = 12,
    min_width: int = 3,
) -> Dict[str, Any]:
    """Extract physical leaf centerline y_phys(x) and width w_phys(x) from gray intensity."""
    H, W = gray_img.shape
    y0 = max(0, r_min_0b - pad_rows)
    y1 = min(H, r_max_0b + pad_rows + 1)
    strip = gray_img[y0:y1, :]

    border = np.concatenate([strip[:4, :], strip[-4:, :]], axis=0)
    bg_med = float(np.median(border))
    thr = max(otsu_threshold(strip), bg_med * 1.35)

    mask = strip > thr
    y_phys = np.full(W, np.nan, dtype=np.float64)
    w_phys = np.zeros(W, dtype=np.float64)
    strip_mid = 0.5 * (y1 - y0)

    for x in range(W):
        col_mask = mask[:, x]
        ys = np.where(col_mask)[0]
        if ys.size < min_width:
            continue
        splits = np.where(np.diff(ys) > 2)[0] + 1
        runs = np.split(ys, splits)
        best_run = max(
            runs,
            key=lambda r: (len(r) >= min_width, -abs(np.mean(r) - strip_mid), len(r)),
        )
        if len(best_run) < min_width:
            continue
        if best_run[0] == 0 and best_run[-1] == (y1 - y0 - 1):
            continue
        w = float(best_run[-1] - best_run[0] + 1.0)
        weights = np.maximum(strip[best_run, x] - bg_med, 1e-6)
        yc = y0 + float(np.sum(best_run * weights) / np.sum(weights))
        y_phys[x] = yc
        w_phys[x] = w

    return {"y_phys": y_phys, "w_phys": w_phys, "strip_y0": y0, "strip_y1": y1}


def extract_csv_profile(coords: np.ndarray, min_count: int = 2) -> Dict[str, Any]:
    """Compute CSV centerline y_csv(col1), width w_csv(col1), and column bounds."""
    col0 = coords[:, 0]
    col1 = coords[:, 1]
    c_min, c_max = int(col1.min()), int(col1.max())
    cols = np.arange(c_min, c_max + 1, dtype=np.int32)
    y_csv = np.full(cols.shape, np.nan, dtype=np.float64)
    w_csv = np.zeros(cols.shape, dtype=np.float64)

    order = np.argsort(col1)
    c_sorted = col1[order]
    r_sorted = (col0[order] - 1).astype(np.float64)
    uniq_c, start_idx = np.unique(c_sorted, return_index=True)
    splits = np.split(r_sorted, start_idx[1:])

    for uc, rs in zip(uniq_c, splits):
        if rs.size < min_count:
            continue
        idx = int(uc - c_min)
        y_csv[idx] = float(np.mean(rs))
        w_csv[idx] = float(rs.max() - rs.min() + 1.0)

    valid = np.isfinite(y_csv)
    return {
        "c_min": c_min,
        "c_max": c_max,
        "cols": cols,
        "y_csv": y_csv,
        "w_csv": w_csv,
        "r_min_0b": int(col0.min() - 1),
        "r_max_0b": int(col0.max() - 1),
        "y_std": float(np.nanstd(y_csv[valid])) if np.any(valid) else 0.0,
        "w_std": float(np.nanstd(w_csv[valid])) if np.any(valid) else 0.0,
    }


def verify_row_alignment(
    gray_img: np.ndarray, leaf_coords_list: List[np.ndarray], dr_range: range
) -> Dict[str, Any]:
    """Independently verify cube_row = col0 - 1 via broadband vertical profile correlation."""
    H, W = gray_img.shape
    c0, c1 = int(0.2 * W), int(0.8 * W)
    sub = gray_img[:, c0:c1]
    tray_floor = np.percentile(sub, 20.0)
    prof_phys = np.mean(np.maximum(sub - tray_floor, 0.0), axis=1)

    prof_csv = np.zeros(H, dtype=np.float64)
    for coords in leaf_coords_list:
        rows_0b = coords[:, 0] - 1
        valid = (rows_0b >= 0) & (rows_0b < H)
        vals, counts = np.unique(rows_0b[valid], return_counts=True)
        prof_csv[vals] += counts

    nz = np.where(prof_csv > 0)[0]
    r_lo = max(0, int(nz.min()) - 30)
    r_hi = min(H, int(nz.max()) + 30)

    best_dr = 0
    best_corr = -1.0
    corr_at_0 = 0.0
    p_phys_win = prof_phys[r_lo:r_hi]
    p_phys_norm = p_phys_win - np.mean(p_phys_win)

    for dr in dr_range:
        shifted = np.roll(prof_csv, dr)[r_lo:r_hi]
        s_norm = shifted - np.mean(shifted)
        denom = float(np.linalg.norm(p_phys_norm) * np.linalg.norm(s_norm))
        r = float(np.dot(p_phys_norm, s_norm) / denom) if denom > 0 else 0.0
        if dr == 0:
            corr_at_0 = r
        if r > best_corr:
            best_corr = r
            best_dr = dr

    return {
        "best_dr": int(best_dr),
        "best_row_corr": round(best_corr, 4),
        "row_corr_at_dr0": round(corr_at_0, 4),
    }


def evaluate_offset_grid(
    y_phys: np.ndarray,
    w_phys: np.ndarray,
    csv_prof: Dict[str, Any],
    samples: int,
    flipped: bool,
    dc_range: range,
) -> Dict[str, np.ndarray]:
    """Evaluate raw RMSE_y, demeaned shape RMSE_dm, bias, corr_y, width RMSE/corr, overlap."""
    cols = csv_prof["cols"]
    y_csv = csv_prof["y_csv"]
    w_csv = csv_prof["w_csv"]
    csv_valid = np.isfinite(y_csv)

    n = len(dc_range)
    rmse_y = np.full(n, np.nan, dtype=np.float64)
    rmse_dm = np.full(n, np.nan, dtype=np.float64)
    bias_y = np.full(n, np.nan, dtype=np.float64)
    corr_y = np.full(n, np.nan, dtype=np.float64)
    rmse_w = np.full(n, np.nan, dtype=np.float64)
    corr_w = np.full(n, np.nan, dtype=np.float64)
    overlap_frac = np.zeros(n, dtype=np.float64)

    n_csv_valid = max(1, int(np.sum(csv_valid)))

    for idx, dc in enumerate(dc_range):
        xs = (samples - cols) + dc if flipped else (cols - 1) + dc
        in_bounds = (xs >= 0) & (xs < samples) & csv_valid
        if np.sum(in_bounds) < max(10, int(0.5 * n_csv_valid)):
            continue
        xs_in = xs[in_bounds]
        yc_in = y_csv[in_bounds]
        wc_in = w_csv[in_bounds]

        yp_in = y_phys[xs_in]
        wp_in = w_phys[xs_in]
        both = np.isfinite(yp_in)
        overlap_frac[idx] = float(np.sum(both)) / float(np.sum(in_bounds))
        if np.sum(both) < max(10, int(0.5 * np.sum(in_bounds))):
            continue

        dy = yc_in[both] - yp_in[both]
        b = float(np.mean(dy))
        bias_y[idx] = b
        rmse_y[idx] = float(np.sqrt(np.mean(dy ** 2)))
        rmse_dm[idx] = float(np.sqrt(np.mean((dy - b) ** 2)))

        dw = wc_in[both] - wp_in[both]
        rmse_w[idx] = float(np.sqrt(np.mean(dw ** 2)))

        if np.std(yc_in[both]) > 0.25 and np.std(yp_in[both]) > 0.25:
            corr_y[idx] = float(np.corrcoef(yc_in[both], yp_in[both])[0, 1])
        if np.std(wc_in[both]) > 0.2 and np.std(wp_in[both]) > 0.2:
            corr_w[idx] = float(np.corrcoef(wc_in[both], wp_in[both])[0, 1])

    return {
        "rmse_y": rmse_y,
        "rmse_dm": rmse_dm,
        "bias_y": bias_y,
        "corr_y": corr_y,
        "rmse_w": rmse_w,
        "corr_w": corr_w,
        "overlap": overlap_frac,
    }


def verify_jpg_orientation(
    cube: np.ndarray, jpg_path: Path, hdr: Dict[str, Any], sensor: str
) -> Dict[str, Any]:
    """Check pixel correlation between .jpg preview and native cube."""
    jpg = np.asarray(Image.open(jpg_path), dtype=np.float64)
    if sensor == "VNIR":
        b_idx = [b - 1 for b in hdr["default_bands"]]
        cube_rgb = cube[:, :, b_idx].astype(np.float64).transpose(1, 0, 2)
        if cube_rgb.shape != jpg.shape:
            return {"jpg_shape": str(jpg.shape), "jpg_corr": np.nan}
        r = float(np.corrcoef(cube_rgb.ravel(), jpg.ravel())[0, 1])
        return {"jpg_shape": f"{jpg.shape[0]}x{jpg.shape[1]}x{jpg.shape[2]}", "jpg_corr": round(r, 4)}
    else:
        b = hdr["default_bands"][0] - 1
        band_img = cube[:, :, b].astype(np.float64)
        rot_k1 = np.rot90(band_img, k=1)
        if jpg.ndim == 3:
            jpg = jpg.mean(axis=2)
        r = float(np.corrcoef(rot_k1.ravel(), jpg.ravel())[0, 1]) if rot_k1.shape == jpg.shape else np.nan
        return {"jpg_shape": f"{jpg.shape[0]}x{jpg.shape[1]}", "jpg_corr": round(r, 4)}


def analyze_sensor_group(sensor: str, group_id: str) -> Dict[str, Any]:
    sensor_dir = VNIR_DIR if sensor == "VNIR" else SWIR_DIR
    gdir = sensor_dir / group_id
    hdr = parse_hdr(gdir / f"{group_id}.hdr")
    cube = load_hyspex_bil(gdir / f"{group_id}.hyspex", hdr)
    samples = hdr["samples"]
    gray_img = cube.mean(axis=2, dtype=np.float64)
    jpg_info = verify_jpg_orientation(cube, gdir / f"{group_id}.jpg", hdr, sensor)

    # Tray structural feature landmarks (independent of leaf masks)
    if sensor == "VNIR":
        col_max = np.percentile(gray_img[200:1250, :], 98, axis=0)
        tray_left = int(np.argmax(col_max[:240]))
        tray_right = 780 + int(np.argmax(col_max[780:]))
    else:
        col_max = np.percentile(gray_img[50:370, :], 98, axis=0)
        left_hi = np.where(col_max[:60] > np.median(col_max[80:240]) * 0.8)[0]
        right_hi = np.where(col_max[260:] > np.median(col_max[80:240]) * 0.8)[0]
        tray_left = int(left_hi[0]) if left_hi.size else -1
        tray_right = 260 + int(right_hi[-1]) if right_hi.size else -1

    leaf_coords: List[np.ndarray] = []
    csv_profs: List[Dict[str, Any]] = []
    phys_profs: List[Dict[str, Any]] = []
    min_w = 3 if sensor == "VNIR" else 1
    min_cnt = 3 if sensor == "VNIR" else 1
    pad_rows = 14 if sensor == "VNIR" else 5

    for leaf_idx in (1, 2, 3):
        coords = load_leaf_csv(gdir / f"{group_id}_leaf{leaf_idx}.csv")
        leaf_coords.append(coords)
        cp = extract_csv_profile(coords, min_count=min_cnt)
        pp = extract_physical_leaf_profile(
            gray_img, cp["r_min_0b"], cp["r_max_0b"], pad_rows=pad_rows, min_width=min_w
        )
        csv_profs.append(cp)
        phys_profs.append(pp)

    row_check = verify_row_alignment(
        gray_img, leaf_coords, range(-20, 21) if sensor == "VNIR" else range(-10, 11)
    )

    c_mins = [cp["c_min"] for cp in csv_profs]
    c_maxs = [cp["c_max"] for cp in csv_profs]

    if sensor == "VNIR":
        dc_range = range(80, 141)
        alt_dc_range = range(-150, 50)
        flipped_win = False
        fixed_dc = 113
    else:
        # Strictly inside-cube physically valid shifts where [1..307] stays within [0..319]
        dc_range = range(-13, 1)
        alt_dc_range = range(-15, 25)
        flipped_win = True
        fixed_dc = 0

    win_grids = [
        evaluate_offset_grid(pp["y_phys"], pp["w_phys"], cp, samples, flipped_win, dc_range)
        for cp, pp in zip(csv_profs, phys_profs)
    ]
    alt_grids = [
        evaluate_offset_grid(pp["y_phys"], pp["w_phys"], cp, samples, not flipped_win, alt_dc_range)
        for cp, pp in zip(csv_profs, phys_profs)
    ]

    mean_rmse_y = np.sqrt(np.nanmean([g["rmse_y"] ** 2 for g in win_grids], axis=0))
    mean_rmse_dm = np.sqrt(np.nanmean([g["rmse_dm"] ** 2 for g in win_grids], axis=0))
    mean_rmse_w = np.sqrt(np.nanmean([g["rmse_w"] ** 2 for g in win_grids], axis=0))
    mean_bias_y = np.nanmean([g["bias_y"] for g in win_grids], axis=0)
    mean_ov = np.mean([g["overlap"] for g in win_grids], axis=0)

    elig = (mean_ov >= 0.85) & np.isfinite(mean_rmse_y)
    score_raw = np.where(elig, np.sqrt(mean_rmse_y ** 2 + 0.25 * mean_rmse_w ** 2), np.inf)
    score_dm = np.where(elig, mean_rmse_dm, np.inf)

    best_idx = int(np.argmin(score_raw))
    dm_best_idx = int(np.argmin(score_dm))
    fixed_idx = list(dc_range).index(fixed_dc)

    best_dc = list(dc_range)[best_idx]
    dm_best_dc = list(dc_range)[dm_best_idx]

    tol_px = 0.5 if sensor == "VNIR" else 0.3
    min_ry = float(mean_rmse_y[best_idx])
    near_dcs = [
        list(dc_range)[i]
        for i in range(len(dc_range))
        if elig[i] and mean_rmse_y[i] <= min_ry + tol_px
    ]

    corrs_y_best = [float(g["corr_y"][best_idx]) for g in win_grids if np.isfinite(g["corr_y"][best_idx])]
    corrs_w_best = [float(g["corr_w"][best_idx]) for g in win_grids if np.isfinite(g["corr_w"][best_idx])]
    corrs_y_fixed = [float(g["corr_y"][fixed_idx]) for g in win_grids if np.isfinite(g["corr_y"][fixed_idx])]

    alt_rmse_y = np.sqrt(np.nanmean([g["rmse_y"] ** 2 for g in alt_grids], axis=0))
    alt_ov = np.mean([g["overlap"] for g in alt_grids], axis=0)
    alt_elig = (alt_ov >= 0.70) & np.isfinite(alt_rmse_y)
    if np.any(alt_elig):
        ai = int(np.argmin(np.where(alt_elig, alt_rmse_y, np.inf)))
        alt_best_rmse = round(float(alt_rmse_y[ai]), 3)
        alt_corrs = [float(g["corr_y"][ai]) for g in alt_grids if np.isfinite(g["corr_y"][ai])]
        alt_best_corr = round(float(np.mean(alt_corrs)), 4) if alt_corrs else np.nan
    else:
        alt_best_rmse = np.nan
        alt_best_corr = np.nan

    if sensor == "VNIR":
        crop_start = (min(c_mins) - 1) + best_dc
        crop_end = (max(c_maxs) - 1) + best_dc
        orient_label = "identity (col1 - 1 + dc)"
    else:
        crop_start = (samples - max(c_maxs)) + dm_best_dc
        crop_end = (samples - min(c_mins)) + dm_best_dc
        orient_label = "flipped (320 - col1 + dc)"

    return {
        "sensor": sensor,
        "group_id": group_id,
        "samples": samples,
        "lines": hdr["lines"],
        "jpg_shape": jpg_info["jpg_shape"],
        "jpg_corr": jpg_info["jpg_corr"],
        "row_best_dr": row_check["best_dr"],
        "row_corr_dr0": row_check["row_corr_at_dr0"],
        "csv_cmin": min(c_mins),
        "csv_cmax": max(c_maxs),
        "max_leaf_y_std": round(max(cp["y_std"] for cp in csv_profs), 2),
        "max_leaf_w_std": round(max(cp["w_std"] for cp in csv_profs), 2),
        "orientation_winner": orient_label,
        "best_dc": best_dc,
        "dm_best_dc": dm_best_dc,
        "dc_tol_band_min": min(near_dcs) if near_dcs else best_dc,
        "dc_tol_band_max": max(near_dcs) if near_dcs else best_dc,
        "best_rmse_y_px": round(float(mean_rmse_y[best_idx]), 3),
        "best_rmse_dm_px": round(float(mean_rmse_dm[dm_best_idx]), 3),
        "best_bias_y_px": round(float(mean_bias_y[best_idx]), 3),
        "best_rmse_w_px": round(float(mean_rmse_w[best_idx]), 3),
        "best_corr_y": round(float(np.mean(corrs_y_best)), 4) if corrs_y_best else np.nan,
        "best_corr_w": round(float(np.mean(corrs_w_best)), 4) if corrs_w_best else np.nan,
        "fixed_ref_dc": fixed_dc,
        "fixed_rmse_y_px": round(float(mean_rmse_y[fixed_idx]), 3),
        "fixed_rmse_dm_px": round(float(mean_rmse_dm[fixed_idx]), 3),
        "fixed_bias_y_px": round(float(mean_bias_y[fixed_idx]), 3),
        "fixed_corr_y": round(float(np.mean(corrs_y_fixed)), 4) if corrs_y_fixed else np.nan,
        "alt_orient_best_rmse_y_px": alt_best_rmse,
        "alt_orient_corr_y": alt_best_corr,
        "tray_landmark_left_x": tray_left,
        "tray_landmark_right_x": tray_right,
        "pred_crop_start_x": crop_start,
        "pred_crop_end_x": crop_end,
    }


def main() -> None:
    records: List[Dict[str, Any]] = []
    for sensor in ("VNIR", "SWIR"):
        print(f"\n=== Auditing {sensor} ({len(GROUPS)} groups) ===")
        for gid in GROUPS:
            rec = analyze_sensor_group(sensor, gid)
            records.append(rec)
            print(
                f"{sensor} {gid}: row_dr={rec['row_best_dr']} (r={rec['row_corr_dr0']}), "
                f"raw_dc={rec['best_dc']} [{rec['dc_tol_band_min']}..{rec['dc_tol_band_max']}], "
                f"dm_dc={rec['dm_best_dc']} (dm_rmse={rec['best_rmse_dm_px']}), "
                f"rmse_y={rec['best_rmse_y_px']} (fixed@{rec['fixed_ref_dc']}={rec['fixed_rmse_y_px']}), "
                f"corr_y={rec['best_corr_y']} vs alt={rec['alt_orient_corr_y']}, "
                f"w_corr={rec['best_corr_w']}, bias@fixed={rec['fixed_bias_y_px']:+.2f}"
            )

    csv_out = OUT_DIR / "transformation_evidence.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary: Dict[str, Any] = {}
    for sensor in ("VNIR", "SWIR"):
        sub = [r for r in records if r["sensor"] == sensor]
        dcs = [r["best_dc"] for r in sub]
        dm_dcs = [r["dm_best_dc"] for r in sub]
        corrs_w = [r["best_corr_w"] for r in sub if np.isfinite(r["best_corr_w"])]
        corrs_y = [r["best_corr_y"] for r in sub if np.isfinite(r["best_corr_y"])]
        alt_corrs = [r["alt_orient_corr_y"] for r in sub if np.isfinite(r["alt_orient_corr_y"])]
        alt_rmses = [
            r["alt_orient_best_rmse_y_px"]
            for r in sub
            if np.isfinite(r["alt_orient_best_rmse_y_px"])
        ]
        summary[sensor] = {
            "n_groups": len(sub),
            "jpg_corr_min": min(r["jpg_corr"] for r in sub),
            "jpg_corr_max": max(r["jpg_corr"] for r in sub),
            "row_dr_all": sorted(set(r["row_best_dr"] for r in sub)),
            "best_dc_range": [int(min(dcs)), int(max(dcs))],
            "best_dc_median": float(np.median(dcs)),
            "dm_best_dc_range": [int(min(dm_dcs)), int(max(dm_dcs))],
            "dm_best_dc_median": float(np.median(dm_dcs)),
            "best_rmse_y_mean": round(float(np.mean([r["best_rmse_y_px"] for r in sub])), 3),
            "fixed_rmse_y_mean": round(float(np.mean([r["fixed_rmse_y_px"] for r in sub])), 3),
            "best_rmse_dm_mean": round(float(np.mean([r["best_rmse_dm_px"] for r in sub])), 3),
            "fixed_rmse_dm_mean": round(float(np.mean([r["fixed_rmse_dm_px"] for r in sub])), 3),
            "fixed_bias_y_mean": round(float(np.mean([r["fixed_bias_y_px"] for r in sub])), 3),
            "win_corr_y_mean": round(float(np.mean(corrs_y)), 4) if corrs_y else None,
            "win_corr_w_mean": round(float(np.mean(corrs_w)), 4) if corrs_w else None,
            "alt_corr_y_mean": round(float(np.mean(alt_corrs)), 4) if alt_corrs else None,
            "alt_rmse_y_mean": round(float(np.mean(alt_rmses)), 3) if alt_rmses else None,
        }

    (OUT_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
