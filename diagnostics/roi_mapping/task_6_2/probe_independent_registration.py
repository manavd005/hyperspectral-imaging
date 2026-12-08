"""
Exploratory diagnostic for Task 6.2 across all 77 VNIR and 95 SWIR clean groups:
Tests strictly disjoint fitting landmarks (Otsu centerline on fitting leaves)
vs validation landmarks (vertical intensity-gradient top/bottom leaf edges on
held-out validation leaf), plus ambiguity/identifiability and contamination risk.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.data.envi_loader import load_envi_cube
from src.datasets import REAL_WHEAT_SEPTORIA_DIR, audit_wheat_septoria_integrity
from src.datasets.wheat_septoria_coordinates import (
    _extract_broadband_leaf_centerline,
    _extract_csv_centerline,
    parse_leaf_coordinate_csv,
)


def extract_gradient_midpoint_and_edges(gray_img: np.ndarray, r_min_0b: int, r_max_0b: int, pad_rows: int, min_width: int):
    """Independent vertical edge-gradient boundary detector |d gray / dy| (not Otsu!)."""
    h, w = gray_img.shape
    y0 = max(0, r_min_0b - pad_rows)
    y1 = min(h, r_max_0b + pad_rows + 1)
    strip = gray_img[y0:y1, :]
    sh = strip.shape[0]
    y_mid = np.full(w, np.nan, dtype=np.float64)
    w_grad = np.zeros(w, dtype=np.float64)
    if sh < 6:
        return y_mid, w_grad

    # Vertical signed derivative dI/dy: positive jump at top leaf edge, negative drop at bottom leaf edge
    d_y = np.gradient(strip, axis=0)
    # Estimate interior dark tray threshold simply to confirm edge jump exceeds noise
    noise_scale = float(np.percentile(np.abs(d_y), 50.0)) + 1e-6
    mid_r = sh // 2

    for x in range(w):
        col_dy = d_y[:, x]
        top_slice = col_dy[:mid_r]
        bot_slice = col_dy[mid_r:]
        if top_slice.size == 0 or bot_slice.size == 0:
            continue
        it = int(np.argmax(top_slice))
        ib = mid_r + int(np.argmin(bot_slice))
        # Both positive top gradient and negative bottom gradient must be strong vs tray noise
        if top_slice[it] < 4.0 * noise_scale or (-col_dy[ib]) < 4.0 * noise_scale:
            continue
        width = float(ib - it)
        if width < min_width or width > sh - 2:
            continue
        y_mid[x] = y0 + 0.5 * (it + ib)
        w_grad[x] = width
    return y_mid, w_grad


def eval_curve(cols, y_csv, y_phys, native_w: int, flipped: bool, dc_vals):
    ok_c = np.isfinite(y_csv)
    rmses, max_errs, corrs, counts = [], [], [], []
    for dc in dc_vals:
        xs = (native_w - cols + dc) if flipped else ((cols - 1) + dc)
        inb = (xs >= 0) & (xs < native_w) & ok_c
        if np.sum(inb) < 20:
            rmses.append(np.nan)
            max_errs.append(np.nan)
            corrs.append(np.nan)
            counts.append(0)
            continue
        yp = y_phys[xs[inb]]
        yc = y_csv[inb]
        both = np.isfinite(yp)
        cnt = int(np.sum(both))
        counts.append(cnt)
        if cnt < max(20, int(0.4 * np.sum(inb))):
            rmses.append(np.nan)
            max_errs.append(np.nan)
            corrs.append(np.nan)
            continue
        abs_err = np.abs(yc[both] - yp[both])
        rmses.append(float(np.sqrt(np.mean(abs_err ** 2))))
        max_errs.append(float(np.max(abs_err)))
        corrs.append(float(np.corrcoef(yc[both], yp[both])[0, 1]) if (np.std(yc[both]) > 0.25 and np.std(yp[both]) > 0.25) else np.nan)
    return np.array(rmses), np.array(max_errs), np.array(corrs), np.array(counts)


def main():
    t0 = time.time()
    # Skip redundant full binary scan since Task 6.1 just audited exact zero/partial-zero groups
    integ = audit_wheat_septoria_integrity(REAL_WHEAT_SEPTORIA_DIR, scan_binary_payloads=False, dpi=-1)
    # Explicitly exclude known Task 6.1/Audit-2 zero/partial-zero VNIR G-side groups
    known_corrupt_vnir = {"09_G", "10_G", "13_G", "14_G", "15_G", "16_G", "19_G", "25_G"}

    stats = {"VNIR": [], "SWIR": []}
    for grp in integ.groups:
        if not grp.is_clean or grp.hdr_header is None:
            continue
        if grp.sensor == "VNIR" and grp.group_id in known_corrupt_vnir:
            continue

        s = grp.sensor
        flipped = (s == "SWIR")
        native_w = grp.hdr_header.samples
        native_h = grp.hdr_header.lines
        ann_w = 781 if s == "VNIR" else 307
        pad_r = 14 if s == "VNIR" else 5
        min_w = 3 if s == "VNIR" else 1
        min_cnt = 2 if s == "VNIR" else 1
        dc_vals = list(range(90, 126)) if s == "VNIR" else list(range(-13, 1))
        amb_margin = 10 if s == "VNIR" else 5

        parsed_list = []
        for ld in grp.leaf_diagnostics:
            p = parse_leaf_coordinate_csv(ld.csv_path, expected_max_row=native_h, expected_max_col=ann_w)
            cols, y_csv = _extract_csv_centerline(p.original_coords, -1, min_count=min_cnt)
            y_std = float(np.nanstd(y_csv))
            parsed_list.append((ld.leaf_num, p, cols, y_csv, y_std))

        if len(parsed_list) < 2:
            stats[s].append({"gid": grp.group_id, "n_leaves": len(parsed_list), "sufficient": False, "reason": "fewer_than_2_leaves"})
            continue

        # Sort by geometric variation descending: top leaf (+ optional 3rd) fit; 2nd most curved leaf held out for validation!
        ordered = sorted(parsed_list, key=lambda t: t[4], reverse=True)
        fit_items = [ordered[0]] + ([ordered[2]] if len(ordered) >= 3 else [])
        val_item = ordered[1]

        cube = load_envi_cube(Path(grp.folder_path) / f"{grp.group_id}.hyspex", hdr_path=grp.hdr_header.hdr_path, use_memmap=True)
        # Compute broadband gray image ONLY on required leaf row strips (10x less disk I/O)
        gray = np.zeros((native_h, native_w), dtype=np.float64)
        b_step = max(1, hdr_bands := cube.bands)
        b_step = max(1, hdr_bands // 16)
        for _, p, _, _, _ in parsed_list:
            y0 = max(0, int(p.original_coords[:, 0].min() - 1) - pad_r - 2)
            y1 = min(native_h, int(p.original_coords[:, 0].max() - 1) + pad_r + 3)
            gray[y0:y1, :] = cube.cube[y0:y1, :, ::b_step].mean(axis=2, dtype=np.float64)
        del cube

        # 1) Fit dc strictly on fit_items using Otsu centerline
        fit_sq = np.zeros(len(dc_vals))
        fit_n_valid = np.zeros(len(dc_vals), dtype=int)
        for lnum, p, cols, y_csv, _ in fit_items:
            r0, r1 = int(p.original_coords[:, 0].min() - 1), int(p.original_coords[:, 0].max() - 1)
            y_otsu = _extract_broadband_leaf_centerline(gray, r0, r1, pad_rows=pad_r, min_width=min_w)
            rm, _, _, cnts = eval_curve(cols, y_csv, y_otsu, native_w, flipped, dc_vals)
            fit_sq += np.where(np.isfinite(rm), rm ** 2, 1e6)
            fit_n_valid += cnts
        fit_rmse_curve = np.sqrt(fit_sq / len(fit_items))
        bi = int(np.argmin(fit_rmse_curve))
        dc_fit = dc_vals[bi]
        fit_rmse = float(fit_rmse_curve[bi])
        # Ambiguity: minimum RMSE outside |dc - dc_fit| >= amb_margin
        far_mask = np.array([abs(d - dc_fit) >= amb_margin for d in dc_vals])
        far_min_rmse = float(np.min(fit_rmse_curve[far_mask])) if np.any(far_mask) else fit_rmse
        fit_amb_delta = far_min_rmse - fit_rmse

        # 2) Validate strictly on held-out val_item using gradient edge landmarks
        _, pv, cols_v, y_csv_v, val_ystd = val_item
        r0v, r1v = int(pv.original_coords[:, 0].min() - 1), int(pv.original_coords[:, 0].max() - 1)
        y_grad_mid, w_grad = extract_gradient_midpoint_and_edges(gray, r0v, r1v, pad_rows=pad_r, min_width=min_w)
        v_rmses, v_maxs, v_corrs, v_cnts = eval_curve(cols_v, y_csv_v, y_grad_mid, native_w, flipped, dc_vals)

        val_rmse_at_fit = float(v_rmses[bi]) if np.isfinite(v_rmses[bi]) else np.nan
        val_max_at_fit = float(v_maxs[bi]) if np.isfinite(v_maxs[bi]) else np.nan
        val_corr_at_fit = float(v_corrs[bi]) if np.isfinite(v_corrs[bi]) else np.nan
        val_cnt_at_fit = int(v_cnts[bi])
        if np.any(np.isfinite(v_rmses)):
            v_bi = int(np.nanargmin(v_rmses))
            val_dc_best = dc_vals[v_bi]
            dc_gap = abs(dc_fit - val_dc_best)
            v_far = far_mask & np.isfinite(v_rmses)
            val_amb_delta = float(np.min(v_rmses[v_far]) - np.nanmin(v_rmses)) if np.any(v_far) else 0.0
        else:
            val_dc_best = None
            dc_gap = 999
            val_amb_delta = 0.0

        stats[s].append({
            "gid": grp.group_id,
            "n_leaves": len(parsed_list),
            "sufficient": True,
            "fit_dc": dc_fit,
            "fit_rmse": round(fit_rmse, 3),
            "fit_amb_delta": round(fit_amb_delta, 3),
            "fit_landmarks": int(fit_n_valid[bi]),
            "val_dc": val_dc_best,
            "dc_gap": dc_gap,
            "val_ystd": round(val_ystd, 2),
            "val_rmse": round(val_rmse_at_fit, 3) if np.isfinite(val_rmse_at_fit) else None,
            "val_max_err": round(val_max_at_fit, 3) if np.isfinite(val_max_at_fit) else None,
            "val_corr": round(val_corr_at_fit, 4) if np.isfinite(val_corr_at_fit) else None,
            "val_amb_delta": round(val_amb_delta, 3),
            "val_landmarks": val_cnt_at_fit,
        })

    for s in ("VNIR", "SWIR"):
        rows = [r for r in stats[s] if r.get("sufficient")]
        print(f"\n=== {s} ({len(stats[s])} clean groups, {len(rows)} with >=2 leaves) ===")
        for col in ("fit_amb_delta", "val_rmse", "val_max_err", "dc_gap", "val_amb_delta"):
            vals = [r[col] for r in rows if r[col] is not None]
            if vals:
                print(f"  {col}: min={min(vals):.3f}, median={np.median(vals):.3f}, p90={np.percentile(vals,90):.3f}, max={max(vals):.3f}")
        print("  sample rows:", json.dumps(rows[:5], indent=2))
    print(f"Elapsed: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
