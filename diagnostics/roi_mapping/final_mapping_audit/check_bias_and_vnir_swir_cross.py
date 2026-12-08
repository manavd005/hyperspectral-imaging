"""
Test whether vertical bias in Otsu physical segmentation creates a (dy, dc) trade-off
on tilted leaves, and evaluate curvature-only (zero-mean / gradient-matched) dc in
VNIR and SWIR across all 14 groups. Also inspect VNIR vs SWIR physical scale ratio.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "diagnostics" / "roi_mapping"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspect_roi_geometry import load_hyspex_bil, parse_hdr  # noqa: E402
from run_geometric_evidence_audit import (  # noqa: E402
    GROUPS,
    SWIR_DIR,
    VNIR_DIR,
    extract_csv_profile,
    extract_physical_leaf_profile,
    load_leaf_csv,
)


def demeaned_curve_rmse(y_phys: np.ndarray, cp: dict, samples: int, flipped: bool, dc_range: range):
    cols = cp["cols"]
    y_csv = cp["y_csv"]
    w_csv = cp["w_csv"]
    csv_valid = np.isfinite(y_csv)
    rmses_raw = []
    rmses_dm = []
    biases = []
    for dc in dc_range:
        xs = (samples - cols) + dc if flipped else (cols - 1) + dc
        ok = (xs >= 0) & (xs < samples) & csv_valid
        if np.sum(ok) < 20:
            rmses_raw.append(np.nan)
            rmses_dm.append(np.nan)
            biases.append(np.nan)
            continue
        xs_i = xs[ok]
        yc = y_csv[ok]
        yp = y_phys[xs_i]
        both = np.isfinite(yp)
        if np.sum(both) < 20:
            rmses_raw.append(np.nan)
            rmses_dm.append(np.nan)
            biases.append(np.nan)
            continue
        diff = yc[both] - yp[both]
        b = float(np.mean(diff))
        biases.append(b)
        rmses_raw.append(float(np.sqrt(np.mean(diff ** 2))))
        rmses_dm.append(float(np.sqrt(np.mean((diff - b) ** 2))))
    return np.array(rmses_raw), np.array(rmses_dm), np.array(biases)


def main() -> None:
    print("=== VNIR: Raw vs Demeaned Curve-Shape RMSE across dc=[85..135] ===")
    vnir_dcs = range(85, 136)
    for gid in GROUPS:
        gdir = VNIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        raw_sq = np.zeros(len(vnir_dcs))
        dm_sq = np.zeros(len(vnir_dcs))
        biases = np.zeros(len(vnir_dcs))
        for lidx in (1, 2, 3):
            coords = load_leaf_csv(gdir / f"{gid}_leaf{lidx}.csv")
            cp = extract_csv_profile(coords, min_count=3)
            pp = extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=14, min_width=3)
            r_raw, r_dm, bs = demeaned_curve_rmse(pp["y_phys"], cp, hdr["samples"], False, vnir_dcs)
            raw_sq += np.where(np.isfinite(r_raw), r_raw ** 2, 1e6)
            dm_sq += np.where(np.isfinite(r_dm), r_dm ** 2, 1e6)
            biases += np.where(np.isfinite(bs), bs, 0.0)
        raw_r = np.sqrt(raw_sq / 3.0)
        dm_r = np.sqrt(dm_sq / 3.0)
        b_mean = biases / 3.0
        bi_raw = int(np.argmin(raw_r))
        bi_dm = int(np.argmin(dm_r))
        dc_raw = list(vnir_dcs)[bi_raw]
        dc_dm = list(vnir_dcs)[bi_dm]
        i113 = list(vnir_dcs).index(113)
        print(
            f"VNIR {gid}: raw_best={dc_raw:3d} (rmse={raw_r[bi_raw]:.3f}, bias={b_mean[bi_raw]:+.2f}) | "
            f"dm_best={dc_dm:3d} (dm_rmse={dm_r[bi_dm]:.3f}) | "
            f"@113: raw={raw_r[i113]:.3f}, dm={dm_r[i113]:.3f}, bias={b_mean[i113]:+.2f}"
        )

    print("\n=== SWIR: Raw vs Demeaned Curve-Shape RMSE across dc=[-13..0] ===")
    swir_dcs = range(-13, 1)
    for gid in GROUPS:
        gdir = SWIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        raw_sq = np.zeros(len(swir_dcs))
        dm_sq = np.zeros(len(swir_dcs))
        biases = np.zeros(len(swir_dcs))
        for lidx in (1, 2, 3):
            coords = load_leaf_csv(gdir / f"{gid}_leaf{lidx}.csv")
            cp = extract_csv_profile(coords, min_count=1)
            pp = extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=5, min_width=1)
            r_raw, r_dm, bs = demeaned_curve_rmse(pp["y_phys"], cp, hdr["samples"], True, swir_dcs)
            raw_sq += np.where(np.isfinite(r_raw), r_raw ** 2, 1e6)
            dm_sq += np.where(np.isfinite(r_dm), r_dm ** 2, 1e6)
            biases += np.where(np.isfinite(bs), bs, 0.0)
        raw_r = np.sqrt(raw_sq / 3.0)
        dm_r = np.sqrt(dm_sq / 3.0)
        b_mean = biases / 3.0
        bi_raw = int(np.argmin(raw_r))
        bi_dm = int(np.argmin(dm_r))
        dc_raw = list(swir_dcs)[bi_raw]
        dc_dm = list(swir_dcs)[bi_dm]
        i0 = list(swir_dcs).index(0)
        im6 = list(swir_dcs).index(-6)
        im13 = list(swir_dcs).index(-13)
        print(
            f"SWIR {gid}: raw_best={dc_raw:3d} (rmse={raw_r[bi_raw]:.3f}, bias={b_mean[bi_raw]:+.2f}) | "
            f"dm_best={dc_dm:3d} (dm_rmse={dm_r[bi_dm]:.3f}) | "
            f"dm@-13={dm_r[im13]:.3f}, dm@-6={dm_r[im6]:.3f}, dm@0={dm_r[i0]:.3f}, bias@0={b_mean[i0]:+.2f}"
        )


if __name__ == "__main__":
    main()
