"""
Inspect:
1. Exact per-leaf CSV col1 min/max in VNIR (1..781?) and SWIR (1..307?) across all 14 groups.
2. Exact vertical leaf cross-sections (cube intensity & edge gradients vs col0-1) in VNIR & SWIR
   to see why y_csv - y_phys had +0.4px in VNIR and -0.5px in SWIR.
3. High-curvature / non-linear residual matching in VNIR (subtracting linear trend y(x) = a + b*x)
   so vertical bias & straight-line slope trade-off are completely eliminated!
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


def nonlinear_curvature_match(y_phys: np.ndarray, cp: dict, samples: int, flipped: bool, dc_range: range):
    """
    Compare ONLY non-linear leaf shape (residual after subtracting best linear line)
    plus leaf width profile w_csv vs w_phys — zero sensitivity to vertical row bias!
    """
    cols = cp["cols"]
    y_csv = cp["y_csv"]
    w_csv = cp["w_csv"]
    ok_c = np.isfinite(y_csv)
    # Linear detrend y_csv
    t_c = cols[ok_c].astype(np.float64)
    p_c = np.polyfit(t_c, y_csv[ok_c], 1)
    y_csv_nl = y_csv - np.polyval(p_c, cols.astype(np.float64))

    nl_rmses = []
    w_corrs = []
    for dc in dc_range:
        xs = (samples - cols) + dc if flipped else (cols - 1) + dc
        inb = (xs >= 0) & (xs < samples) & ok_c
        if np.sum(inb) < 20:
            nl_rmses.append(np.nan)
            w_corrs.append(np.nan)
            continue
        xs_i = xs[inb]
        yp = y_phys[xs_i]
        both = np.isfinite(yp)
        if np.sum(both) < 20:
            nl_rmses.append(np.nan)
            w_corrs.append(np.nan)
            continue
        t_p = cols[inb][both].astype(np.float64)
        p_p = np.polyfit(t_p, yp[both], 1)
        yp_nl = yp[both] - np.polyval(p_p, t_p)
        yc_nl = y_csv_nl[inb][both]
        nl_rmses.append(float(np.sqrt(np.mean((yc_nl - yp_nl) ** 2))))
        # Width correlation
        wp_sub = np.nan_to_num(w_csv[inb][both])
        # wait we don't have w_phys here unless passed
        w_corrs.append(0.0)
    return np.array(nl_rmses)


def main() -> None:
    print("=== 1. Per-leaf col1 [min..max] across all 14 groups ===")
    for sensor, sdir in (("VNIR", VNIR_DIR), ("SWIR", SWIR_DIR)):
        all_mins, all_maxs = [], []
        partial_leaves = []
        for gid in GROUPS:
            for lidx in (1, 2, 3):
                coords = load_leaf_csv(sdir / gid / f"{gid}_leaf{lidx}.csv")
                cmin, cmax = int(coords[:, 1].min()), int(coords[:, 1].max())
                all_mins.append(cmin)
                all_maxs.append(cmax)
                exp_max = 781 if sensor == "VNIR" else 307
                if cmin != 1 or cmax != exp_max:
                    partial_leaves.append(f"{gid}_L{lidx}:[{cmin}..{cmax}]")
        print(
            f"{sensor}: min(c1)={min(all_mins)}..{max(all_mins)}, "
            f"max(c1)={min(all_maxs)}..{max(all_maxs)}, "
            f"non-full-span leaves ({len(partial_leaves)}/42): {partial_leaves[:8]}"
        )

    print("\n=== 2. Vertical edge-profile check on VNIR 14_D, 01_G & SWIR 14_D, 43_D ===")
    for sensor, sdir, gid, dc_test, flipped in (
        ("VNIR", VNIR_DIR, "14_D", 103, False),
        ("VNIR", VNIR_DIR, "14_D", 113, False),
        ("VNIR", VNIR_DIR, "01_G", 103, False),
        ("SWIR", SWIR_DIR, "14_D", 0, True),
        ("SWIR", SWIR_DIR, "43_D", 0, True),
    ):
        gdir = sdir / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        # Check leaf 2 at mid-column
        coords = load_leaf_csv(gdir / f"{gid}_leaf2.csv")
        c_mid = int(np.median(coords[:, 1]))
        x_nat = (hdr["samples"] - c_mid + dc_test) if flipped else (c_mid - 1 + dc_test)
        rows_c = coords[coords[:, 1] == c_mid, 0] - 1  # col0 - 1
        r0, r1 = int(rows_c.min()), int(rows_c.max())
        pad = 4
        prof = gray[r0 - pad : r1 + pad + 1, x_nat]
        print(
            f"{sensor} {gid} L2 (c1={c_mid}, x={x_nat}, col0-1=[{r0}..{r1}]): "
            f"rows {r0-pad}..{r1+pad} gray = {[int(round(v)) for v in prof]}"
        )

    print("\n=== 3. Non-linear detrended curvature + width correlation in VNIR (dc=85..135) ===")
    vnir_dcs = range(85, 136)
    for gid in ("01_G", "01_D", "07_G", "08_D", "14_D", "29_G", "39_D", "43_D"):
        gdir = VNIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        nl_sq = np.zeros(len(vnir_dcs))
        w_corrs = np.zeros(len(vnir_dcs))
        for lidx in (1, 2, 3):
            coords = load_leaf_csv(gdir / f"{gid}_leaf{lidx}.csv")
            cp = extract_csv_profile(coords, min_count=3)
            pp = extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=14, min_width=3)
            nl_r = nonlinear_curvature_match(pp["y_phys"], cp, hdr["samples"], False, vnir_dcs)
            nl_sq += np.where(np.isfinite(nl_r), nl_r ** 2, 1e6)
            # Width correlation
            wc_list = []
            for dc in vnir_dcs:
                xs = (cp["cols"] - 1) + dc
                ok = (xs >= 0) & (xs < hdr["samples"]) & np.isfinite(cp["y_csv"])
                wp = pp["w_phys"][xs[ok]]
                wc = cp["w_csv"][ok]
                both = wp > 0
                if np.sum(both) > 20 and np.std(wp[both]) > 0.2 and np.std(wc[both]) > 0.2:
                    wc_list.append(float(np.corrcoef(wc[both], wp[both])[0, 1]))
                else:
                    wc_list.append(0.0)
            w_corrs += np.array(wc_list)
        nl_r_grp = np.sqrt(nl_sq / 3.0)
        w_corr_grp = w_corrs / 3.0
        bi_nl = int(np.argmin(nl_r_grp))
        bi_wc = int(np.argmax(w_corr_grp))
        print(
            f"VNIR {gid}: nl_best_dc={list(vnir_dcs)[bi_nl]} (nl_rmse={nl_r_grp[bi_nl]:.3f}, @113={nl_r_grp[list(vnir_dcs).index(113)]:.3f}) | "
            f"width_corr_best_dc={list(vnir_dcs)[bi_wc]} (w_r={w_corr_grp[bi_wc]:.3f}, @113={w_corr_grp[list(vnir_dcs).index(113)]:.3f})"
        )


if __name__ == "__main__":
    main()
