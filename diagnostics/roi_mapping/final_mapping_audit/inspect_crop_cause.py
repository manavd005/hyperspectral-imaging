"""
Deep-dive geometric check:
1. Inspect exact leaf cross-sections, pen-mark troughs, tray clamp/holder edges,
   and 1st-derivative curvature matching in VNIR across best_dc=95..120.
2. Inspect SWIR within physically valid crop window dc in [-13, 0] and diagnose
   why 43_D / 48_D had larger RMSE_y (e.g., subpixel/integer dr or tray glare).
3. Test whether VNIR/SWIR CSVs share a physical scale/offset relationship with each other!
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
    evaluate_offset_grid,
    extract_csv_profile,
    extract_physical_leaf_profile,
    load_leaf_csv,
)


def inspect_vnir_landmarks() -> None:
    print("=== VNIR: Pen marks & physical tray features vs dc ===")
    # Check bright/dark horizontal intensity profiles along leaves and tray edges
    for gid in GROUPS:
        gdir = VNIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        # Use 550nm band (~index 39) for dark ink pen marks (high leaf-vs-ink contrast)
        wls = np.array(hdr["wavelengths"], dtype=float)
        b550 = int(np.argmin(np.abs(wls - 550.0)))
        img550 = cube[:, :, b550].astype(np.float64)
        gray = cube.mean(axis=2, dtype=np.float64)

        # Also check Spectralon panel row & x extent at top of image (rows 0..180)
        top_mean = gray[:180, :].mean(axis=0)
        bright_x = np.where(top_mean > 0.5 * top_mean.max())[0]
        spec_x0, spec_x1 = (int(bright_x[0]), int(bright_x[-1])) if bright_x.size else (-1, -1)

        # Evaluate dc via BOTH y_phys and dy_phys/dx (1st derivative curvature/kinks!)
        dc_range = range(70, 151)
        rmses_per_dc = []
        d_corrs_per_dc = []
        leaf_marks = []
        csv_spans = []

        profs = []
        for lidx in (1, 2, 3):
            coords = load_leaf_csv(gdir / f"{gid}_leaf{lidx}.csv")
            cp = extract_csv_profile(coords, min_count=3)
            pp = extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=14, min_width=3)
            # Extract 550nm intensity strictly along y_phys to see black pen marks cleanly
            y_p = pp["y_phys"]
            valid_x = np.where(np.isfinite(y_p))[0]
            marks_550 = []
            if valid_x.size > 40:
                p550 = np.array(
                    [
                        np.median(img550[max(0, int(round(y_p[x])) - 2) : int(round(y_p[x])) + 3, x])
                        if np.isfinite(y_p[x])
                        else np.nan
                        for x in range(hdr["samples"])
                    ]
                )
                xl, xr = int(valid_x[0]), int(valid_x[-1])
                seg = p550[xl : xr + 1].copy()
                bad = ~np.isfinite(seg)
                xs = np.arange(seg.size)
                seg[bad] = np.interp(xs[bad], xs[~bad], seg[~bad])
                # Local 61-px median baseline
                win = 61
                pad = np.pad(seg, win // 2, mode="edge")
                base = np.array([np.median(pad[i : i + win]) for i in range(seg.size)])
                drop = (base - seg) / np.maximum(base, 1.0)
                l_search = drop[: int(0.35 * seg.size)]
                r_search = drop[int(0.65 * seg.size) :]
                ml = xl + int(np.argmax(l_search)) if np.max(l_search) > 0.2 else -1
                mr = xl + int(0.65 * seg.size) + int(np.argmax(r_search)) if np.max(r_search) > 0.2 else -1
                marks_550 = (ml, mr)
            else:
                marks_550 = (-1, -1)
            leaf_marks.append(marks_550)
            csv_spans.append((cp["c_min"], cp["c_max"], cp["y_std"]))
            profs.append((cp, pp))

        # Check RMSE_y at dc = 100, 105, 110, 113, 120 + exact argmin dc
        group_rmse = np.zeros(len(dc_range))
        for cp, pp in profs:
            ry, _, _, ov = evaluate_offset_grid(pp["y_phys"], pp["w_phys"], cp, hdr["samples"], False, dc_range)
            group_rmse += np.where(np.isfinite(ry), ry ** 2, 1e6)
        group_rmse = np.sqrt(group_rmse / 3.0)
        best_i = int(np.argmin(group_rmse))
        best_dc = list(dc_range)[best_i]

        # Test specifically whether CSV pixels at best_dc lie INSIDE or OUTSIDE pen marks!
        mls = [m[0] for m in leaf_marks if m[0] >= 0]
        mrs = [m[1] for m in leaf_marks if m[1] >= 0]
        ml_med = int(np.median(mls)) if mls else -1
        mr_med = int(np.median(mrs)) if mrs else -1
        c1_min = min(s[0] for s in csv_spans)
        c1_max = max(s[1] for s in csv_spans)
        max_ystd = max(s[2] for s in csv_spans)

        # Print per-dc RMSE around [100, 105, 110, 113, 118]
        samples_dc = {d: round(float(group_rmse[list(dc_range).index(d)]), 3) for d in (98, 103, 108, 113, 118, 123)}
        print(
            f"{gid}: y_std_max={max_ystd:5.2f}, best_dc={best_dc:3d} (rmse={group_rmse[best_i]:.3f}), "
            f"rmse@dc={samples_dc}, marks550=({ml_med},{mr_med}), "
            f"crop_at_best=[{c1_min-1+best_dc}..{c1_max-1+best_dc}], spec=[{spec_x0}..{spec_x1}]"
        )


def inspect_swir_constrained() -> None:
    print("\n=== SWIR: Constrained dc in [-13, 0] + row shift diagnostic ===")
    for gid in GROUPS:
        gdir = SWIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        dc_valid = range(-13, 1)  # ONLY shifts keeping [1..307] inside [0..319]

        best_per_dr = {}
        for dr in (-1, 0, 1):
            sq_sum = np.zeros(len(dc_valid))
            corrs = []
            for lidx in (1, 2, 3):
                coords = load_leaf_csv(gdir / f"{gid}_leaf{lidx}.csv")
                # Shift col0 by dr temporarily to test subpixel/1-px row offset hypothesis
                coords_test = coords.copy()
                coords_test[:, 0] = coords_test[:, 0] + dr
                cp = extract_csv_profile(coords_test, min_count=1)
                pp = extract_physical_leaf_profile(gray, cp["r_min_0b"], cp["r_max_0b"], pad_rows=5, min_width=1)
                ry, cy, _, ov = evaluate_offset_grid(pp["y_phys"], pp["w_phys"], cp, hdr["samples"], True, dc_valid)
                sq_sum += np.where(np.isfinite(ry), ry ** 2, 1e6)
                corrs.append(cy)
            rmse_grp = np.sqrt(sq_sum / 3.0)
            bi = int(np.argmin(rmse_grp))
            bdc = list(dc_valid)[bi]
            c_vals = [float(c[bi]) for c in corrs if np.isfinite(c[bi])]
            best_per_dr[dr] = (bdc, round(float(rmse_grp[bi]), 3), round(float(np.mean(c_vals)), 3) if c_vals else np.nan)

        print(f"{gid}: dr=-1 -> {best_per_dr[-1]} | dr=0 -> {best_per_dr[0]} | dr=+1 -> {best_per_dr[1]}")


if __name__ == "__main__":
    inspect_vnir_landmarks()
    inspect_swir_constrained()
