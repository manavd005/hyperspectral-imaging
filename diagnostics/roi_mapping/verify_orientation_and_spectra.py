"""
Deep Quantitative Verification of:
1. .hyspex cube vs .jpg orientation (testing all 8 dihedral orientations against default bands).
2. 0-based vs 1-based indexing and exact leaf spectra inside CSV coordinates (VNIR & SWIR).
3. Multi-group consistency check across 01_D, 01_G, 02_D, 14_G.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr

DATA_ROOT = Path("minor project data")


def dihedral_variants(arr: np.ndarray) -> dict[str, np.ndarray]:
    """Return all 8 dihedral symmetries of a 2D or (H, W, C) array."""
    return {
        "orig": arr,
        "rot90_ccw": np.rot90(arr, k=1, axes=(0, 1)),
        "rot180": np.rot90(arr, k=2, axes=(0, 1)),
        "rot270_ccw (90CW)": np.rot90(arr, k=3, axes=(0, 1)),
        "flipUD": np.flipud(arr),
        "flipLR": np.fliplr(arr),
        "transpose": np.transpose(arr, (1, 0, 2) if arr.ndim == 3 else (1, 0)),
        "transpose_rot180 (anti-diag)": np.rot90(np.transpose(arr, (1, 0, 2) if arr.ndim == 3 else (1, 0)), k=2, axes=(0, 1)),
    }


def match_cube_to_jpg(cube: np.ndarray, hdr: dict, jpg_arr: np.ndarray) -> dict:
    """Compare cube's default_bands RGB (and grayscale mean) against .jpg under all 8 symmetries."""
    def_bands = hdr.get("default_bands", [0, 1, 2])
    # Try both 1-based and 0-based default_bands
    rgb_1b = cube[:, :, [b - 1 for b in def_bands]].astype(np.float64)
    rgb_0b = cube[:, :, def_bands].astype(np.float64)
    jpg_f = jpg_arr.astype(np.float64)

    results = {}
    for bname, rgb in [("default_bands_1based", rgb_1b), ("default_bands_0based", rgb_0b)]:
        norm_rgb = np.zeros_like(rgb)
        for ch in range(3):
            p2, p98 = np.percentile(rgb[:, :, ch], [1, 99])
            if p98 > p2:
                norm_rgb[:, :, ch] = np.clip((rgb[:, :, ch] - p2) / (p98 - p2) * 255.0, 0, 255)
        for vname, var in dihedral_variants(norm_rgb).items():
            if var.shape != jpg_f.shape:
                continue
            corr_all = float(np.corrcoef(var.ravel(), jpg_f.ravel())[0, 1])
            corr_gray = float(np.corrcoef(var.mean(axis=2).ravel(), jpg_f.mean(axis=2).ravel())[0, 1])
            results[f"{bname}::{vname}"] = {
                "corr_rgb": round(corr_all, 4),
                "corr_gray": round(corr_gray, 4),
            }
    return results


def inspect_csv_bounds_across_groups(folder: str) -> dict:
    p = DATA_ROOT / folder
    summary = {}
    for grp in sorted([d for d in p.iterdir() if d.is_dir()])[:8]:
        csvs = sorted(grp.glob("*_leaf*.csv"))
        hdrs = sorted(grp.glob("*.hdr"))
        if not hdrs:
            continue
        hdr = parse_hdr(hdrs[0])
        jpgs = sorted(grp.glob("*.jpg"))
        jpg_wh = Image.open(jpgs[0]).size if jpgs else None
        leaf_stats = {}
        for c in csvs:
            arr = np.loadtxt(c, delimiter=",", dtype=np.int64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            leaf_stats[c.name] = {
                "n": int(len(arr)),
                "c0_minmax": [int(arr[:, 0].min()), int(arr[:, 0].max())],
                "c1_minmax": [int(arr[:, 1].min()), int(arr[:, 1].max())],
            }
        summary[grp.name] = {
            "hdr_lines_samples": [hdr["lines"], hdr["samples"]],
            "jpg_wh": list(jpg_wh) if jpg_wh else None,
            "leaves": leaf_stats,
        }
    return summary


def main() -> None:
    out = {}
    for sensor, folder in [("VNIR", "20210311VNIR"), ("SWIR", "20210311SWIR")]:
        grp = DATA_ROOT / folder / "01_D"
        hdr = parse_hdr(grp / "01_D.hdr")
        cube = load_hyspex_bil(grp / "01_D.hyspex", hdr)
        jpg = np.asarray(Image.open(grp / "01_D.jpg"))
        wls = hdr["wavelengths"]

        jpg_match = match_cube_to_jpg(cube, hdr, jpg)

        # Inspect mean spectra of CSV pixels vs background pixels
        # Using 0-based (c0, c1) vs 1-based (c0-1, c1-1)
        leaf_spectra_summary = {}
        H, W, B = cube.shape
        all_leaf_mask = np.zeros((H, W), dtype=bool)
        for lname in ["01_D_leaf1.csv", "01_D_leaf2.csv", "01_D_leaf3.csv"]:
            coords = np.loadtxt(grp / lname, delimiter=",", dtype=np.int64)
            rr = coords[:, 0] - 1
            cc = coords[:, 1] - 1
            all_leaf_mask[rr, cc] = True
            spec = cube[rr, cc, :].astype(np.float64)
            # Check edge pixels at col1 == 1 and col1 == max
            edge_min = coords[coords[:, 1] == coords[:, 1].min()]
            edge_max = coords[coords[:, 1] == coords[:, 1].max()]
            leaf_spectra_summary[lname] = {
                "mean_spectrum_min_max": [round(float(spec.mean(axis=0).min()), 1), round(float(spec.mean(axis=0).max()), 1)],
                "spec_at_key_wls": {
                    f"{wls[idx]:.1f}nm": round(float(spec[:, idx].mean()), 1)
                    for idx in [10, 50, 100, 150, 200] if idx < B
                },
                "count_at_c1_min": int(len(edge_min)),
                "count_at_c1_max": int(len(edge_max)),
                "c1_min_val": int(coords[:, 1].min()),
                "c1_max_val": int(coords[:, 1].max()),
            }

        bg_spec = cube[~all_leaf_mask].astype(np.float64)
        # Check where bright objects / leaves are in the cube (exclude data_ignore_value or saturated)
        mean_cube_img = cube.mean(axis=2)
        col1_profile = mean_cube_img.mean(axis=0)  # length W (samples)
        row_profile = mean_cube_img.mean(axis=1)   # length H (lines)

        out[sensor] = {
            "cube_shape": [H, W, B],
            "jpg_shape_hwc": list(jpg.shape),
            "jpg_orientation_correlations": jpg_match,
            "bg_mean_spec_at_key_wls": {
                f"{wls[idx]:.1f}nm": round(float(bg_spec[:, idx].mean()), 1)
                for idx in [10, 50, 100, 150, 200] if idx < B
            },
            "leaves": leaf_spectra_summary,
            "multi_group_check": inspect_csv_bounds_across_groups(folder),
        }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
