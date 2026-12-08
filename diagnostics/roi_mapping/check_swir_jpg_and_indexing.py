"""
Check:
1. SWIR .jpg vs .hyspex alignment across all 8 dihedral symmetries.
2. Global min/max of col0 and col1 across ALL leaf CSVs in 20210311VNIR and 20210311SWIR (0-based vs 1-based test).
3. Boundary pixel spectral differences for 0-based (c0, c1) vs 1-based (c0-1, c1-1) in 01_D.
4. Contiguity (connected components) of the leaf ROI masks.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr
from verify_orientation_and_spectra import dihedral_variants

DATA_ROOT = Path("minor project data")


def global_csv_scan(folder: str) -> dict:
    p = DATA_ROOT / folder
    c0_min_all, c0_max_all = 10**9, -1
    c1_min_all, c1_max_all = 10**9, -1
    zero_count_c0 = 0
    zero_count_c1 = 0
    total_csvs = 0
    non_contiguous_csvs = []
    unreadable_csvs = []

    for csv_path in sorted(p.rglob("*_leaf*.csv")):
        if csv_path.name.startswith("._"):
            unreadable_csvs.append((str(csv_path), "macOS AppleDouble ._ resource file"))
            continue
        try:
            arr = np.loadtxt(csv_path, delimiter=",", dtype=np.int64)
        except Exception as exc:
            unreadable_csvs.append((str(csv_path), str(exc)[:120]))
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        total_csvs += 1
        c0_min, c0_max = int(arr[:, 0].min()), int(arr[:, 0].max())
        c1_min, c1_max = int(arr[:, 1].min()), int(arr[:, 1].max())
        c0_min_all = min(c0_min_all, c0_min)
        c0_max_all = max(c0_max_all, c0_max)
        c1_min_all = min(c1_min_all, c1_min)
        c1_max_all = max(c1_max_all, c1_max)
        if c0_min == 0:
            zero_count_c0 += 1
        if c1_min == 0:
            zero_count_c1 += 1

        # Check 8-connected components in local bounding box
        rr = arr[:, 0] - c0_min
        cc = arr[:, 1] - c1_min
        box = np.zeros((c0_max - c0_min + 1, c1_max - c1_min + 1), dtype=bool)
        box[rr, cc] = True
        _, n_comp = label(box, structure=np.ones((3, 3), dtype=int))
        if n_comp > 1:
            non_contiguous_csvs.append((str(csv_path), int(n_comp)))

    return {
        "total_csvs": total_csvs,
        "unreadable_csvs": unreadable_csvs,
        "c0_global_minmax": [c0_min_all, c0_max_all],
        "c1_global_minmax": [c1_min_all, c1_max_all],
        "files_with_c0_zero": zero_count_c0,
        "files_with_c1_zero": zero_count_c1,
        "non_contiguous_count": len(non_contiguous_csvs),
        "non_contiguous_examples": non_contiguous_csvs[:5],
    }


def main() -> None:
    # 1. SWIR JPG vs cube alignment across all 8 dihedral symmetries
    swir_grp = DATA_ROOT / "20210311SWIR" / "01_D"
    swir_hdr = parse_hdr(swir_grp / "01_D.hdr")
    swir_cube = load_hyspex_bil(swir_grp / "01_D.hyspex", swir_hdr)
    swir_jpg = np.asarray(Image.open(swir_grp / "01_D.jpg")).astype(np.float64)

    # Try matching SWIR jpg against mean across bands and individual default bands
    def_b = swir_hdr.get("default_bands", [80, 200, 45])
    swir_reps = {
        "mean_all_bands": swir_cube.mean(axis=2).astype(np.float64),
        "default_bands_1based_mean": swir_cube[:, :, [b - 1 for b in def_b]].mean(axis=2).astype(np.float64),
        "band_80": swir_cube[:, :, 79].astype(np.float64),
        "band_45": swir_cube[:, :, 44].astype(np.float64),
        "band_200": swir_cube[:, :, 199].astype(np.float64),
    }
    swir_corr = {}
    for rname, rep in swir_reps.items():
        p1, p99 = np.percentile(rep, [1, 99])
        rep_clip = np.clip((rep - p1) / max(1.0, p99 - p1) * 255.0, 0, 255)
        swir_corr[rname] = {}
        for vname, var in dihedral_variants(rep_clip).items():
            if var.shape != swir_jpg.shape:
                continue
            c = float(np.corrcoef(var.ravel(), swir_jpg.ravel())[0, 1])
            swir_corr[rname][vname] = round(c, 4)

    # 2. Check VNIR band at c1=0 vs c1=1 vs c1=780 vs c1=781
    vnir_grp = DATA_ROOT / "20210311VNIR" / "01_D"
    vnir_hdr = parse_hdr(vnir_grp / "01_D.hdr")
    vnir_cube = load_hyspex_bil(vnir_grp / "01_D.hyspex", vnir_hdr)
    vnir_wls = vnir_hdr["wavelengths"]
    i_nir = int(np.argmin(np.abs(vnir_wls - 800.0)))
    i_red = int(np.argmin(np.abs(vnir_wls - 670.0)))

    # Inspect what is at col sample=0, sample=1, sample=780, sample=781, sample=850 along leaf1 rows
    l1 = np.loadtxt(vnir_grp / "01_D_leaf1.csv", delimiter=",", dtype=np.int64)
    l1_rows_0b = np.unique(l1[:, 0] - 1)
    sample_strip_ndvi = {}
    for s in [0, 1, 2, 100, 400, 779, 780, 781, 782, 850, 950]:
        nir = vnir_cube[l1_rows_0b, s, i_nir].astype(np.float64)
        red = vnir_cube[l1_rows_0b, s, i_red].astype(np.float64)
        ndvi = np.mean((nir - red) / np.maximum(1.0, nir + red))
        sample_strip_ndvi[str(s)] = {
            "mean_nir": round(float(nir.mean()), 1),
            "mean_red": round(float(red.mean()), 1),
            "mean_ndvi": round(float(ndvi), 4),
        }

    # Check if there is a white reference panel or holder at samples > 781 (VNIR) or > 307 (SWIR)
    vnir_sample_profile = vnir_cube[:, :, i_nir].mean(axis=0)
    swir_sample_profile = swir_cube[:, :, 50].mean(axis=0)

    out = {
        "swir_jpg_orientation_correlations": swir_corr,
        "vnir_global_csv_scan": global_csv_scan("20210311VNIR"),
        "swir_global_csv_scan": global_csv_scan("20210311SWIR"),
        "vnir_01D_leaf1_sample_boundary_profile": sample_strip_ndvi,
        "vnir_bright_samples_gt_781_mean_nir": round(float(vnir_sample_profile[781:].mean()), 1),
        "vnir_leaf_zone_samples_le_781_mean_nir": round(float(vnir_sample_profile[:781].mean()), 1),
        "swir_bright_samples_gt_307_mean_b50": round(float(swir_sample_profile[307:].mean()), 1),
        "swir_leaf_zone_samples_le_307_mean_b50": round(float(swir_sample_profile[:307].mean()), 1),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
