"""
Multi-group Verification & Full Folder Integrity Check for 20210311VNIR and 20210311SWIR.
Checks JPG-to-cube orientation consistency and leaf ROI NDVI across multiple pots,
and catalogs any corrupt CSVs or misplaced files.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr
from verify_orientation_and_spectra import match_cube_to_jpg

DATA_ROOT = Path("minor project data")


def check_sample_groups(folder: str, sensor: str, group_names: list[str]) -> dict:
    res = {}
    for gname in group_names:
        grp = DATA_ROOT / folder / gname
        hdr_p = grp / f"{gname}.hdr"
        hys_p = grp / f"{gname}.hyspex"
        jpg_p = grp / f"{gname}.jpg"
        if not (hdr_p.exists() and hys_p.exists() and jpg_p.exists()):
            res[gname] = {"missing_core_file": True}
            continue
        hdr = parse_hdr(hdr_p)
        cube = load_hyspex_bil(hys_p, hdr)
        jpg = np.asarray(Image.open(jpg_p))
        wls = hdr["wavelengths"]

        if sensor == "VNIR":
            def_b = hdr.get("default_bands", [80, 52, 15])
            rgb = cube[:, :, [b - 1 for b in def_b]].astype(np.float64)
            norm_rgb = np.zeros_like(rgb)
            for ch in range(3):
                p1, p99 = np.percentile(rgb[:, :, ch], [1, 99])
                if p99 > p1:
                    norm_rgb[:, :, ch] = np.clip((rgb[:, :, ch] - p1) / (p99 - p1) * 255.0, 0, 255)
            corr_T = float(np.corrcoef(np.transpose(norm_rgb, (1, 0, 2)).ravel(), jpg.astype(np.float64).ravel())[0, 1])
            corr_rot = float(np.corrcoef(np.rot90(norm_rgb, k=1, axes=(0, 1)).ravel(), jpg.astype(np.float64).ravel())[0, 1])
            orient_info = {"corr_transpose": round(corr_T, 4), "corr_rot90_ccw": round(corr_rot, 4)}
        else:
            b45 = cube[:, :, 44].astype(np.float64)
            p1, p99 = np.percentile(b45, [1, 99])
            b45_n = np.clip((b45 - p1) / max(1.0, p99 - p1) * 255.0, 0, 255)
            corr_T = float(np.corrcoef(np.transpose(b45_n).ravel(), jpg.astype(np.float64).ravel())[0, 1])
            corr_rot = float(np.corrcoef(np.rot90(b45_n, k=1).ravel(), jpg.astype(np.float64).ravel())[0, 1])
            orient_info = {"corr_transpose": round(corr_T, 4), "corr_rot90_ccw": round(corr_rot, 4)}

        leaf_ndvis = {}
        for cp in sorted(grp.glob(f"{gname}_leaf*.csv")):
            try:
                pts = np.loadtxt(cp, delimiter=",", dtype=np.int64)
                rr, cc = pts[:, 0] - 1, pts[:, 1] - 1
                if sensor == "VNIR":
                    i_nir = int(np.argmin(np.abs(wls - 800.0)))
                    i_red = int(np.argmin(np.abs(wls - 670.0)))
                    nir = cube[rr, cc, i_nir].astype(np.float64)
                    red = cube[rr, cc, i_red].astype(np.float64)
                    ndvi = float(np.mean((nir - red) / np.maximum(1.0, nir + red)))
                    leaf_ndvis[cp.name] = {"n": int(len(pts)), "mean_ndvi": round(ndvi, 4)}
                else:
                    i_1260 = int(np.argmin(np.abs(wls - 1260.0)))
                    i_1450 = int(np.argmin(np.abs(wls - 1450.0)))
                    a = cube[rr, cc, i_1260].astype(np.float64)
                    b = cube[rr, cc, i_1450].astype(np.float64)
                    ndwi_like = float(np.mean((a - b) / np.maximum(1.0, a + b)))
                    leaf_ndvis[cp.name] = {"n": int(len(pts)), "mean_1260_1450_ratio": round(ndwi_like, 4)}
            except Exception as exc:
                leaf_ndvis[cp.name] = {"error": str(exc)[:80]}

        res[gname] = {
            "cube_shape": list(cube.shape),
            "jpg_shape": list(jpg.shape),
            "orientation": orient_info,
            "leaves": leaf_ndvis,
        }
    return res


def scan_folder_anomalies(folder: str) -> dict:
    p = DATA_ROOT / folder
    dirs = sorted([d for d in p.iterdir() if d.is_dir()])
    mismatched_prefix_files = []
    missing_jpg = []
    for d in dirs:
        if not (d / f"{d.name}.jpg").exists():
            missing_jpg.append(d.name)
        for f in d.iterdir():
            if f.is_file() and not f.name.startswith(".") and not f.name.startswith(d.name):
                mismatched_prefix_files.append(str(f))
    return {
        "group_dir_count": len(dirs),
        "missing_jpg_groups": missing_jpg,
        "mismatched_prefix_files": mismatched_prefix_files,
    }


def main() -> None:
    out = {
        "vnir_folder_anomalies": scan_folder_anomalies("20210311VNIR"),
        "swir_folder_anomalies": scan_folder_anomalies("20210311SWIR"),
        "vnir_multi_group": check_sample_groups("20210311VNIR", "VNIR", ["01_D", "01_G", "14_G", "39_D"]),
        "swir_multi_group": check_sample_groups("20210311SWIR", "SWIR", ["01_D", "01_G", "14_G", "39_D"]),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
