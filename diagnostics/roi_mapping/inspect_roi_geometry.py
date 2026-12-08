"""
Diagnostic Inspection Script for Wheat Septoria Leaf ROI Coordinate Mapping.

Strictly read-only with respect to original dataset files.
Inspects .hdr, .hyspex, .jpg, and _leaf*.csv for 01_D (and auxiliary checks)
to determine image dimensions, orientation, indexing conventions, and
spectral correspondence between CSV coordinates and actual leaf tissue.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ExifTags


DATA_ROOT = Path("minor project data")
OUT_DIR = Path("diagnostics/roi_mapping")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_hdr(hdr_path: Path) -> Dict[str, Any]:
    text = hdr_path.read_text(encoding="utf-8", errors="replace")
    meta: Dict[str, Any] = {}
    for key in ("samples", "lines", "bands", "header offset", "data type", "interleave", "byte order", "data ignore value"):
        m = re.search(rf"(?im)^\s*{re.escape(key)}\s*=\s*([^\r\n{{}}]+)", text)
        if m:
            val = m.group(1).strip()
            k = key.replace(" ", "_")
            try:
                meta[k] = int(val)
            except ValueError:
                meta[k] = val
    def_m = re.search(r"(?is)default bands\s*=\s*\{([^}]*)\}", text)
    if def_m:
        meta["default_bands"] = [int(x.strip()) for x in def_m.group(1).split(",") if x.strip()]
    wl_m = re.search(r"(?is)wavelength\s*=\s*\{([^}]*)\}", text)
    if wl_m:
        meta["wavelengths"] = np.array(
            [float(x.strip()) for x in wl_m.group(1).replace("\n", " ").split(",") if x.strip()],
            dtype=np.float64,
        )
    return meta


def load_hyspex_bil(hyspex_path: Path, hdr: Dict[str, Any]) -> np.ndarray:
    """Load ENVI BIL uint16 cube into shape (lines, samples, bands)."""
    lines = hdr["lines"]
    samples = hdr["samples"]
    bands = hdr["bands"]
    offset = hdr["header_offset"]
    dtype = np.dtype("<u2") if hdr.get("byte_order", 0) == 0 else np.dtype(">u2")

    raw = np.fromfile(hyspex_path, dtype=dtype, offset=offset)
    expected = lines * samples * bands
    if raw.size != expected:
        raise ValueError(f"{hyspex_path}: expected {expected} elements, got {raw.size}")

    # BIL layout: (lines, bands, samples) -> transpose to (lines, samples, bands)
    cube = raw.reshape((lines, bands, samples)).transpose(0, 2, 1)
    return cube


def inspect_jpg(jpg_path: Path) -> Dict[str, Any]:
    with Image.open(jpg_path) as im:
        exif = {}
        raw_exif = im.getexif()
        if raw_exif:
            for k, v in raw_exif.items():
                exif[ExifTags.TAGS.get(k, str(k))] = str(v)
        arr = np.asarray(im)
        return {
            "path": str(jpg_path),
            "mode": im.mode,
            "size_wh": im.size,  # (width, height)
            "shape_hwc": arr.shape,
            "exif": exif,
        }


def compute_veg_score(cube: np.ndarray, wls: np.ndarray, sensor: str) -> np.ndarray:
    """Compute a vegetation-contrast 2D map from the hyperspectral cube."""
    if sensor == "VNIR":
        # NDVI-like contrast: ~800nm vs ~670nm
        i_nir = int(np.argmin(np.abs(wls - 800.0)))
        i_red = int(np.argmin(np.abs(wls - 670.0)))
        nir = cube[:, :, i_nir].astype(np.float64)
        red = cube[:, :, i_red].astype(np.float64)
        denom = nir + red
        score = np.where(denom > 0, (nir - red) / denom, 0.0)
        return score
    else:
        # SWIR leaf water/cellulose contrast: e.g. ~1100nm (high leaf) vs ~1450nm (water absorption)
        i_high = int(np.argmin(np.abs(wls - 1100.0)))
        i_low = int(np.argmin(np.abs(wls - 1450.0)))
        hi = cube[:, :, i_high].astype(np.float64)
        lo = cube[:, :, i_low].astype(np.float64)
        denom = hi + lo
        score = np.where(denom > 0, (hi - lo) / denom, 0.0)
        return score


def main() -> None:
    report: Dict[str, Any] = {}

    for sensor, folder in [("VNIR", "20210311VNIR"), ("SWIR", "20210311SWIR")]:
        grp = DATA_ROOT / folder / "01_D"
        hdr = parse_hdr(grp / "01_D.hdr")
        cube = load_hyspex_bil(grp / "01_D.hyspex", hdr)
        jpg_info = inspect_jpg(grp / "01_D.jpg")
        wls = hdr["wavelengths"]
        veg_score = compute_veg_score(cube, wls, sensor)

        # Find where actual vegetation-like pixels are located in the cube
        if sensor == "VNIR":
            veg_mask = veg_score > 0.35
        else:
            veg_mask = veg_score > 0.25
        vy, vx = np.where(veg_mask)

        # Also inspect the JPG to see where green/bright pixels are
        jpg_arr = np.asarray(Image.open(grp / "01_D.jpg")).astype(np.float64)
        # Excess green or brightness against dark background
        if jpg_arr.ndim == 3:
            jpg_gray = jpg_arr.mean(axis=2)
            # Check background brightness in corners
            bg_corners = [jpg_arr[:20, :20].mean(), jpg_arr[:20, -20:].mean(), jpg_arr[-20:, :20].mean(), jpg_arr[-20:, -20:].mean()]
            fg_mask = jpg_gray > (np.median(bg_corners) + 25.0) if np.median(bg_corners) < 128 else jpg_gray < (np.median(bg_corners) - 25.0)
            jy, jx = np.where(fg_mask)
        else:
            jy, jx = np.array([]), np.array([])

        leaves_info = {}
        for leaf_name in ["01_D_leaf1.csv", "01_D_leaf2.csv", "01_D_leaf3.csv"]:
            lp = grp / leaf_name
            coords = np.loadtxt(lp, delimiter=",", dtype=np.int64)
            c0_min, c0_max = int(coords[:, 0].min()), int(coords[:, 0].max())
            c1_min, c1_max = int(coords[:, 1].min()), int(coords[:, 1].max())
            unique_rows = len(np.unique(coords, axis=0))

            # Test multiple candidate mappings onto cube (H, W) = (lines, samples)
            H, W, _ = cube.shape
            candidates = {
                "A_r=c0_c=c1 (0-based)": (coords[:, 0], coords[:, 1]),
                "A1_r=c0-1_c=c1-1 (1-based)": (coords[:, 0] - 1, coords[:, 1] - 1),
                "B_r=c1_c=c0 (0-based)": (coords[:, 1], coords[:, 0]),
                "B1_r=c1-1_c=c0-1 (1-based)": (coords[:, 1] - 1, coords[:, 0] - 1),
                "C_flipUD_r=H-c0_c=c1": (H - coords[:, 0], coords[:, 1] - 1),
                "D_flipLR_r=c0_c=W-c1": (coords[:, 0] - 1, W - coords[:, 1]),
                "E_rot180_r=H-c0_c=W-c1": (H - coords[:, 0], W - coords[:, 1]),
                "F_rot90CW_r=c1_c=W-c0": (coords[:, 1] - 1, W - coords[:, 0]),
                "G_rot90CCW_r=H-c1_c=c0": (H - coords[:, 1], coords[:, 0] - 1),
                "H_rot180_trans_r=H-c1_c=W-c0": (H - coords[:, 1], W - coords[:, 0]),
            }
            cand_stats = {}
            for cname, (rr, cc) in candidates.items():
                in_bounds = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                if np.all(in_bounds):
                    vals = veg_score[rr, cc]
                    frac_veg = float(np.mean(veg_mask[rr, cc]))
                    mean_score = float(np.mean(vals))
                    mean_spec_800 = float(np.mean(cube[rr, cc, int(np.argmin(np.abs(wls - (800.0 if sensor == 'VNIR' else 1100.0))))]))
                    cand_stats[cname] = {
                        "in_bounds": True,
                        "mean_veg_score": round(mean_score, 4),
                        "frac_in_veg_mask": round(frac_veg, 4),
                        "mean_nir_dn": round(mean_spec_800, 1),
                    }
                else:
                    cand_stats[cname] = {"in_bounds": False}

            leaves_info[leaf_name] = {
                "count": int(len(coords)),
                "unique_count": int(unique_rows),
                "col0_min_max": [c0_min, c0_max],
                "col1_min_max": [c1_min, c1_max],
                "candidates_on_cube": cand_stats,
            }

        report[sensor] = {
            "cube_shape": list(cube.shape),
            "default_bands": hdr.get("default_bands"),
            "data_ignore_value": hdr.get("data_ignore_value"),
            "cube_min_max": [int(cube.min()), int(cube.max())],
            "jpg_info": jpg_info,
            "jpg_fg_bbox_yx": [int(jy.min()), int(jy.max()), int(jx.min()), int(jx.max())] if jy.size else [],
            "cube_veg_pixel_count": int(len(vy)),
            "cube_veg_bbox_yx": [int(vy.min()), int(vy.max()), int(vx.min()), int(vx.max())] if vy.size else [],
            "leaves": leaves_info,
        }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
