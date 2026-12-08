"""
Check whether physical tray landmarks (tray frame/tape/edges/pen marks) shift
between acquisitions in lockstep with per-image dc (e.g. VNIR 01_G ~103 vs 29_G ~133).
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "diagnostics" / "roi_mapping"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspect_roi_geometry import load_hyspex_bil, parse_hdr  # noqa: E402
from run_geometric_evidence_audit import GROUPS, SWIR_DIR, VNIR_DIR  # noqa: E402


def check_vnir_tray() -> None:
    print("=== VNIR tray horizontal profile & edge landmarks ===")
    for gid in ("01_G", "01_D", "07_G", "08_D", "14_D", "29_G", "34_G", "39_D", "43_D"):
        gdir = VNIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        # Check empty tray rows between leaves or bottom rows (1200..1350)
        # and Spectralon panel top/bottom edge rows (0..220)
        bot_prof = np.median(gray[1250:1360, :], axis=0)
        # Check where bright/dark transitions occur in column-wise max/std
        col_max = np.percentile(gray[200:1250, :], 98, axis=0)
        col_med = np.median(gray[200:1250, :], axis=0)
        # Check rows 0..220 Spectralon left/right edge or brightness drop
        top_med = np.median(gray[20:140, :], axis=0)
        # Check extreme left (0..200) and right (800..1024) of col_med (tray fixtures!)
        left_peak = int(np.argmax(col_max[:220]))
        right_peak = 800 + int(np.argmax(col_max[800:]))
        # Check where tray dark strip ends / bright foam or rail begins on left/right
        tray_left_hi = np.where(bot_prof[:250] > np.median(bot_prof[300:700]) * 1.5)[0]
        tray_right_hi = np.where(bot_prof[770:] > np.median(bot_prof[300:700]) * 1.5)[0]
        tl = f"{tray_left_hi[0]}..{tray_left_hi[-1]}" if tray_left_hi.size else "none"
        tr = f"{770+tray_right_hi[0]}..{770+tray_right_hi[-1]}" if tray_right_hi.size else "none"
        print(
            f"VNIR {gid}: bot_tray_bright L=[{tl}] R=[{tr}], "
            f"col_max_peak L={left_peak} R={right_peak}, "
            f"top_med[0,100,500,900,1023]={[int(top_med[c]) for c in (0,100,500,900,1023)]}"
        )


def check_swir_tray() -> None:
    print("\n=== SWIR tray horizontal profile & edge landmarks ===")
    for gid in ("01_G", "01_D", "07_G", "08_D", "14_D", "29_G", "34_G", "39_D", "43_D"):
        gdir = SWIR_DIR / gid
        hdr = parse_hdr(gdir / f"{gid}.hdr")
        cube = load_hyspex_bil(gdir / f"{gid}.hyspex", hdr)
        gray = cube.mean(axis=2, dtype=np.float64)
        bot_prof = np.median(gray[370:415, :], axis=0)
        col_max = np.percentile(gray[50:370, :], 98, axis=0)
        left_hi = np.where(col_max[:60] > np.median(col_max[80:240]) * 0.8)[0]
        right_hi = np.where(col_max[260:] > np.median(col_max[80:240]) * 0.8)[0]
        tray_l = np.where(bot_prof[:60] > np.median(bot_prof[80:240]) * 1.5)[0]
        tray_r = np.where(bot_prof[260:] > np.median(bot_prof[80:240]) * 1.5)[0]
        print(
            f"SWIR {gid}: bot_bright L={tray_l.tolist()[:4]} R={(260+tray_r).tolist()[:4]}, "
            f"leaf_x_span_98pct=[{int(left_hi[0]) if left_hi.size else -1}..{260+int(right_hi[-1]) if right_hi.size else -1}]"
        )


if __name__ == "__main__":
    check_vnir_tray()
    check_swir_tray()
