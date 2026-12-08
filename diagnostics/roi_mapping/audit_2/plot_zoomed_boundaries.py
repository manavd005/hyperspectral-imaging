"""
Zoomed-in Leaf Boundary Inspection for VNIR (01_D, 01_G, 39_D) and SWIR (01_D).
Plots thin top/bottom boundary outlines of the CSV mask (col0-1, col1-1) directly
on top of the false-color cube so exact physical alignment/shift is visible.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr
from generate_diagnostics import make_false_color

DATA_ROOT = Path("minor project data")
OUT_DIR = Path("diagnostics/roi_mapping/audit_2")


def plot_zoomed_boundaries() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    cases = [
        ("VNIR", "20210311VNIR", "01_D", (380, 1020, 0, 860), axes[0, 0]),
        ("VNIR", "20210311VNIR", "01_G", (380, 960, 0, 860), axes[0, 1]),
        ("VNIR", "20210311VNIR", "39_D", (360, 980, 0, 860), axes[1, 0]),
        ("SWIR", "20210311SWIR", "01_D", (100, 320, 0, 320), axes[1, 1]),
    ]
    colors = {1: "#ef4444", 2: "#22c55e", 3: "#38bdf8"}

    for sensor, folder, gid, (r0, r1, c0, c1), ax in cases:
        grp = DATA_ROOT / folder / gid
        hdr = parse_hdr(grp / f"{gid}.hdr")
        cube = load_hyspex_bil(grp / f"{gid}.hyspex", hdr)
        fc = make_false_color(cube, hdr["wavelengths"], sensor)
        ax.imshow(fc)
        for k in (1, 2, 3):
            lp = grp / f"{gid}_leaf{k}.csv"
            if not lp.exists():
                continue
            pts = np.loadtxt(lp, delimiter=",", dtype=int)
            d = {}
            for r, col in pts:
                d.setdefault(col - 1, []).append(r - 1)
            cols = np.array(sorted(d.keys()))
            top_r = np.array([min(d[c]) for c in cols])
            bot_r = np.array([max(d[c]) for c in cols])
            ax.plot(cols, top_r, color=colors[k], linewidth=1.2, label=f"leaf{k} CSV outline (row=col0-1)")
            ax.plot(cols, bot_r, color=colors[k], linewidth=1.2, linestyle="--")
        ax.set_xlim(c0, c1)
        ax.set_ylim(r1, r0)
        ax.set_title(f"{sensor} {gid}: Physical Cube vs CSV Top (solid) & Bottom (dashed) Edges", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out_p = OUT_DIR / "00_zoomed_leaf_boundary_outlines.png"
    plt.savefig(out_p, dpi=180)
    plt.close(fig)
    print("Saved:", out_p)


if __name__ == "__main__":
    plot_zoomed_boundaries()
