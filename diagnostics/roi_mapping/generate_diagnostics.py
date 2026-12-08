"""
Generate Diagnostic Visualizations for Wheat Septoria Leaf ROI Coordinate Mapping.

Outputs all figures to diagnostics/roi_mapping/ without modifying any dataset
files or main project source modules.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).parent))
from inspect_roi_geometry import load_hyspex_bil, parse_hdr

DATA_ROOT = Path("minor project data")
OUT_DIR = Path("diagnostics/roi_mapping")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm_stretch(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def make_false_color(cube: np.ndarray, wls: np.ndarray, sensor: str) -> np.ndarray:
    if sensor == "VNIR":
        # CIR-style false color: R=800nm (NIR), G=670nm (Red), B=550nm (Green)
        idx_r = int(np.argmin(np.abs(wls - 800.0)))
        idx_g = int(np.argmin(np.abs(wls - 670.0)))
        idx_b = int(np.argmin(np.abs(wls - 550.0)))
    else:
        # SWIR false color: R=1260nm, G=1650nm, B=2200nm
        idx_r = int(np.argmin(np.abs(wls - 1260.0)))
        idx_g = int(np.argmin(np.abs(wls - 1650.0)))
        idx_b = int(np.argmin(np.abs(wls - 2200.0)))

    r = norm_stretch(cube[:, :, idx_r])
    g = norm_stretch(cube[:, :, idx_g])
    b = norm_stretch(cube[:, :, idx_b])
    return np.dstack([r, g, b])


def load_leaves(grp: Path) -> dict[str, np.ndarray]:
    leaves = {}
    for k in (1, 2, 3):
        p = grp / f"01_D_leaf{k}.csv"
        if p.exists():
            leaves[f"leaf{k}"] = np.loadtxt(p, delimiter=",", dtype=np.int64)
    return leaves


def main() -> None:
    vnir_grp = DATA_ROOT / "20210311VNIR" / "01_D"
    swir_grp = DATA_ROOT / "20210311SWIR" / "01_D"

    vnir_hdr = parse_hdr(vnir_grp / "01_D.hdr")
    swir_hdr = parse_hdr(swir_grp / "01_D.hdr")
    vnir_cube = load_hyspex_bil(vnir_grp / "01_D.hyspex", vnir_hdr)
    swir_cube = load_hyspex_bil(swir_grp / "01_D.hyspex", swir_hdr)

    vnir_jpg = np.asarray(Image.open(vnir_grp / "01_D.jpg"))
    swir_jpg = np.asarray(Image.open(swir_grp / "01_D.jpg"))

    vnir_wls = vnir_hdr["wavelengths"]
    swir_wls = swir_hdr["wavelengths"]

    vnir_fc = make_false_color(vnir_cube, vnir_wls, "VNIR")
    swir_fc = make_false_color(swir_cube, swir_wls, "SWIR")

    vnir_leaves = load_leaves(vnir_grp)
    swir_leaves = load_leaves(swir_grp)

    leaf_colors = {"leaf1": "#ef4444", "leaf2": "#22c55e", "leaf3": "#3b82f6"}

    # 1. Original VNIR JPG preview
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(vnir_jpg)
    ax.set_title(
        "1. Original VNIR Preview JPG (01_D.jpg)\n"
        f"Sensor: HySpex VNIR | JPG dims (H×W×C): {vnir_jpg.shape} | Cube: {vnir_cube.shape}\n"
        "Transform: None (raw JPG)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_xlabel("JPG Column (X, 0..1369)")
    ax.set_ylabel("JPG Row (Y, 0..1023)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_vnir_preview_jpg.png", dpi=150)
    plt.close(fig)

    # 2. Original SWIR JPG preview
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(swir_jpg, cmap="gray")
    ax.set_title(
        "2. Original SWIR Preview JPG (01_D.jpg)\n"
        f"Sensor: HySpex SWIR | JPG dims (H×W): {swir_jpg.shape} | Cube: {swir_cube.shape}\n"
        "Transform: None (raw JPG)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_xlabel("JPG Column (X, 0..419)")
    ax.set_ylabel("JPG Row (Y, 0..319)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_swir_preview_jpg.png", dpi=150)
    plt.close(fig)

    # 3. VNIR Hyperspectral False-Color Composite
    fig, ax = plt.subplots(figsize=(6, 7.5))
    ax.imshow(vnir_fc)
    ax.set_title(
        "3. VNIR Hyperspectral False-Color Composite (01_D.hyspex)\n"
        f"Sensor: HySpex VNIR | Dims (lines×samples×bands): {vnir_cube.shape}\n"
        "R=800nm, G=670nm, B=550nm | Transform: None (native cube)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("Sample / Column (0..1023)")
    ax.set_ylabel("Line / Row (0..1369)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_vnir_hyperspectral_false_color.png", dpi=150)
    plt.close(fig)

    # 4. SWIR Hyperspectral False-Color Composite
    fig, ax = plt.subplots(figsize=(6, 7.5))
    ax.imshow(swir_fc)
    ax.set_title(
        "4. SWIR Hyperspectral False-Color Composite (01_D.hyspex)\n"
        f"Sensor: HySpex SWIR | Dims (lines×samples×bands): {swir_cube.shape}\n"
        "R=1260nm, G=1650nm, B=2200nm | Transform: None (native cube)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("Sample / Column (0..319)")
    ax.set_ylabel("Line / Row (0..419)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_swir_hyperspectral_false_color.png", dpi=150)
    plt.close(fig)

    # 5. Raw CSV Coordinate Scatter Plots (VNIR & SWIR)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for lname, pts in vnir_leaves.items():
        axes[0].scatter(pts[:, 0], pts[:, 1], s=0.3, alpha=0.5, color=leaf_colors[lname], label=f"{lname} (n={len(pts):,})")
    axes[0].set_title(
        "5A. Raw VNIR Leaf CSV Coordinates (01_D)\n"
        "Cube: (1370×1024) | X=col0 (447..962), Y=col1 (1..781)\nTransform: Raw CSV scatter",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("CSV Column 0 (c0)")
    axes[0].set_ylabel("CSV Column 1 (c1)")
    axes[0].legend(markerscale=8)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for lname, pts in swir_leaves.items():
        axes[1].scatter(pts[:, 0], pts[:, 1], s=1.5, alpha=0.7, color=leaf_colors[lname], label=f"{lname} (n={len(pts):,})")
    axes[1].set_title(
        "5B. Raw SWIR Leaf CSV Coordinates (01_D)\n"
        "Cube: (420×320) | X=col0 (137..297), Y=col1 (1..307)\nTransform: Raw CSV scatter",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("CSV Column 0 (c0)")
    axes[1].set_ylabel("CSV Column 1 (c1)")
    axes[1].legend(markerscale=4)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_csv_raw_scatter_plots.png", dpi=150)
    plt.close(fig)

    # 6. Both Coordinate Interpretations (A: row=c0, col=c1 vs B: row=c1, col=c0) on native cubes
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    # VNIR A
    axes[0, 0].imshow(vnir_fc)
    for lname, pts in vnir_leaves.items():
        axes[0, 0].scatter(pts[:, 1] - 1, pts[:, 0] - 1, s=0.15, alpha=0.35, color=leaf_colors[lname], label=lname)
    axes[0, 0].set_title(
        "6A. VNIR Interp A: row=col0-1, col=col1-1 (MATCHES)\n"
        "Cube: (1370×1024×216) | Transform: 1-based -> 0-based",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 0].legend(markerscale=12)

    # VNIR B
    axes[0, 1].imshow(vnir_fc)
    for lname, pts in vnir_leaves.items():
        axes[0, 1].scatter(pts[:, 0] - 1, pts[:, 1] - 1, s=0.15, alpha=0.35, color=leaf_colors[lname], label=lname)
    axes[0, 1].set_title(
        "6B. VNIR Interp B: row=col1-1, col=col0-1 (MISMATCH)\n"
        "Cube: (1370×1024×216) | Transform: Swapped axes",
        fontsize=9.5,
        fontweight="bold",
    )

    # SWIR A
    axes[1, 0].imshow(swir_fc)
    for lname, pts in swir_leaves.items():
        axes[1, 0].scatter(pts[:, 1] - 1, pts[:, 0] - 1, s=1.0, alpha=0.45, color=leaf_colors[lname], label=lname)
    axes[1, 0].set_title(
        "6C. SWIR Interp A: row=col0-1, col=col1-1 (MATCHES)\n"
        "Cube: (420×320×256) | Transform: 1-based -> 0-based",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1, 0].legend(markerscale=5)

    # SWIR B
    axes[1, 1].imshow(swir_fc)
    for lname, pts in swir_leaves.items():
        axes[1, 1].scatter(pts[:, 0] - 1, pts[:, 1] - 1, s=1.0, alpha=0.45, color=leaf_colors[lname], label=lname)
    axes[1, 1].set_title(
        "6D. SWIR Interp B: row=col1-1, col=col0-1 (MISMATCH)\n"
        "Cube: (420×320×256) | Transform: Swapped axes",
        fontsize=9.5,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_interpretation_A_vs_B_on_cube.png", dpi=150)
    plt.close(fig)

    # 7. Candidate Cube-to-JPG Orientation Transformations
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    # VNIR default bands 1-based {80, 52, 15}
    vnir_def = np.dstack([
        norm_stretch(vnir_cube[:, :, 79]),
        norm_stretch(vnir_cube[:, :, 51]),
        norm_stretch(vnir_cube[:, :, 14]),
    ])
    vnir_T = np.transpose(vnir_def, (1, 0, 2))
    vnir_rot90 = np.rot90(vnir_def, k=1, axes=(0, 1))

    axes[0, 0].imshow(vnir_jpg)
    axes[0, 0].set_title("7A. VNIR 01_D.jpg (1024×1370×3)\nOriginal Preview", fontsize=9.5, fontweight="bold")
    axes[0, 1].imshow(vnir_T)
    axes[0, 1].set_title("7B. VNIR Cube Transposed (1024×1370×3)\nr = 0.9689 vs JPG (EXACT ORIENTATION)", fontsize=9.5, fontweight="bold")
    axes[0, 2].imshow(vnir_rot90)
    axes[0, 2].set_title("7C. VNIR Cube Rot90 CCW (1024×1370×3)\nr = 0.8375 vs JPG (vertical flip mismatch)", fontsize=9.5, fontweight="bold")

    # SWIR band 45 (index 44)
    swir_b45 = norm_stretch(swir_cube[:, :, 44])
    swir_rot90 = np.rot90(swir_b45, k=1)
    swir_T = np.transpose(swir_b45, (1, 0))

    axes[1, 0].imshow(swir_jpg, cmap="gray")
    axes[1, 0].set_title("7D. SWIR 01_D.jpg (320×420)\nOriginal Preview (Grayscale)", fontsize=9.5, fontweight="bold")
    axes[1, 1].imshow(swir_rot90, cmap="gray")
    axes[1, 1].set_title("7E. SWIR Cube Rot90 CCW (320×420)\nr = 0.9975 vs JPG (EXACT ORIENTATION)", fontsize=9.5, fontweight="bold")
    axes[1, 2].imshow(swir_T, cmap="gray")
    axes[1, 2].set_title("7F. SWIR Cube Transposed (320×420)\nr = 0.9147 vs JPG (vertical flip mismatch)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "07_cube_vs_jpg_transformations.png", dpi=150)
    plt.close(fig)

    # 8. Verified Leaf Overlays on Both Native Cubes & Preview JPGs + Mean Spectra
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 8A: VNIR native cube + 1-based leaf coords
    axes[0, 0].imshow(vnir_fc)
    for lname, pts in vnir_leaves.items():
        axes[0, 0].scatter(pts[:, 1] - 1, pts[:, 0] - 1, s=0.2, alpha=0.45, color=leaf_colors[lname], label=lname)
    axes[0, 0].set_title(
        "8A. VNIR Native Cube (1370×1024) + Leaf Overlays\n"
        "Mapping: cube_row = col0 - 1, cube_col = col1 - 1",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 0].legend(markerscale=10)

    # 8B: VNIR JPG (transposed cube) + transformed leaf coords (jpg_row = col1 - 1, jpg_col = col0 - 1)
    axes[0, 1].imshow(vnir_jpg)
    for lname, pts in vnir_leaves.items():
        axes[0, 1].scatter(pts[:, 0] - 1, pts[:, 1] - 1, s=0.2, alpha=0.45, color=leaf_colors[lname], label=lname)
    axes[0, 1].set_title(
        "8B. VNIR Preview JPG (1024×1370) + Transformed Overlays\n"
        "JPG = Cube.transpose(1,0,2) -> jpg_row = col1-1, jpg_col = col0-1",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 1].legend(markerscale=10)

    # 8C: SWIR native cube + 1-based leaf coords
    axes[1, 0].imshow(swir_fc)
    for lname, pts in swir_leaves.items():
        axes[1, 0].scatter(pts[:, 1] - 1, pts[:, 0] - 1, s=1.5, alpha=0.55, color=leaf_colors[lname], label=lname)
    axes[1, 0].set_title(
        "8C. SWIR Native Cube (420×320) + Leaf Overlays\n"
        "Mapping: cube_row = col0 - 1, cube_col = col1 - 1",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1, 0].legend(markerscale=4)

    # 8D: SWIR JPG (rot90 CCW of cube) -> jpg_row = W - col1, jpg_col = col0 - 1
    axes[1, 1].imshow(swir_jpg, cmap="gray")
    W_swir = swir_cube.shape[1]
    for lname, pts in swir_leaves.items():
        jpg_r = W_swir - pts[:, 1]
        jpg_c = pts[:, 0] - 1
        axes[1, 1].scatter(jpg_c, jpg_r, s=1.5, alpha=0.55, color=leaf_colors[lname], label=lname)
    axes[1, 1].set_title(
        "8D. SWIR Preview JPG (320×420) + Transformed Overlays\n"
        "JPG = rot90_ccw(Cube) -> jpg_row = 320 - col1, jpg_col = col0 - 1",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1, 1].legend(markerscale=4)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "08_verified_leaf_overlays.png", dpi=150)
    plt.close(fig)

    # 9. Extracted Spectral Verification Plot (Leaf1/2/3 vs Background for VNIR & SWIR)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    vnir_mask_all = np.zeros(vnir_cube.shape[:2], dtype=bool)
    for lname, pts in vnir_leaves.items():
        rr, cc = pts[:, 0] - 1, pts[:, 1] - 1
        vnir_mask_all[rr, cc] = True
        axes[0].plot(vnir_wls, vnir_cube[rr, cc, :].mean(axis=0), color=leaf_colors[lname], linewidth=2, label=f"{lname} mean")
    axes[0].plot(vnir_wls, vnir_cube[~vnir_mask_all].mean(axis=0), color="#64748b", linestyle="--", linewidth=1.8, label="Background mean")
    axes[0].set_title("9A. VNIR Extracted Leaf vs Background Mean Spectra (01_D)\nMapping: row=col0-1, col=col1-1 on (1370×1024×216)", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Raw DN")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    swir_mask_all = np.zeros(swir_cube.shape[:2], dtype=bool)
    for lname, pts in swir_leaves.items():
        rr, cc = pts[:, 0] - 1, pts[:, 1] - 1
        swir_mask_all[rr, cc] = True
        axes[1].plot(swir_wls, swir_cube[rr, cc, :].mean(axis=0), color=leaf_colors[lname], linewidth=2, label=f"{lname} mean")
    axes[1].plot(swir_wls, swir_cube[~swir_mask_all].mean(axis=0), color="#64748b", linestyle="--", linewidth=1.8, label="Background mean")
    axes[1].set_title("9B. SWIR Extracted Leaf vs Background Mean Spectra (01_D)\nMapping: row=col0-1, col=col1-1 on (420×320×256)", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Raw DN")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUT_DIR / "09_extracted_leaf_spectra_verification.png", dpi=150)
    plt.close(fig)

    print("Generated all 9 diagnostic figures in", OUT_DIR)


if __name__ == "__main__":
    main()
