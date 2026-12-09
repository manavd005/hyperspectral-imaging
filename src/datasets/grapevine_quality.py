"""
Exploratory Spectral & Spatial Data Quality Assessment for the Approved 8-Cube
Grapevine Hyperspectral POC (Task 7D, DOI: 10.57745/WW7TY7).

SCIENTIFIC & INTEGRITY CONSTRAINTS:
    - Descriptive quality inspection only: does NOT normalize, clip, smooth,
      interpolate, or modify source cubes.
    - Loads one cube at a time via verify_and_load_grapevine_reflectance_cube(..., use_memmap=False).
    - Preserves actual non-uniform wavelengths and never substitutes np.linspace().
    - Does NOT train ML models, run significance tests, or treat biological labels
      or Dualex readings as pixel-level ground truth.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import ndimage
import sklearn

from src.data.cube import HyperspectralCube
import src.datasets.grapevine as grapevine_mod
from src.preprocessing.inspection import inspect_cube
from src.preprocessing.quality import assess_cube_quality
from src.vegetation.indices import IndexStatus, VegetationIndexResult, calculate_index_suite

PERCENTILE_LEVELS = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)


def _file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def assess_cube_band_quality(cube: HyperspectralCube) -> pd.DataFrame:
    """Compute per-band descriptive statistics using actual cube wavelengths without mutating input.

    Handles NaN, Inf, exact zeros, negative values, and values > 1.0 cleanly.
    """
    if cube.wavelengths is None or len(cube.wavelengths) != cube.bands:
        raise ValueError("Cube must carry a complete wavelength array matching band count.")

    arr = cube.cube
    h, w, bands = cube.shape
    total_pixels = h * w
    wls = np.asarray(cube.wavelengths, dtype=np.float64)
    insp = inspect_cube(cube)

    rows: List[Dict[str, Any]] = []
    for b_idx in range(bands):
        band_slice = arr[:, :, b_idx]
        finite_mask = np.isfinite(band_slice)
        finite_count = int(np.count_nonzero(finite_mask))
        non_finite_count = total_pixels - finite_count

        if finite_count > 0:
            vals = band_slice[finite_mask] if non_finite_count > 0 else band_slice.ravel()
            vals64 = vals.astype(np.float64, copy=False)
            p01, p05, p25, p50, p75, p95, p99 = (
                float(x) for x in np.percentile(vals64, PERCENTILE_LEVELS)
            )
            b_min = float(np.min(vals64))
            b_max = float(np.max(vals64))
            b_mean = float(np.mean(vals64))
            b_std = float(np.std(vals64))
            zero_frac = float(np.count_nonzero(vals == 0.0) / total_pixels)
            neg_frac = float(np.count_nonzero(vals < 0.0) / total_pixels)
            gt_one_frac = float(np.count_nonzero(vals > 1.0) / total_pixels)
        else:
            b_min = b_max = b_mean = b_std = float("nan")
            p01 = p05 = p25 = p50 = p75 = p95 = p99 = float("nan")
            zero_frac = 0.0
            neg_frac = 0.0
            gt_one_frac = 0.0

        rows.append(
            {
                "band_index": b_idx,
                "wavelength_nm": float(wls[b_idx]),
                "finite_count": finite_count,
                "non_finite_count": non_finite_count,
                "non_finite_fraction": float(non_finite_count / total_pixels) if total_pixels else 0.0,
                "min": b_min,
                "max": b_max,
                "mean": b_mean,
                "median": p50,
                "std": b_std,
                "p01": p01,
                "p05": p05,
                "p25": p25,
                "p75": p75,
                "p95": p95,
                "p99": p99,
                "iqr": (p75 - p25) if np.isfinite(p75) and np.isfinite(p25) else float("nan"),
                "zero_fraction": zero_frac,
                "negative_fraction": neg_frac,
                "gt_one_fraction": gt_one_frac,
                "noise_score": float(insp.bands[b_idx].noise_score),
            }
        )

    return pd.DataFrame(rows)


def assess_cube_spatial_quality(
    cube: HyperspectralCube,
    border_width: int = 16,
) -> Dict[str, Any]:
    """Compute per-pixel 2D quality maps and spatial summary metrics without modifying data."""
    arr = cube.cube
    h, w, bands = cube.shape
    total_pixels = h * w
    finite_mask = np.isfinite(arr)
    all_finite = bool(np.all(finite_mask))

    if all_finite:
        arr32 = arr.astype(np.float32, copy=False)
        mean_map = np.mean(arr32, axis=2, dtype=np.float64).astype(np.float32)
        median_map = np.median(arr32, axis=2).astype(np.float32)
        std_map = np.std(arr32, axis=2, dtype=np.float64).astype(np.float32)
        zero_frac_map = np.mean(arr32 == 0.0, axis=2).astype(np.float32)
        gt_one_frac_map = np.mean(arr32 > 1.0, axis=2).astype(np.float32)
        any_gt_one_mask = np.any(arr32 > 1.0, axis=2)
    else:
        work = np.where(finite_mask, arr, np.nan).astype(np.float64)
        mean_map = np.nanmean(work, axis=2).astype(np.float32)
        median_map = np.nanmedian(work, axis=2).astype(np.float32)
        std_map = np.nanstd(work, axis=2).astype(np.float32)
        zero_frac_map = np.mean(finite_mask & (arr == 0.0), axis=2).astype(np.float32)
        gt_one_frac_map = np.mean(finite_mask & (arr > 1.0), axis=2).astype(np.float32)
        any_gt_one_mask = np.any(finite_mask & (arr > 1.0), axis=2)

    bw = min(border_width, h // 4, w // 4) if min(h, w) >= 8 else 1
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    interior_mask = ~border_mask

    # Connected components for pixels having at least one band > 1.0 (4-connectivity)
    labeled, n_comp = ndimage.label(any_gt_one_mask)
    if n_comp > 0:
        comp_sizes = np.bincount(labeled.ravel())[1:]
        largest_comp = int(np.max(comp_sizes))
        isolated_pixels = int(np.count_nonzero(comp_sizes == 1))
        rows_gt1, cols_gt1 = np.where(any_gt_one_mask)
        bbox_gt1 = [int(rows_gt1.min()), int(cols_gt1.min()), int(rows_gt1.max()), int(cols_gt1.max())]
        gt1_total_px = int(any_gt_one_mask.sum())
        gt1_border_pct = float(np.count_nonzero(any_gt_one_mask & border_mask) / gt1_total_px * 100.0)
    else:
        largest_comp = 0
        isolated_pixels = 0
        bbox_gt1 = None
        gt1_total_px = 0
        gt1_border_pct = 0.0

    finite_mean_vals = mean_map[np.isfinite(mean_map)]
    all_zero_pixels = int(np.count_nonzero(zero_frac_map == 1.0))
    any_zero_pixels = int(np.count_nonzero(zero_frac_map > 0.0))
    dark_pixels_lt_001 = int(np.count_nonzero(np.isfinite(mean_map) & (mean_map < 0.01)))

    # Spatial row/col linear trend proxy (quadrant comparison)
    r_mid, c_mid = h // 2, w // 2
    quad_means = {
        "top_left": float(np.nanmean(mean_map[:r_mid, :c_mid])),
        "top_right": float(np.nanmean(mean_map[:r_mid, c_mid:])),
        "bottom_left": float(np.nanmean(mean_map[r_mid:, :c_mid])),
        "bottom_right": float(np.nanmean(mean_map[r_mid:, c_mid:])),
    }

    summary = {
        "total_pixels": total_pixels,
        "pixel_mean_min": float(np.min(finite_mean_vals)) if finite_mean_vals.size else float("nan"),
        "pixel_mean_median": float(np.median(finite_mean_vals)) if finite_mean_vals.size else float("nan"),
        "pixel_mean_max": float(np.max(finite_mean_vals)) if finite_mean_vals.size else float("nan"),
        "border_mean_reflectance": float(np.nanmean(mean_map[border_mask])),
        "interior_mean_reflectance": float(np.nanmean(mean_map[interior_mask])),
        "quadrant_means": quad_means,
        "all_zero_pixel_count": all_zero_pixels,
        "any_zero_pixel_count": any_zero_pixels,
        "dark_pixel_mean_lt_001_count": dark_pixels_lt_001,
        "any_gt_one_pixel_count": gt1_total_px,
        "any_gt_one_pixel_pct": float(gt1_total_px / total_pixels * 100.0) if total_pixels else 0.0,
        "gt_one_connected_components_4conn": int(n_comp),
        "gt_one_isolated_single_pixels": isolated_pixels,
        "gt_one_largest_component_pixels": largest_comp,
        "gt_one_border_share_pct": gt1_border_pct,
        "gt_one_bbox_rmin_cmin_rmax_cmax": bbox_gt1,
        "max_pixel_spectral_std": float(np.nanmax(std_map)),
        "median_pixel_spectral_std": float(np.nanmedian(std_map)),
    }

    return {
        "summary": summary,
        "maps": {
            "mean_map": mean_map,
            "median_map": median_map,
            "std_map": std_map,
            "zero_frac_map": zero_frac_map,
            "gt_one_frac_map": gt_one_frac_map,
        },
    }


def compute_cube_vegetation_index_table(
    cube: HyperspectralCube,
    image_id: str,
    tolerance_nm: float = 20.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, VegetationIndexResult]]:
    """Compute descriptive vegetation-index availability and pixel statistics using existing calculators."""
    suite = calculate_index_suite(cube, tolerance_nm=tolerance_nm)
    rows: List[Dict[str, Any]] = []

    for idx_name, res in suite.items():
        roles = list(res.band_selections.keys())
        sel_indices = [res.band_selections[r].band_index for r in roles]
        sel_wls = [
            round(float(res.band_selections[r].selected_wavelength), 2)
            if res.band_selections[r].selected_wavelength is not None
            else None
            for r in roles
        ]
        sel_diffs = [
            round(float(res.band_selections[r].difference_nm), 2)
            if res.band_selections[r].difference_nm is not None
            else None
            for r in roles
        ]
        stats = res.global_statistics
        valid_pct = (
            float(stats.valid_pixel_count / stats.total_pixel_count * 100.0)
            if (stats is not None and stats.total_pixel_count > 0)
            else 0.0
        )

        rows.append(
            {
                "image_id": image_id,
                "index": idx_name,
                "formula": res.formula,
                "status": res.status.value,
                "tolerance_nm": tolerance_nm,
                "roles": "|".join(roles),
                "selected_band_indices": "|".join(str(x) for x in sel_indices),
                "selected_wavelengths_nm": "|".join(str(x) for x in sel_wls),
                "wavelength_diffs_nm": "|".join(str(x) for x in sel_diffs),
                "unavailability_reason": res.unavailability_reason,
                "valid_pixel_pct": valid_pct,
                "min": stats.min_val if stats else float("nan"),
                "p05": stats.p05_val if stats else float("nan"),
                "p25": stats.p25_val if stats else float("nan"),
                "median": stats.median_val if stats else float("nan"),
                "mean": stats.mean_val if stats else float("nan"),
                "p75": stats.p75_val if stats else float("nan"),
                "p95": stats.p95_val if stats else float("nan"),
                "max": stats.max_val if stats else float("nan"),
            }
        )

    return rows, suite


def inspect_single_grapevine_cube(
    cube: HyperspectralCube,
    entry: grapevine_mod.GrapevineAcquisitionSpec,
) -> Dict[str, Any]:
    """Run non-destructive per-cube quality, spectral, spatial, and index inspection."""
    finite_mask = np.isfinite(cube.cube)
    total_elements = int(cube.cube.size)
    finite_count = int(np.count_nonzero(finite_mask))
    nan_count = cube.nan_count
    inf_count = cube.inf_count

    finite_vals = cube.cube[finite_mask] if finite_count < total_elements else cube.cube.ravel()
    exact_zero_count = int(np.count_nonzero(finite_vals == 0.0))
    neg_count = int(np.count_nonzero(finite_vals < 0.0))
    gt_one_count = int(np.count_nonzero(finite_vals > 1.0))

    p01, p05, p25, p50, p75, p95, p99 = (
        float(x) for x in np.percentile(finite_vals.astype(np.float64, copy=False), PERCENTILE_LEVELS)
    )

    quality_report = assess_cube_quality(cube)
    band_df = assess_cube_band_quality(cube)
    band_df.insert(0, "image_id", entry.image_id)
    band_df.insert(1, "directory_name", entry.directory_name)

    spatial_res = assess_cube_spatial_quality(cube)
    index_rows, suite = compute_cube_vegetation_index_table(cube, image_id=entry.image_id, tolerance_nm=20.0)

    # Top >1.0 bands summary
    gt1_bands = band_df[band_df["gt_one_fraction"] > 0.0].sort_values(
        ["gt_one_fraction", "max"], ascending=[False, False]
    )

    wl_min, wl_max = cube.wavelength_range or (float("nan"), float("nan"))
    prov = cube.metadata.get("radiometric_provenance", {})

    summary_row = {
        "directory_name": entry.directory_name,
        "image_id": entry.image_id,
        "variety": entry.variety,
        "plot_location": entry.plot_location,
        "symptom": entry.symptom,
        "dualex_chl": entry.dualex_chl,
        "dualex_flav": entry.dualex_flav,
        "dualex_nbi": entry.dualex_nbi,
        "shape": f"{cube.shape}",
        "dtype": str(cube.dtype),
        "interleave": cube.metadata.get("interleave"),
        "sensor_id": cube.metadata.get("sensor_id"),
        "wavelength_count": int(len(cube.wavelengths)) if cube.wavelengths is not None else 0,
        "wavelength_min_nm": wl_min,
        "wavelength_max_nm": wl_max,
        "radiometric_status": cube.radiometric_status,
        "authentication_status": prov.get("authentication_status"),
        "checksum_verified": prov.get("checksum_verified"),
        "read_only": not cube.cube.flags.writeable,
        "total_elements": total_elements,
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "min_reflectance": float(np.min(finite_vals)),
        "p01_reflectance": p01,
        "p25_reflectance": p25,
        "median_reflectance": p50,
        "mean_reflectance": float(np.mean(finite_vals.astype(np.float64, copy=False))),
        "p75_reflectance": p75,
        "p99_reflectance": p99,
        "max_reflectance": float(np.max(finite_vals)),
        "exact_zero_count": exact_zero_count,
        "exact_zero_pct": float(exact_zero_count / total_elements * 100.0),
        "negative_count": neg_count,
        "negative_pct": float(neg_count / total_elements * 100.0),
        "gt_one_count": gt_one_count,
        "gt_one_pct": float(gt_one_count / total_elements * 100.0),
        "gt_one_band_count": int(len(gt1_bands)),
        "gt_one_peak_wavelength_nm": float(gt1_bands.iloc[0]["wavelength_nm"]) if len(gt1_bands) else float("nan"),
        "gt_one_peak_band_frac_pct": float(gt1_bands.iloc[0]["gt_one_fraction"] * 100.0) if len(gt1_bands) else 0.0,
        "quality_module_is_analysis_ready": quality_report.is_analysis_ready,
        "quality_module_error_count": len(quality_report.errors),
        "quality_module_warning_count": len(quality_report.warnings),
        "quality_module_issue_codes": "|".join(i.code for i in quality_report.issues) if quality_report.issues else "",
        **spatial_res["summary"],
    }

    return {
        "summary": summary_row,
        "band_df": band_df,
        "gt_one_bands_df": gt1_bands,
        "spatial_maps": spatial_res["maps"],
        "index_rows": index_rows,
        "ndvi_available": suite["NDVI"].is_available,
    }


def _plot_multi_sample_spectral_curves(
    per_cube_bands: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, pd.DataFrame]],
    y_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
    as_percent: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    styles = {
        "flavescence dorée": ("-", 2.0),
        "healthy": ("--", 2.0),
        "water stress": (":", 2.2),
    }
    colors = [
        "#c0392b", "#27ae60", "#2980b9",
        "#8e44ad", "#16a085", "#d35400",
        "#e74c3c", "#2ecc71",
    ]
    for idx, (entry, bdf) in enumerate(per_cube_bands):
        ls, lw = styles.get(entry.symptom, ("-", 1.6))
        y = bdf[y_col].to_numpy(dtype=np.float64) * (100.0 if as_percent else 1.0)
        label = f"{entry.image_id} ({entry.plot_location} | {entry.variety} | {entry.symptom})"
        ax.plot(bdf["wavelength_nm"], y, linestyle=ls, linewidth=lw, color=colors[idx % len(colors)], label=label)

    ax.set_xlabel("Actual Specim IQ Wavelength (nm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_iqr_grid(
    per_cube_bands: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, pd.DataFrame]],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150, sharex=True, sharey=True)
    for ax, (entry, bdf) in zip(axes.ravel(), per_cube_bands):
        wls = bdf["wavelength_nm"].to_numpy(dtype=np.float64)
        mean_v = bdf["mean"].to_numpy(dtype=np.float64)
        med_v = bdf["median"].to_numpy(dtype=np.float64)
        p25 = bdf["p25"].to_numpy(dtype=np.float64)
        p75 = bdf["p75"].to_numpy(dtype=np.float64)
        ax.fill_between(wls, p25, p75, color="#3498db", alpha=0.28, label="25th–75th IQR")
        ax.plot(wls, mean_v, color="#1f4e78", linewidth=1.6, label="Mean")
        ax.plot(wls, med_v, color="#e67e22", linestyle="--", linewidth=1.3, label="Median")
        ax.axhline(1.0, color="#c0392b", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.set_title(f"{entry.image_id}: {entry.variety} ({entry.symptom})\n{entry.plot_location}", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.supxlabel("Actual Specim IQ Wavelength (nm)")
    fig.supylabel("Calibrated Reflectance (fraction)")
    fig.suptitle("Per-Cube Mean Reflectance with 25th–75th Percentile Band (All Pixels)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_spatial_heatmap_grid(
    items: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray]],
    title: str,
    cbar_label: str,
    cmap: str,
    vmin: Optional[float],
    vmax: Optional[float],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=150)
    last_im = None
    for idx, ax in enumerate(axes.ravel()):
        if idx < len(items):
            entry, img2d = items[idx]
            last_im = ax.imshow(img2d, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
            ax.set_title(f"{entry.image_id}: {entry.variety} ({entry.symptom})\n{entry.plot_location}", fontsize=9)
            ax.set_xticks([0, 255, 511])
            ax.set_yticks([0, 255, 511])
        else:
            ax.axis("off")
    if last_im is not None:
        fig.subplots_adjust(right=0.91)
        cbar_ax = fig.add_axes([0.93, 0.15, 0.018, 0.7])
        fig.colorbar(last_im, cax=cbar_ax, label=cbar_label)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_grapevine_poc_quality_assessment(
    data_root: str | Path,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Run sequential Task 7D quality audit over all 8 approved Grapevine cubes."""
    data_root_p = Path(data_root)
    out_dir_p = Path(output_dir)
    fig_dir = out_dir_p / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    band_dfs: List[pd.DataFrame] = []
    gt_one_band_dfs: List[pd.DataFrame] = []
    index_rows: List[Dict[str, Any]] = []
    plot_bands: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, pd.DataFrame]] = []
    mean_maps: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray]] = []
    gt1_maps: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray]] = []
    zero_maps: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray]] = []
    std_maps: List[Tuple[grapevine_mod.GrapevineAcquisitionSpec, np.ndarray]] = []

    for entry in grapevine_mod.GRAPEVINE_POC_SAMPLE_MANIFEST:
        dat_path = data_root_p / entry.directory_name / entry.relative_directory / entry.dat_filename
        hdr_path = data_root_p / entry.directory_name / entry.relative_directory / entry.hdr_filename

        # Mandatory pre-load MD5 & size check + isolated RAM load (use_memmap=False)
        cube = grapevine_mod.verify_and_load_grapevine_reflectance_cube(
            dat_path,
            hdr_path=hdr_path,
            use_memmap=False,
            dat_file_id=entry.dat_file_id,
            hdr_file_id=entry.hdr_file_id,
            dataset_root=data_root_p,
        )
        res = inspect_single_grapevine_cube(cube, entry)

        summary_rows.append(res["summary"])
        band_dfs.append(res["band_df"])
        if len(res["gt_one_bands_df"]) > 0:
            gt_one_band_dfs.append(res["gt_one_bands_df"])
        index_rows.extend(res["index_rows"])
        plot_bands.append((entry, res["band_df"]))
        mean_maps.append((entry, res["spatial_maps"]["mean_map"]))
        gt1_maps.append((entry, res["spatial_maps"]["gt_one_frac_map"]))
        zero_maps.append((entry, res["spatial_maps"]["zero_frac_map"]))
        std_maps.append((entry, res["spatial_maps"]["std_map"]))

        # Free 204 MiB RAM array before loading next cube
        del cube
        gc.collect()

    summary_df = pd.DataFrame(summary_rows)
    all_bands_df = pd.concat(band_dfs, ignore_index=True)
    all_gt1_df = pd.concat(gt_one_band_dfs, ignore_index=True) if gt_one_band_dfs else pd.DataFrame()
    all_indices_df = pd.DataFrame(index_rows)

    summary_csv = out_dir_p / "cube_quality_summary.csv"
    bands_csv = out_dir_p / "per_band_statistics.csv"
    gt1_csv = out_dir_p / "gt_one_band_details.csv"
    indices_csv = out_dir_p / "per_sample_index_statistics.csv"

    summary_df.to_csv(summary_csv, index=False)
    all_bands_df.to_csv(bands_csv, index=False)
    all_gt1_df.to_csv(gt1_csv, index=False)
    all_indices_df.to_csv(indices_csv, index=False)

    # Generate all required figures
    fig_paths = {
        "mean_spectra": str(
            _plot_multi_sample_spectral_curves(
                plot_bands,
                "mean",
                "Mean Reflectance",
                "Grapevine POC — Mean Reflectance Spectra vs. Actual Wavelength (All Pixels)",
                fig_dir / "01_mean_spectra_all_samples.png",
            )
        ),
        "median_spectra": str(
            _plot_multi_sample_spectral_curves(
                plot_bands,
                "median",
                "Median Reflectance",
                "Grapevine POC — Median Reflectance Spectra vs. Actual Wavelength (All Pixels)",
                fig_dir / "02_median_spectra_all_samples.png",
            )
        ),
        "mean_iqr_grid": str(
            _plot_iqr_grid(plot_bands, fig_dir / "03_mean_iqr_spectra_grid.png")
        ),
        "gt_one_fraction": str(
            _plot_multi_sample_spectral_curves(
                plot_bands,
                "gt_one_fraction",
                "Pixels Above 1.0 (%)",
                "Grapevine POC — Per-Band Percentage of Pixels with Reflectance > 1.0",
                fig_dir / "04_per_band_gt_one_fraction.png",
                as_percent=True,
            )
        ),
        "zero_fraction": str(
            _plot_multi_sample_spectral_curves(
                plot_bands,
                "zero_fraction",
                "Exact-Zero Pixels (%)",
                "Grapevine POC — Per-Band Percentage of Exact-Zero Pixels",
                fig_dir / "05_per_band_zero_fraction.png",
                as_percent=True,
            )
        ),
        "spatial_mean_heatmaps": str(
            _plot_spatial_heatmap_grid(
                mean_maps,
                "Spatial Mean Reflectance per Pixel (512 × 512)",
                "Mean Reflectance",
                "viridis",
                0.0,
                0.8,
                fig_dir / "06_spatial_mean_reflectance_heatmaps.png",
            )
        ),
        "spatial_gt_one_heatmaps": str(
            _plot_spatial_heatmap_grid(
                gt1_maps,
                "Spatial Fraction of Spectral Bands > 1.0 per Pixel",
                "Fraction of Bands > 1.0",
                "magma",
                0.0,
                1.0,
                fig_dir / "07_spatial_gt_one_fraction_heatmaps.png",
            )
        ),
        "spatial_zero_heatmaps": str(
            _plot_spatial_heatmap_grid(
                zero_maps,
                "Spatial Fraction of Exact-Zero Bands per Pixel",
                "Fraction of Zero Bands",
                "cividis",
                0.0,
                1.0,
                fig_dir / "08_spatial_zero_fraction_heatmaps.png",
            )
        ),
        "spatial_std_heatmaps": str(
            _plot_spatial_heatmap_grid(
                std_maps,
                "Spatial Spectral Standard Deviation per Pixel",
                "Spectral Std Dev",
                "plasma",
                0.0,
                None,
                fig_dir / "09_spatial_spectral_std_heatmaps.png",
            )
        ),
    }

    metadata = {
        "analysis_date_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset_doi": grapevine_mod.GRAPEVINE_DATASET_DOI,
        "manifest_entries": len(grapevine_mod.GRAPEVINE_POC_SAMPLE_MANIFEST),
        "manifest_checksums": {
            e.directory_name: {"dat_md5": e.dat_md5, "hdr_md5": e.hdr_md5}
            for e in grapevine_mod.GRAPEVINE_POC_SAMPLE_MANIFEST
        },
        "analysis_module": "src/datasets/grapevine_quality.py",
        "transformations_applied": "None (raw authenticated float32 reflectance cubes, use_memmap=False, no normalization/clipping/smoothing/interpolation)",
        "exclusions": "None (all 8/8 cubes included)",
        "output_files": {
            "cube_quality_summary_csv": str(summary_csv),
            "per_band_statistics_csv": str(bands_csv),
            "gt_one_band_details_csv": str(gt1_csv),
            "per_sample_index_statistics_csv": str(indices_csv),
            "figures": fig_paths,
        },
    }
    meta_path = out_dir_p / "analysis_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "summary_df": summary_df,
        "all_bands_df": all_bands_df,
        "all_gt1_df": all_gt1_df,
        "all_indices_df": all_indices_df,
        "metadata": metadata,
    }
