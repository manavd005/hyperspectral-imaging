"""
Non-UI Helper Utilities for the Grapevine Hyperspectral POC Streamlit Dashboard
(Task 8A, DOI: 10.57745/WW7TY7).

DESIGN & SCIENTIFIC SAFEGUARDS:
    - Strictly descriptive & exploratory: NO supervised ML training, NO disease
      classification, and NO pixel-level lesion claims on the 8-cube POC.
    - Reuses verified project loaders, conservative/inclusive leaf segmentation
      pipelines, dynamic wavelength selection, and vegetation index calculators.
    - Loads only one requested MD5-authenticated cube at a time (never loads
      all 8 cubes into RAM simultaneously).
    - Keeps reflectance values unclipped (> 1.0 preserved), preserves the
      non-uniform 204-band Specim IQ wavelength grid, and excludes NDWI (~1240 nm).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.cube import HyperspectralCube
from src.datasets.grapevine import (
    GRAPEVINE_POC_SAMPLE_MANIFEST,
    GRAPEVINE_SUPPORTED_INDICES,
    GrapevineAcquisitionSpec,
    verify_and_load_grapevine_reflectance_cube,
)
from src.datasets.grapevine_inclusive_leaf_analysis import (
    GrapevineInclusiveMaskConfig,
    InclusiveCandidateMaskResult,
    build_grapevine_inclusive_candidate_leaf_mask,
)
from src.datasets.grapevine_leaf_analysis import (
    CandidateMaskResult,
    GrapevineMaskConfig,
    _make_rgb_composite,
    build_grapevine_candidate_leaf_mask,
)
from src.vegetation.indices import (
    VegetationIndexResult,
    calculate_index_suite,
    compute_index_statistics,
)
from src.vegetation.wavelength_selection import extract_band_by_wavelength

DEFAULT_GRAPEVINE_POC_DIR = Path("datasets/grapevine_poc")


def list_grapevine_sample_ids() -> Tuple[str, ...]:
    """Return ordered sample IDs for the 8 approved Grapevine POC cubes."""
    return tuple(entry.image_id for entry in GRAPEVINE_POC_SAMPLE_MANIFEST)


def get_grapevine_sample_spec(sample_id: str) -> GrapevineAcquisitionSpec:
    """Return manifest metadata for a verified Grapevine sample ID."""
    for entry in GRAPEVINE_POC_SAMPLE_MANIFEST:
        if entry.image_id == sample_id:
            return entry
    raise KeyError(
        f"Unknown Grapevine sample_id '{sample_id}'. "
        f"Expected one of {list_grapevine_sample_ids()}."
    )


def resolve_grapevine_sample_paths(
    entry: GrapevineAcquisitionSpec,
    dataset_root: str | Path = DEFAULT_GRAPEVINE_POC_DIR,
) -> Tuple[Path, Path]:
    """Resolve expected `.dat` and `.hdr` paths inside ``dataset_root``."""
    root = Path(dataset_root)
    base_dir = root / entry.directory_name / entry.relative_directory
    return base_dir / entry.dat_filename, base_dir / entry.hdr_filename


def check_grapevine_dataset_availability(
    dataset_root: str | Path = DEFAULT_GRAPEVINE_POC_DIR,
) -> Dict[str, Any]:
    """Inspect local availability of the 8 approved Grapevine cubes without loading payloads."""
    root = Path(dataset_root)
    available_ids: List[str] = []
    missing_ids: List[str] = []
    for entry in GRAPEVINE_POC_SAMPLE_MANIFEST:
        dat_p, hdr_p = resolve_grapevine_sample_paths(entry, dataset_root=root)
        if dat_p.is_file() and hdr_p.is_file():
            available_ids.append(entry.image_id)
        else:
            missing_ids.append(entry.image_id)
    return {
        "dataset_root": str(root),
        "root_exists": root.is_dir(),
        "total_expected": len(GRAPEVINE_POC_SAMPLE_MANIFEST),
        "available_sample_ids": tuple(available_ids),
        "missing_sample_ids": tuple(missing_ids),
        "all_present": len(missing_ids) == 0,
    }


def load_grapevine_sample_cube(
    sample_id: str,
    dataset_root: str | Path = DEFAULT_GRAPEVINE_POC_DIR,
) -> Tuple[GrapevineAcquisitionSpec, HyperspectralCube]:
    """Authenticate and load one verified Grapevine reflectance cube cleanly."""
    entry = get_grapevine_sample_spec(sample_id)
    root = Path(dataset_root)
    dat_path, hdr_path = resolve_grapevine_sample_paths(entry, dataset_root=root)
    if not dat_path.is_file() or not hdr_path.is_file():
        raise FileNotFoundError(
            f"Sample '{sample_id}' ({entry.directory_name}) files not found under '{root}'. "
            f"Expected '{dat_path.name}' and '{hdr_path.name}'."
        )
    cube = verify_and_load_grapevine_reflectance_cube(
        binary_path=dat_path,
        hdr_path=hdr_path,
        use_memmap=False,
        dataset_root=root,
    )
    return entry, cube


def build_grapevine_display_composites(
    cube: HyperspectralCube,
    config: Optional[GrapevineMaskConfig] = None,
) -> Dict[str, Any]:
    """Build display-stretched Visible RGB and CIR False-Color composites dynamically."""
    cfg = config or GrapevineMaskConfig()
    rgb = _make_rgb_composite(cube, cfg)

    sel_r, red = extract_band_by_wavelength(
        cube, cfg.target_red_nm, role="RED", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_g, green = extract_band_by_wavelength(
        cube, cfg.target_green_nm, role="GREEN", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_b, blue = extract_band_by_wavelength(
        cube, cfg.target_blue_nm, role="BLUE", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    sel_n, nir = extract_band_by_wavelength(
        cube, cfg.target_nir_nm, role="NIR", tolerance_nm=cfg.wavelength_tolerance_nm
    )
    assert red is not None and green is not None and blue is not None and nir is not None

    cir_raw = np.stack([nir, red, green], axis=2).astype(np.float32)
    cir_scale = np.array([0.65, 0.45, 0.45], dtype=np.float32)
    cir = np.clip(np.nan_to_num(cir_raw, nan=0.0, posinf=1.0, neginf=0.0) / cir_scale, 0.0, 1.0)

    return {
        "rgb": rgb,
        "rgb_bands_nm": (
            float(sel_r.selected_wavelength),
            float(sel_g.selected_wavelength),
            float(sel_b.selected_wavelength),
        ),
        "cir": cir,
        "cir_bands_nm": (
            float(sel_n.selected_wavelength),
            float(sel_r.selected_wavelength),
            float(sel_g.selected_wavelength),
        ),
    }


def build_conservative_mask_rgb(cons_res: CandidateMaskResult) -> np.ndarray:
    """Render the 5-class Task 7E conservative mask palette as `(H, W, 3)` RGB."""
    palette = np.array(
        [
            [0.16, 0.20, 0.28],  # 0 background
            [0.55, 0.82, 0.95],  # 1 calibration_puck
            [1.00, 0.78, 0.05],  # 2 uncertain
            [0.15, 0.62, 0.28],  # 3 candidate_leaf
            [0.95, 0.12, 0.58],  # 4 potential_specular_glare
        ],
        dtype=np.float32,
    )
    return palette[cons_res.label_map]


def build_inclusive_mask_rgb(inc_res: InclusiveCandidateMaskResult) -> np.ndarray:
    """Render the 7-class Task 7E-R2 inclusive mask palette as `(H, W, 3)` RGB."""
    palette = np.array(
        [
            [0.16, 0.20, 0.28],  # 0 background
            [0.55, 0.82, 0.95],  # 1 calibration_puck
            [1.00, 0.78, 0.05],  # 2 uncertain
            [0.15, 0.62, 0.28],  # 3 conservative_candidate_leaf
            [0.00, 0.88, 0.96],  # 4 inclusive_leaf_extension (cyan)
            [0.95, 0.12, 0.58],  # 5 potential_specular_glare (magenta)
            [0.48, 0.25, 0.78],  # 6 internal_shadow_candidate (purple)
        ],
        dtype=np.float32,
    )
    return palette[inc_res.label_map]


def build_comparison_overlay_rgb(
    rgb: np.ndarray,
    inc_res: InclusiveCandidateMaskResult,
) -> np.ndarray:
    """Blend conservative core, recovered extension, glare, and shadow onto visible RGB."""
    blend = rgb.copy()
    blend[inc_res.conservative_candidate_leaf] = (
        blend[inc_res.conservative_candidate_leaf] * 0.62 + np.array([0.10, 0.65, 0.25], dtype=np.float32) * 0.38
    )
    blend[inc_res.inclusive_leaf_extension] = np.array([0.00, 0.90, 1.00], dtype=np.float32)
    blend[inc_res.internal_shadow_candidate] = np.array([0.55, 0.28, 0.88], dtype=np.float32)
    blend[inc_res.potential_specular_glare] = np.array([0.95, 0.12, 0.58], dtype=np.float32)
    return np.clip(blend, 0.0, 1.0)


def compute_grapevine_supported_indices(
    cube: HyperspectralCube,
    eval_mask: Optional[np.ndarray] = None,
    tolerance_nm: float = 20.0,
    savi_l: float = 0.5,
) -> Tuple[Dict[str, VegetationIndexResult], pd.DataFrame]:
    """Compute the 5 Specim IQ supported indices (NDVI, NDRE, GNDVI, SAVI, PRI) and stats."""
    results = calculate_index_suite(
        cube,
        selected_indices=GRAPEVINE_SUPPORTED_INDICES,
        tolerance_nm=tolerance_nm,
        savi_L=savi_l,
    )

    rows: List[Dict[str, Any]] = []
    for name in GRAPEVINE_SUPPORTED_INDICES:
        res = results.get(name)
        if res is None:
            continue
        band_desc = ", ".join(
            f"{role}: {sel.selected_wavelength:.2f} nm"
            for role, sel in res.band_selections.items()
            if sel.selected_wavelength is not None
        )
        stats = compute_index_statistics(res.index_map, mask=eval_mask) if (res.is_available and res.index_map is not None) else None
        rows.append(
            {
                "Index": name,
                "Status": res.status.value,
                "Selected Wavelengths": band_desc or "Unavailable",
                "Valid Pixels": stats.valid_pixel_count if stats else 0,
                "Mean": round(stats.mean_val, 4) if stats else float("nan"),
                "Std": round(stats.std_val, 4) if stats else float("nan"),
                "Min": round(stats.min_val, 4) if stats else float("nan"),
                "Q25": round(stats.p25_val, 4) if stats else float("nan"),
                "Median": round(stats.median_val, 4) if stats else float("nan"),
                "Q75": round(stats.p75_val, 4) if stats else float("nan"),
                "Max": round(stats.max_val, 4) if stats else float("nan"),
            }
        )
    return results, pd.DataFrame(rows)


def extract_grapevine_spectrum(
    cube: HyperspectralCube,
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
) -> Dict[str, Any]:
    """Extract raw unclipped reflectance spectrum for one pixel or rectangular region."""
    if not cube.has_wavelengths or cube.wavelengths is None:
        raise ValueError("Spectral extraction requires calibrated cube wavelengths.")
    if not (0 <= row_start < row_end <= cube.height and 0 <= col_start < col_end <= cube.width):
        raise ValueError(
            f"Selection bounds rows=[{row_start}, {row_end}), cols=[{col_start}, {col_end}) "
            f"exceed cube shape ({cube.height}, {cube.width})."
        )

    patch = cube.cube[row_start:row_end, col_start:col_end, :]
    flat = patch.reshape(-1, cube.bands)
    finite_rows = np.all(np.isfinite(flat), axis=1)
    total_px = int(flat.shape[0])
    finite_px = int(np.count_nonzero(finite_rows))
    if finite_px == 0:
        raise ValueError("Selected pixel/region contains zero pixels with fully finite reflectance spectra.")

    valid_spectra = flat[finite_rows]
    mean_spec = np.mean(valid_spectra, axis=0)
    std_spec = np.std(valid_spectra, axis=0) if finite_px > 1 else np.zeros(cube.bands, dtype=np.float64)
    q25_spec = np.percentile(valid_spectra, 25, axis=0) if finite_px > 1 else mean_spec.copy()
    q75_spec = np.percentile(valid_spectra, 75, axis=0) if finite_px > 1 else mean_spec.copy()

    is_single_pixel = (row_end - row_start == 1) and (col_end - col_start == 1)
    return {
        "mode": "single_pixel" if is_single_pixel else "region",
        "row_start": int(row_start),
        "row_end": int(row_end),
        "col_start": int(col_start),
        "col_end": int(col_end),
        "pixel_count": total_px,
        "finite_pixel_count": finite_px,
        "wavelengths": np.asarray(cube.wavelengths, dtype=np.float64),
        "wavelength_unit": cube.wavelength_unit or "nm",
        "mean_spectrum": mean_spec,
        "std_spectrum": std_spec,
        "q25_spectrum": q25_spec,
        "q75_spectrum": q75_spec,
    }


def build_grapevine_mask_comparison_dataframe(
    cons_res: CandidateMaskResult,
    inc_res: InclusiveCandidateMaskResult,
) -> pd.DataFrame:
    """Build class-by-class pixel count, percentage, and delta summary across pipelines."""
    total_px = int(inc_res.label_map.size)
    rows = [
        ("background", int(cons_res.background.sum()), int(inc_res.background.sum())),
        ("calibration_puck", int(cons_res.calibration_puck.sum()), int(inc_res.calibration_puck.sum())),
        ("uncertain", int(cons_res.uncertain.sum()), int(inc_res.uncertain.sum())),
        (
            "conservative_candidate_leaf (non-glare)",
            int(cons_res.candidate_leaf.sum()),
            int(inc_res.conservative_candidate_leaf.sum()),
        ),
        (
            "inclusive_leaf_extension (recovered)",
            0,
            int(inc_res.inclusive_leaf_extension.sum()),
        ),
        (
            "potential_specular_glare",
            int(cons_res.potential_specular_glare.sum()),
            int(inc_res.potential_specular_glare.sum()),
        ),
        (
            "internal_shadow_candidate",
            0,
            int(inc_res.internal_shadow_candidate.sum()),
        ),
        (
            "TOTAL CANDIDATE LEAF (with glare)",
            int(cons_res.candidate_leaf_total.sum()),
            int(inc_res.inclusive_leaf_total.sum()),
        ),
    ]
    records: List[Dict[str, Any]] = []
    for name, c_px, i_px in rows:
        delta = i_px - c_px
        records.append(
            {
                "Class / Summary Group": name,
                "Conservative (px)": c_px,
                "Conservative (%)": round(c_px / total_px * 100.0, 2) if total_px else 0.0,
                "Inclusive (px)": i_px,
                "Inclusive (%)": round(i_px / total_px * 100.0, 2) if total_px else 0.0,
                "Delta (Inc - Cons px)": delta,
                "Delta (% pts)": round(delta / total_px * 100.0, 2) if total_px else 0.0,
            }
        )
    return pd.DataFrame(records)


def run_grapevine_sample_analysis(
    cube: HyperspectralCube,
    tolerance_nm: float = 20.0,
    savi_l: float = 0.5,
) -> Dict[str, Any]:
    """Run conservative masking, inclusive masking, composites, and 5 supported indices."""
    mask_cfg = GrapevineMaskConfig(wavelength_tolerance_nm=float(tolerance_nm))
    inc_cfg = GrapevineInclusiveMaskConfig(
        conservative_config=mask_cfg,
        wavelength_tolerance_nm=float(tolerance_nm),
    )
    cons_res = build_grapevine_candidate_leaf_mask(cube, config=mask_cfg)
    inc_res = build_grapevine_inclusive_candidate_leaf_mask(cube, config=inc_cfg)
    composites = build_grapevine_display_composites(cube, config=mask_cfg)
    index_results, full_index_df = compute_grapevine_supported_indices(
        cube, eval_mask=None, tolerance_nm=tolerance_nm, savi_l=savi_l
    )
    _, leaf_index_df = compute_grapevine_supported_indices(
        cube, eval_mask=inc_res.inclusive_leaf_total, tolerance_nm=tolerance_nm, savi_l=savi_l
    )
    summary_df = build_grapevine_mask_comparison_dataframe(cons_res, inc_res)
    return {
        "conservative": cons_res,
        "inclusive": inc_res,
        "composites": composites,
        "index_results": index_results,
        "full_index_stats_df": full_index_df,
        "leaf_index_stats_df": leaf_index_df,
        "mask_comparison_df": summary_df,
    }
