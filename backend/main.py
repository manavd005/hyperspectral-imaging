"""
FastAPI Backend for HyperCrop Health Intelligence Web Application (Task 10A).

Wraps existing verified Python modules cleanly without duplicating scientific math:
- Authenticated loading: ``src.datasets.grapevine`` & ``src.datasets.grapevine_dashboard``
- Conservative (5-class, Task 7E + R2-R3) & Inclusive (7-class, Task 7E-R2) masks
- Supported vegetation indices: NDVI, NDRE, GNDVI, SAVI, PRI (NDWI omitted)
- 204-band Specim IQ single-pixel and ROI spectral reflectance extraction

Memory & Caching Policy:
- Keeps at most one authenticated (512, 512, 204) cube (~204 MiB) cached in RAM
  at any time so a standard laptop never holds all 8 cubes simultaneously.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import gc
import io
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from src.datasets.grapevine import (
    GRAPEVINE_DATASET_DOI,
    GRAPEVINE_PAPER_DOI,
    GRAPEVINE_POC_SAMPLE_MANIFEST,
    GRAPEVINE_SUPPORTED_INDICES,
    GRAPEVINE_UNSUPPORTED_INDICES,
    GrapevineRadiometricConfig,
)
from src.datasets.grapevine_dashboard import (
    DEFAULT_GRAPEVINE_POC_DIR,
    build_comparison_overlay_rgb,
    build_conservative_mask_rgb,
    build_inclusive_mask_rgb,
    check_grapevine_dataset_availability,
    compute_grapevine_supported_indices,
    extract_grapevine_spectrum,
    get_grapevine_sample_spec,
    list_grapevine_sample_ids,
    load_grapevine_sample_cube,
    run_grapevine_sample_analysis,
)
from src.datasets.grapevine_inclusive_leaf_analysis import INCLUSIVE_MASK_LABEL_NAMES
from src.datasets.uav_field import (
    CANOPY_CONDITION_LEGEND,
    DEFAULT_UAV_FIELD_DIR,
    UAVINE_DATASET_DOI,
    UAVINE_LICENSE,
    UAVINE_REPOSITORY_URL,
    UavFieldCube,
    compute_uav_composites,
    compute_uav_vegetation_indices,
    discover_uav_flights,
    extract_uav_region_summary,
)
from src.models.potato_disease import (
    DEFAULT_POTATO_DATA_DIR,
    DEFAULT_POTATO_META_PATH,
    DEFAULT_POTATO_MODEL_PATH,
    PEARL_MILLET_BLOCKER_INFO,
    list_heldout_potato_tiles,
    predict_potato_tile_boxes,
)

# -----------------------------------------------------------------------------
# Plain-language scientific explanations for non-HSI users
# -----------------------------------------------------------------------------

INDEX_PLAIN_DESCRIPTIONS: Dict[str, str] = {
    "NDVI": (
        "Normalized Difference Vegetation Index compares near-infrared leaf cell scattering against "
        "red light absorption by chlorophyll. Higher values indicate denser or greener foliage."
    ),
    "NDRE": (
        "Normalized Difference Red-Edge uses the steep red-edge transition (~706 nm) and stays "
        "sensitive to chlorophyll variation even when broad red bands saturate."
    ),
    "GNDVI": (
        "Green NDVI replaces the red band with green reflectance (~549 nm), highlighting leaf greenness "
        "and pigment shifts relative to near-infrared structure."
    ),
    "SAVI": (
        "Soil-Adjusted Vegetation Index dampens background tray or soil brightness using factor L, "
        "helping separate leaf reflectance from surrounding dark surfaces."
    ),
    "PRI": (
        "Photochemical Reflectance Index tracks subtle reflectance shifts between 531 nm and 569 nm "
        "linked to xanthophyll cycle light-use dynamics; values near or below zero often accompany stress."
    ),
}

MASK_CLASS_LEGEND: List[Dict[str, Any]] = [
    {
        "id": 0,
        "key": "background",
        "label": "Background / Tray",
        "color": "#293347",
        "description": "Dark background imaging tray and halogen illumination floor cleanly excluded from foliage.",
    },
    {
        "id": 1,
        "key": "calibration_puck",
        "label": "Calibration Puck & Rim",
        "color": "#8cd1f2",
        "description": "White Spectralon SRS-40-010 reflectance target and its dark holder housing.",
    },
    {
        "id": 2,
        "key": "uncertain",
        "label": "Uncertain / Cast Shadow",
        "color": "#ffc70d",
        "description": "Exterior cast tray shadows, mixed boundary transitions, or unresolved pixels left unlabelled safely.",
    },
    {
        "id": 3,
        "key": "conservative_candidate_leaf",
        "label": "Conservative Candidate Leaf",
        "color": "#269e47",
        "description": "High-confidence green leaf interior identified by the strict Task 7E+R3 baseline.",
    },
    {
        "id": 4,
        "key": "inclusive_leaf_extension",
        "label": "Inclusive Leaf Extension",
        "color": "#00e0f5",
        "description": "Discoloured (red/chlorotic) leaf margins and interior blotches attached to core foliage (Task 7E-R2).",
    },
    {
        "id": 5,
        "key": "potential_specular_glare",
        "label": "Potential Specular Glare",
        "color": "#f21f94",
        "description": "Shiny leaf ridges showing multi-band physical reflectance > 1.0 preserved unclipped.",
    },
    {
        "id": 6,
        "key": "internal_shadow_candidate",
        "label": "Internal-Shadow Candidate",
        "color": "#7a40c7",
        "description": "Dark self-shadowed folds enclosed inside the leaf silhouette, kept separate from leaf averages.",
    },
]

# -----------------------------------------------------------------------------
# Single-Cube Bounded Cache (Laptop Memory Safe)
# -----------------------------------------------------------------------------

_CACHE_LOCK = threading.Lock()
_CUBE_CACHE: "OrderedDict[Tuple[str, str], Tuple[Any, Any]]" = OrderedDict()
_ANALYSIS_CACHE: "OrderedDict[Tuple[str, str, float, float], Dict[str, Any]]" = OrderedDict()
_INDEX_MAP_PNG_CACHE: "OrderedDict[Tuple[str, str, float, float], Dict[str, str]]" = OrderedDict()


def get_configured_dataset_root() -> Path:
    """Resolve current Grapevine POC dataset directory (supports env override for tests)."""
    env_val = os.environ.get("HYPERCROP_GRAPEVINE_DIR", "").strip()
    return Path(env_val) if env_val else DEFAULT_GRAPEVINE_POC_DIR


def _evict_cube_cache_if_needed(keep_key: Optional[Tuple[str, str]] = None) -> None:
    while len(_CUBE_CACHE) > 1:
        oldest_key, _ = next(iter(_CUBE_CACHE.items()))
        if oldest_key == keep_key and len(_CUBE_CACHE) == 1:
            break
        _CUBE_CACHE.popitem(last=False)
        gc.collect()


def _get_or_load_cube(sample_id: str, dataset_root: Path) -> Tuple[Any, Any]:
    """Authenticate and cache at most 1 cube at a time."""
    try:
        get_grapevine_sample_spec(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    key = (str(dataset_root.resolve()) if dataset_root.exists() else str(dataset_root), sample_id)
    with _CACHE_LOCK:
        if key in _CUBE_CACHE:
            _CUBE_CACHE.move_to_end(key)
            return _CUBE_CACHE[key]

        try:
            entry, cube = load_grapevine_sample_cube(sample_id=sample_id, dataset_root=dataset_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Cube validation failed: {exc}") from exc

        _CUBE_CACHE.clear()
        _CUBE_CACHE[key] = (entry, cube)
        _evict_cube_cache_if_needed(keep_key=key)
        return entry, cube


def _get_or_run_analysis(
    sample_id: str,
    dataset_root: Path,
    tolerance_nm: float = 20.0,
    savi_l: float = 0.5,
) -> Tuple[Any, Any, Dict[str, Any]]:
    entry, cube = _get_or_load_cube(sample_id, dataset_root)
    a_key = (str(dataset_root.resolve()), sample_id, round(float(tolerance_nm), 3), round(float(savi_l), 3))
    with _CACHE_LOCK:
        if a_key in _ANALYSIS_CACHE:
            _ANALYSIS_CACHE.move_to_end(a_key)
            return entry, cube, _ANALYSIS_CACHE[a_key]
        analysis = run_grapevine_sample_analysis(cube, tolerance_nm=float(tolerance_nm), savi_l=float(savi_l))
        _ANALYSIS_CACHE[a_key] = analysis
        while len(_ANALYSIS_CACHE) > 2:
            _ANALYSIS_CACHE.popitem(last=False)
            gc.collect()
        return entry, cube, analysis


def _rgb_array_to_data_url(arr: np.ndarray) -> str:
    """Encode `(H, W, 3)` float [0, 1] array as fast PNG data URL."""
    clipped = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    u8 = (clipped * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(u8, mode="RGB").save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_index_heatmap_data_url(idx_name: str, index_map: np.ndarray, subtitle: str) -> str:
    """Render compact heatmap with colorbar for one vegetation index."""
    fig, ax = plt.subplots(figsize=(4.4, 3.8), dpi=130)
    vmin, vmax = (-0.25, 0.25) if idx_name == "PRI" else (-0.2, 0.9)
    cmap_name = "RdBu_r" if idx_name == "PRI" else "RdYlGn"
    im = ax.imshow(index_map, cmap=cmap_name, vmin=vmin, vmax=vmax, origin="upper")
    ax.set_title(f"{idx_name} ({subtitle})", fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 255, 511])
    ax.set_yticks([0, 255, 511])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# -----------------------------------------------------------------------------
# Request / Response Models
# -----------------------------------------------------------------------------

class SpectrumRequest(BaseModel):
    mode: Literal["single_pixel", "region"] = "single_pixel"
    col: Optional[int] = Field(default=256, ge=0, description="Single-pixel X coordinate (0-indexed)")
    row: Optional[int] = Field(default=256, ge=0, description="Single-pixel Y coordinate (0-indexed)")
    col_start: Optional[int] = Field(default=180, ge=0)
    col_end: Optional[int] = Field(default=230, ge=1)
    row_start: Optional[int] = Field(default=180, ge=0)
    row_end: Optional[int] = Field(default=230, ge=1)


# -----------------------------------------------------------------------------
# FastAPI App & Routes
# -----------------------------------------------------------------------------

app = FastAPI(
    title="HyperCrop Health Intelligence API",
    description="Local scientific API wrapping verified Grapevine Specim IQ analysis pipelines.",
    version="10A-1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    root = get_configured_dataset_root()
    avail = check_grapevine_dataset_availability(root)
    active_sample = next(reversed(_CUBE_CACHE))[1] if _CUBE_CACHE else None
    return {
        "status": "ok",
        "dataset_doi": GRAPEVINE_DATASET_DOI,
        "dataset_availability": avail,
        "active_cached_sample": active_sample,
        "supported_indices": list(GRAPEVINE_SUPPORTED_INDICES),
        "unsupported_indices": list(GRAPEVINE_UNSUPPORTED_INDICES),
        "scientific_policy": (
            "Descriptive and exploratory spectral analysis across 8 Specim IQ POC cubes only; "
            "no disease classification or pixel lesion ground truth is claimed."
        ),
    }


@app.get("/api/samples")
def api_samples() -> Dict[str, Any]:
    root = get_configured_dataset_root()
    avail = check_grapevine_dataset_availability(root)
    avail_set = set(avail["available_sample_ids"])
    cfg = GrapevineRadiometricConfig()

    samples: List[Dict[str, Any]] = []
    for entry in GRAPEVINE_POC_SAMPLE_MANIFEST:
        samples.append(
            {
                "sample_id": entry.image_id,
                "directory_name": entry.directory_name,
                "variety": entry.variety,
                "plot_location": entry.plot_location,
                "condition": entry.symptom,
                "acquisition_date": entry.acquisition_date,
                "collection_date": entry.collection_date,
                "available_locally": entry.image_id in avail_set,
                "dualex": {
                    "chl": entry.dualex_chl,
                    "flav": entry.dualex_flav,
                    "nbi": entry.dualex_nbi,
                },
            }
        )

    return {
        "dataset_doi": GRAPEVINE_DATASET_DOI,
        "paper_doi": GRAPEVINE_PAPER_DOI,
        "sensor": cfg.sensor_type,
        "cube_dimensions": {
            "height": cfg.expected_shape[0],
            "width": cfg.expected_shape[1],
            "bands": cfg.expected_shape[2],
        },
        "wavelength_range_nm": [float(cfg.expected_wavelengths_nm[0]), float(cfg.expected_wavelengths_nm[-1])],
        "calibration_standard": cfg.calibration_standard,
        "supported_indices": list(GRAPEVINE_SUPPORTED_INDICES),
        "unsupported_indices": list(GRAPEVINE_UNSUPPORTED_INDICES),
        "dataset_availability": avail,
        "samples": samples,
    }


@app.get("/api/samples/{sample_id}/metadata")
def api_sample_metadata(sample_id: str) -> Dict[str, Any]:
    root = get_configured_dataset_root()
    entry, cube = _get_or_load_cube(sample_id, root)
    cfg = GrapevineRadiometricConfig()
    assert cube.wavelengths is not None
    return {
        "sample_id": entry.image_id,
        "directory_name": entry.directory_name,
        "dat_filename": entry.dat_filename,
        "hdr_filename": entry.hdr_filename,
        "variety": entry.variety,
        "plot_location": entry.plot_location,
        "condition": entry.symptom,
        "acquisition_date": entry.acquisition_date,
        "collection_date": entry.collection_date,
        "dimensions": {"height": cube.height, "width": cube.width, "bands": cube.bands},
        "dtype": str(cube.cube.dtype),
        "radiometric_status": cube.radiometric_status,
        "wavelength_range_nm": [float(cube.wavelengths[0]), float(cube.wavelengths[-1])],
        "wavelength_unit": cube.wavelength_unit,
        "non_uniform_grid": True,
        "md5_verified": {"dat": entry.dat_md5, "hdr": entry.hdr_md5},
        "calibration": {
            "standard": cfg.calibration_standard,
            "illumination": cfg.illumination_setup,
            "formula": cfg.calibration_formula,
        },
        "dualex_leaf_level": {
            "chl": entry.dualex_chl,
            "flav": entry.dualex_flav,
            "nbi": entry.dualex_nbi,
            "disclaimer": "Whole-leaf optical meter values; not pixel-level disease truth.",
        },
    }


@app.get("/api/samples/{sample_id}/visualizations")
def api_sample_visualizations(
    sample_id: str,
    tolerance_nm: float = Query(default=20.0, ge=5.0, le=30.0),
) -> Dict[str, Any]:
    root = get_configured_dataset_root()
    entry, cube, analysis = _get_or_run_analysis(sample_id, root, tolerance_nm=tolerance_nm, savi_l=0.5)
    comps = analysis["composites"]
    cons_res = analysis["conservative"]
    inc_res = analysis["inclusive"]

    rgb = comps["rgb"]
    cir = comps["cir"]
    cons_rgb = build_conservative_mask_rgb(cons_res)
    inc_rgb = build_inclusive_mask_rgb(inc_res)
    overlay_rgb = build_comparison_overlay_rgb(rgb, inc_res)

    return {
        "sample_id": entry.image_id,
        "dimensions": {"height": cube.height, "width": cube.width, "bands": cube.bands},
        "bands_nm": {
            "rgb": list(comps["rgb_bands_nm"]),
            "cir": list(comps["cir_bands_nm"]),
        },
        "images": {
            "rgb": _rgb_array_to_data_url(rgb),
            "cir": _rgb_array_to_data_url(cir),
            "conservative_mask": _rgb_array_to_data_url(cons_rgb),
            "inclusive_mask": _rgb_array_to_data_url(inc_rgb),
            "comparison_overlay": _rgb_array_to_data_url(overlay_rgb),
        },
        "legend": MASK_CLASS_LEGEND,
    }


@app.get("/api/samples/{sample_id}/indices")
def api_sample_indices(
    sample_id: str,
    tolerance_nm: float = Query(default=20.0, ge=5.0, le=30.0),
    savi_l: float = Query(default=0.5, ge=0.1, le=1.0),
    scope: Literal["inclusive_leaf", "conservative_leaf", "full_scene"] = Query(default="inclusive_leaf"),
) -> Dict[str, Any]:
    root = get_configured_dataset_root()
    entry, cube, analysis = _get_or_run_analysis(sample_id, root, tolerance_nm=tolerance_nm, savi_l=savi_l)
    cons_res = analysis["conservative"]
    inc_res = analysis["inclusive"]
    idx_results = analysis["index_results"]

    if scope == "inclusive_leaf":
        stats_df = analysis["leaf_index_stats_df"]
    elif scope == "conservative_leaf":
        _, stats_df = compute_grapevine_supported_indices(
            cube, eval_mask=cons_res.candidate_leaf_total, tolerance_nm=tolerance_nm, savi_l=savi_l
        )
    else:
        stats_df = analysis["full_index_stats_df"]

    png_key = (str(root.resolve()), sample_id, round(float(tolerance_nm), 3), round(float(savi_l), 3))
    with _CACHE_LOCK:
        cached_heatmaps = _INDEX_MAP_PNG_CACHE.get(png_key)
        if cached_heatmaps is None:
            cached_heatmaps = {}
            for idx_name in GRAPEVINE_SUPPORTED_INDICES:
                res = idx_results.get(idx_name)
                if res is not None and res.is_available and res.index_map is not None:
                    wls_txt = "/".join(
                        f"{sel.selected_wavelength:.0f}"
                        for sel in res.band_selections.values()
                        if sel.selected_wavelength is not None
                    )
                    cached_heatmaps[idx_name] = _render_index_heatmap_data_url(idx_name, res.index_map, f"{wls_txt} nm")
            _INDEX_MAP_PNG_CACHE[png_key] = cached_heatmaps
            while len(_INDEX_MAP_PNG_CACHE) > 2:
                _INDEX_MAP_PNG_CACHE.popitem(last=False)
        else:
            _INDEX_MAP_PNG_CACHE.move_to_end(png_key)

    stats_by_name = {row["Index"]: row for _, row in stats_df.iterrows()}
    items: List[Dict[str, Any]] = []
    for idx_name in GRAPEVINE_SUPPORTED_INDICES:
        res = idx_results.get(idx_name)
        srow = stats_by_name.get(idx_name, {})
        items.append(
            {
                "name": idx_name,
                "formula": res.formula if res else "",
                "status": res.status.value if res else "Unavailable",
                "selected_wavelengths": srow.get("Selected Wavelengths", "Unavailable"),
                "plain_explanation": INDEX_PLAIN_DESCRIPTIONS.get(idx_name, ""),
                "heatmap_image": cached_heatmaps.get(idx_name),
                "statistics": {
                    "valid_pixels": int(srow.get("Valid Pixels", 0)),
                    "mean": None if np.isnan(srow.get("Mean", float("nan"))) else float(srow["Mean"]),
                    "std": None if np.isnan(srow.get("Std", float("nan"))) else float(srow["Std"]),
                    "min": None if np.isnan(srow.get("Min", float("nan"))) else float(srow["Min"]),
                    "q25": None if np.isnan(srow.get("Q25", float("nan"))) else float(srow["Q25"]),
                    "median": None if np.isnan(srow.get("Median", float("nan"))) else float(srow["Median"]),
                    "q75": None if np.isnan(srow.get("Q75", float("nan"))) else float(srow["Q75"]),
                    "max": None if np.isnan(srow.get("Max", float("nan"))) else float(srow["Max"]),
                },
            }
        )

    return {
        "sample_id": entry.image_id,
        "scope": scope,
        "tolerance_nm": float(tolerance_nm),
        "savi_l": float(savi_l),
        "indices": items,
        "unavailable_indices": [
            {
                "name": "NDWI",
                "reason": "Requires ~1240 nm SWIR band, outside Specim IQ upper bound (1003.58 nm); omitted to prevent invalid visible/NIR substitution.",
            }
        ],
        "disclaimer": (
            "Vegetation indices are optical spectral indicators computed from reflectance bands; "
            "they do not independently diagnose grapevine diseases or pathogen infection."
        ),
    }


@app.get("/api/samples/{sample_id}/segmentation")
def api_sample_segmentation(
    sample_id: str,
    tolerance_nm: float = Query(default=20.0, ge=5.0, le=30.0),
) -> Dict[str, Any]:
    root = get_configured_dataset_root()
    entry, _, analysis = _get_or_run_analysis(sample_id, root, tolerance_nm=tolerance_nm, savi_l=0.5)
    cons_res = analysis["conservative"]
    inc_res = analysis["inclusive"]
    comp_df = analysis["mask_comparison_df"]

    return {
        "sample_id": entry.image_id,
        "summary": {
            "total_pixels": int(inc_res.stats["total_pixels"]),
            "conservative_leaf_total_pixels": int(cons_res.stats["candidate_leaf_total_pixels"]),
            "conservative_leaf_total_pct": round(float(cons_res.stats["candidate_leaf_total_pct"]), 2),
            "inclusive_leaf_total_pixels": int(inc_res.stats["inclusive_leaf_total_pixels"]),
            "inclusive_leaf_total_pct": round(float(inc_res.stats["inclusive_leaf_total_pct"]), 2),
            "recovered_extension_pixels": int(inc_res.stats["recovered_pixels"]),
            "recovered_pct_of_conservative": round(float(inc_res.stats["recovered_pct_of_conservative_leaf"]), 2),
            "recovered_interior_holes": int(inc_res.stats["recovered_interior_hole_pixels"]),
            "recovered_exterior_margins": int(inc_res.stats["recovered_exterior_margin_pixels"]),
            "internal_shadow_pixels": int(inc_res.stats["internal_shadow_candidate_pixels"]),
            "internal_shadow_pct": round(float(inc_res.stats["internal_shadow_candidate_pct"]), 2),
            "specular_glare_pixels": int(inc_res.stats["potential_specular_glare_pixels"]),
            "glare_pct_within_leaf": round(float(inc_res.stats["glare_pct_within_inclusive_leaf"]), 2),
            "uncertain_conservative_pixels": int(cons_res.stats["uncertain_pixels"]),
            "uncertain_inclusive_pixels": int(inc_res.stats["uncertain_pixels"]),
            "calibration_puck_pixels": int(inc_res.stats["calibration_puck_pixels"]),
            "background_pixels": int(inc_res.stats["background_pixels"]),
        },
        "comparison_rows": comp_df.to_dict(orient="records"),
        "explanations": {
            "conservative_vs_inclusive": (
                "The conservative mask (Task 7E+R3) isolates high-confidence green leaf interiors (NDVI >= 0.45, NIR >= 0.18). "
                "The inclusive mask (Task 7E-R2) preserves that core and recovers red or chlorotic leaf margins/holes attached "
                "within 24 px that show clear vegetative red-edge and NIR reflection without admitting tray gradients or cast shadows."
            ),
            "uncertain_vs_internal_shadow": (
                "Uncertain pixels sit on unresolved mixed tray edges or external cast shadows outside the leaf silhouette. "
                "Internal-shadow candidates are dark, high-NDVI creases enclosed strictly inside the leaf silhouette, kept separate "
                "from uncertain background and leaf reflectance means."
            ),
        },
    }


@app.post("/api/samples/{sample_id}/spectrum")
def api_sample_spectrum(sample_id: str, payload: SpectrumRequest) -> Dict[str, Any]:
    root = get_configured_dataset_root()
    entry, cube, analysis = _get_or_run_analysis(sample_id, root, tolerance_nm=20.0, savi_l=0.5)
    inc_res = analysis["inclusive"]

    if payload.mode == "single_pixel":
        if payload.col is None or payload.row is None:
            raise HTTPException(status_code=422, detail="'col' and 'row' are required for single_pixel mode.")
        r0, r1 = int(payload.row), int(payload.row) + 1
        c0, c1 = int(payload.col), int(payload.col) + 1
    else:
        if None in (payload.col_start, payload.col_end, payload.row_start, payload.row_end):
            raise HTTPException(
                status_code=422,
                detail="'col_start', 'col_end', 'row_start', and 'row_end' are required for region mode.",
            )
        r0, r1 = int(payload.row_start), int(payload.row_end)
        c0, c1 = int(payload.col_start), int(payload.col_end)

    try:
        spec = extract_grapevine_spectrum(cube, r0, r1, c0, c1)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sub_labels = inc_res.label_map[r0:r1, c0:c1]
    unique_ids, counts = np.unique(sub_labels, return_counts=True)
    class_breakdown = {
        INCLUSIVE_MASK_LABEL_NAMES.get(int(cid), str(cid)): int(cnt)
        for cid, cnt in zip(unique_ids, counts)
    }

    mean_arr = spec["mean_spectrum"]
    return {
        "sample_id": entry.image_id,
        "mode": spec["mode"],
        "bounds": {
            "row_start": spec["row_start"],
            "row_end": spec["row_end"],
            "col_start": spec["col_start"],
            "col_end": spec["col_end"],
        },
        "pixel_count": spec["pixel_count"],
        "finite_pixel_count": spec["finite_pixel_count"],
        "wavelength_unit": spec["wavelength_unit"],
        "wavelengths": [round(float(w), 4) for w in spec["wavelengths"]],
        "mean_spectrum": [round(float(v), 6) for v in mean_arr],
        "std_spectrum": [round(float(v), 6) for v in spec["std_spectrum"]],
        "q25_spectrum": [round(float(v), 6) for v in spec["q25_spectrum"]],
        "q75_spectrum": [round(float(v), 6) for v in spec["q75_spectrum"]],
        "max_reflectance": round(float(np.max(mean_arr)), 4),
        "min_reflectance": round(float(np.min(mean_arr)), 4),
        "has_gt_one": bool(np.any(mean_arr > 1.0)),
        "class_breakdown": class_breakdown,
        "edge_flags": {
            "blue_edge_lt_nm": 406.0,
            "nir_edge_ge_nm": 985.0,
        },
    }


# -----------------------------------------------------------------------------
# UAV Hyperspectral Field Monitoring Endpoints (Task 10C)
# -----------------------------------------------------------------------------

_UAV_CUBE_CACHE: "OrderedDict[Tuple[str, str], UavFieldCube]" = OrderedDict()
_UAV_ANALYSIS_CACHE: "OrderedDict[Tuple[str, str, float], Dict[str, Any]]" = OrderedDict()


class UavRegionRequest(BaseModel):
    mode: Literal["single_pixel", "region"] = "region"
    col: Optional[int] = Field(default=1200, ge=0)
    row: Optional[int] = Field(default=1200, ge=0)
    col_start: Optional[int] = Field(default=900, ge=0)
    col_end: Optional[int] = Field(default=1350, ge=1)
    row_start: Optional[int] = Field(default=900, ge=0)
    row_end: Optional[int] = Field(default=1350, ge=1)


def get_configured_uav_root() -> Path:
    """Resolve current UAVINE field dataset directory (supports env override for tests)."""
    env_val = os.environ.get("HYPERCROP_UAV_DIR", "").strip()
    return Path(env_val) if env_val else DEFAULT_UAV_FIELD_DIR


def _rgb_preview_data_url(arr: np.ndarray, max_dim: int = 1000, nearest: bool = False) -> str:
    """Encode `(H, W, 3)` float [0, 1] array as a fast preview PNG scaled to at most `max_dim`."""
    clipped = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    u8 = (clipped * 255.0 + 0.5).astype(np.uint8)
    img = PILImage.fromarray(u8, mode="RGB")
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        resample = PILImage.Resampling.NEAREST if nearest else PILImage.Resampling.BILINEAR
        img = img.resize(new_size, resample=resample)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_uav_index_heatmap_data_url(
    idx_name: str,
    index_map: np.ndarray,
    subtitle: str,
    max_dim: int = 800,
) -> str:
    """Render aerial index heatmap preserving full native coordinate extent via clean striding."""
    h, w = index_map.shape
    step = max(1, int(np.ceil(max(h, w) / float(max_dim))))
    sampled = index_map[::step, ::step]

    fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=130)
    vmin, vmax = (-0.25, 0.25) if idx_name == "PRI" else (-0.1, 0.9)
    cmap_name = "RdBu_r" if idx_name == "PRI" else "RdYlGn"
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#111827")

    im = ax.imshow(
        sampled,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        extent=(0, w, h, 0),
        interpolation="nearest",
    )
    ax.set_title(f"{idx_name} ({subtitle})", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Sample (X px)", fontsize=8)
    ax.set_ylabel("Line (Y px)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _get_or_load_uav_cube(flight_id: str, uav_root: Path) -> Tuple[UavFieldCube, Dict[str, Any]]:
    flights = {f.flight_id: f for f in discover_uav_flights(uav_root)}
    if flight_id not in flights:
        raise HTTPException(
            status_code=404,
            detail=f"UAV flight '{flight_id}' not found under '{uav_root}'.",
        )
    key = (str(uav_root.resolve()) if uav_root.exists() else str(uav_root), flight_id)
    with _CACHE_LOCK:
        if key in _UAV_CUBE_CACHE:
            _UAV_CUBE_CACHE.move_to_end(key)
            uav = _UAV_CUBE_CACHE[key]
        else:
            for old_cube in _UAV_CUBE_CACHE.values():
                old_cube.close()
            _UAV_CUBE_CACHE.clear()
            try:
                uav = UavFieldCube(flights[flight_id])
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            _UAV_CUBE_CACHE[key] = uav
        return uav, flights[flight_id].__dict__


def _get_or_run_uav_analysis(
    flight_id: str,
    uav_root: Path,
    tolerance_nm: float = 20.0,
) -> Tuple[UavFieldCube, Dict[str, Any]]:
    uav, _ = _get_or_load_uav_cube(flight_id, uav_root)
    akey = (str(uav_root.resolve()), flight_id, round(float(tolerance_nm), 2))
    with _CACHE_LOCK:
        if akey in _UAV_ANALYSIS_CACHE:
            _UAV_ANALYSIS_CACHE.move_to_end(akey)
            return uav, _UAV_ANALYSIS_CACHE[akey]

        comps = compute_uav_composites(uav, tolerance_nm=float(tolerance_nm))
        idx_out = compute_uav_vegetation_indices(uav, tolerance_nm=float(tolerance_nm))

        heatmaps: Dict[str, str] = {}
        for item in idx_out["results"]:
            name = item["name"]
            if item["status"] == "Available" and name in idx_out["maps"]:
                heatmaps[name] = _render_uav_index_heatmap_data_url(
                    name,
                    idx_out["maps"][name],
                    item["selected_wavelengths"],
                )

        bundle = {
            "composites": comps,
            "indices_payload": idx_out,
            "heatmaps": heatmaps,
            "images": {
                "rgb": _rgb_preview_data_url(comps["rgb"], max_dim=1000, nearest=False),
                "cir": _rgb_preview_data_url(comps["cir"], max_dim=1000, nearest=False),
                "canopy_condition": (
                    _rgb_preview_data_url(idx_out["condition_rgb"], max_dim=1000, nearest=True)
                    if idx_out["condition_rgb"] is not None
                    else None
                ),
            },
        }
        _UAV_ANALYSIS_CACHE.clear()
        _UAV_ANALYSIS_CACHE[akey] = bundle
        gc.collect()
        return uav, bundle


@app.get("/api/uav/flights")
def api_uav_flights() -> Dict[str, Any]:
    root = get_configured_uav_root()
    flights = discover_uav_flights(root)
    gnss_txt = next(iter(sorted(root.rglob("GNSS points.txt"))), None) if root.exists() else None
    gnss_points: List[Dict[str, Any]] = []
    if gnss_txt is not None:
        for line in gnss_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) >= 4:
                try:
                    gnss_points.append(
                        {
                            "label": parts[0].strip(),
                            "lon": float(parts[1]),
                            "lat": float(parts[2]),
                            "alt_m": float(parts[3]),
                        }
                    )
                except ValueError:
                    continue

    items = []
    for f in flights:
        dat_mb = round(f.dat_path.stat().st_size / 1e6, 2) if f.dat_path.exists() else 0.0
        items.append(
            {
                "flight_id": f.flight_id,
                "display_name": f.display_name,
                "dat_filename": f.dat_path.name,
                "hdr_filename": f.hdr_path.name,
                "nav_txt_filename": f.nav_txt_path.name if f.nav_txt_path else None,
                "dat_size_mb": dat_mb,
            }
        )

    return {
        "dataset_root": str(root),
        "dataset_doi": UAVINE_DATASET_DOI,
        "repository_url": UAVINE_REPOSITORY_URL,
        "license": UAVINE_LICENSE,
        "available": len(items) > 0,
        "flights": items,
        "gnss_ground_points": gnss_points,
    }


@app.get("/api/uav/flights/{flight_id}/analysis")
def api_uav_flight_analysis(
    flight_id: str,
    tolerance_nm: float = Query(default=20.0, ge=5.0, le=30.0),
) -> Dict[str, Any]:
    root = get_configured_uav_root()
    uav, bundle = _get_or_run_uav_analysis(flight_id, root, tolerance_nm=tolerance_nm)
    comps = bundle["composites"]
    idx_out = bundle["indices_payload"]
    footprint = comps["valid_footprint"]
    valid_px = int(np.count_nonzero(footprint))
    total_px = int(footprint.size)

    indices_items = []
    for item in idx_out["results"]:
        indices_items.append(
            {
                **item,
                "heatmap_image": bundle["heatmaps"].get(item["name"]),
            }
        )

    full_utm = (
        uav.map_info.pixel_bounds_to_utm(0, uav.height, 0, uav.width)
        if uav.map_info is not None
        else None
    )

    sensor_desc = uav.hdr.sensor_id or "Specim AFX-10"
    if sensor_desc.lower() == "unknown":
        for line in uav.hdr_text.splitlines():
            if line.lower().startswith("sensor description"):
                sensor_desc = line.split("=", 1)[1].strip()
                break
    acq_date = uav.hdr.acquisition_date
    if acq_date and ":" in acq_date:
        acq_date = acq_date.split(":", 1)[1].strip()

    return {
        "flight_id": uav.entry.flight_id,
        "display_name": uav.entry.display_name,
        "metadata": {
            "dimensions": {"height": uav.height, "width": uav.width, "bands": uav.bands},
            "dtype": str(uav.hdr.numpy_dtype),
            "interleave": uav.hdr.interleave.upper(),
            "radiometric_status": uav.radiometric_status,
            "is_radiometric_reflectance": uav.is_radiometric_reflectance,
            "spectral_quantity_label": uav.spectral_quantity_label,
            "wavelength_range_nm": [round(float(uav.wavelengths[0]), 2), round(float(uav.wavelengths[-1]), 2)],
            "wavelength_units_reported": uav.hdr.wavelength_units_explicit or "nm",
            "sensor_description": sensor_desc,
            "acquisition_date": acq_date,
            "acquisition_start_time": uav.hdr.acquisition_start_time,
            "valid_swath_pixels": valid_px,
            "total_raster_pixels": total_px,
            "footprint_coverage_pct": round((100.0 * valid_px) / max(1, total_px), 2),
        },
        "geospatial": {
            "available": uav.map_info is not None,
            "projection": uav.map_info.projection_name if uav.map_info else None,
            "utm_zone": uav.map_info.utm_zone if uav.map_info else None,
            "hemisphere": uav.map_info.hemisphere if uav.map_info else None,
            "datum": uav.map_info.datum if uav.map_info else None,
            "pixel_size_m": [uav.map_info.pixel_size_x_m, uav.map_info.pixel_size_y_m] if uav.map_info else None,
            "full_extent_utm": full_utm,
            "navigation_track": uav.nav_summary,
            "orthomosaic_note": (
                "Single georectified pushbroom flight-line strip (UTM Zone 34N, 3 cm/px), not a multi-line stitched 7 km² orthomosaic."
            ),
        },
        "bands_nm": comps["bands_nm"],
        "images": bundle["images"],
        "canopy_condition_legend": CANOPY_CONDITION_LEGEND,
        "indices": indices_items,
        "unavailable_indices": idx_out["unavailable_indices"],
        "disclaimer": (
            "Aerial NDVI/NDRE/GNDVI/PRI maps and greenness tiers indicate relative canopy foliage cover and pigment "
            "variation from calibrated at-sensor radiance ratios; they are not automated disease or pathogen diagnoses."
        ),
    }


@app.post("/api/uav/flights/{flight_id}/region")
def api_uav_flight_region(flight_id: str, payload: UavRegionRequest) -> Dict[str, Any]:
    root = get_configured_uav_root()
    uav, bundle = _get_or_run_uav_analysis(flight_id, root, tolerance_nm=20.0)
    idx_out = bundle["indices_payload"]

    if payload.mode == "single_pixel":
        if payload.col is None or payload.row is None:
            raise HTTPException(status_code=422, detail="'col' and 'row' are required for single_pixel mode.")
        r0, r1 = int(payload.row), int(payload.row) + 1
        c0, c1 = int(payload.col), int(payload.col) + 1
    else:
        if None in (payload.col_start, payload.col_end, payload.row_start, payload.row_end):
            raise HTTPException(
                status_code=422,
                detail="'col_start', 'col_end', 'row_start', and 'row_end' are required for region mode.",
            )
        r0, r1 = int(payload.row_start), int(payload.row_end)
        c0, c1 = int(payload.col_start), int(payload.col_end)

    try:
        return extract_uav_region_summary(
            uav,
            idx_out["maps"],
            idx_out["condition_labels"],
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# -----------------------------------------------------------------------------
# Experimental AI Models Endpoints (Task 10F)
# -----------------------------------------------------------------------------

class PotatoPredictRequest(BaseModel):
    tile_id: str
    fold: str = "4"
    model_choice: Literal["primary_mlp", "baseline_rf"] = "primary_mlp"


def _get_potato_paths() -> Tuple[Path, Path, Path]:
    ds_env = os.environ.get("HYPERCROP_POTATO_DIR", "").strip()
    m_env = os.environ.get("HYPERCROP_POTATO_MODEL_PATH", "").strip()
    j_env = os.environ.get("HYPERCROP_POTATO_META_PATH", "").strip()
    return (
        Path(ds_env) if ds_env else DEFAULT_POTATO_DATA_DIR,
        Path(m_env) if m_env else DEFAULT_POTATO_MODEL_PATH,
        Path(j_env) if j_env else DEFAULT_POTATO_META_PATH,
    )


def _draw_potato_tile_png(rgb_arr: np.ndarray, boxes: List[Dict[str, Any]], max_dim: int = 480) -> str:
    """Render false-color 20-band tile with predicted bounding boxes drawn cleanly."""
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=120)
    ax.imshow(rgb_arr, origin="upper")
    h, w = rgb_arr.shape[:2]
    colors = {"HLT": "#22c55e", "BLD": "#f59e0b", "PVY": "#ef4444"}
    for b in boxes:
        xc, yc, bw, bh = b["bbox_norm"]
        x0 = (xc - bw * 0.5) * w
        y0 = (yc - bh * 0.5) * h
        rect = matplotlib.patches.Rectangle(
            (x0, y0),
            bw * w,
            bh * h,
            linewidth=1.5,
            edgecolor=colors.get(b["predicted_class"], "#ffffff"),
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            max(1, x0),
            max(4, y0 - 2),
            f"{b['predicted_class']} ({b['true_class']})",
            color="white",
            fontsize=6.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=colors.get(b["predicted_class"], "#333333"), edgecolor="none", alpha=0.85),
        )
    ax.set_axis_off()
    fig.tight_layout(pad=0.1)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@app.get("/api/experimental/status")
def api_experimental_status() -> Dict[str, Any]:
    ds_root, model_path, meta_path = _get_potato_paths()
    import json as _json

    meta: Optional[Dict[str, Any]] = None
    if meta_path.exists():
        meta = _json.loads(meta_path.read_text(encoding="utf-8"))

    heldout = list_heldout_potato_tiles(dataset_root=ds_root, fold="4")
    return {
        "pearl_millet_water_stress": PEARL_MILLET_BLOCKER_INFO,
        "potato_disease_dl": {
            "available": bool(model_path.exists() and meta is not None and len(heldout) > 0),
            "model_artifact_path": str(model_path),
            "dataset_root": str(ds_root),
            "metadata": meta,
            "heldout_test_tiles": heldout[:50],
        },
    }


@app.post("/api/experimental/potato/predict")
def api_experimental_potato_predict(payload: PotatoPredictRequest) -> Dict[str, Any]:
    ds_root, model_path, _ = _get_potato_paths()
    try:
        res = predict_potato_tile_boxes(
            tile_id=payload.tile_id,
            fold=payload.fold,
            dataset_root=ds_root,
            model_path=model_path,
            model_choice=payload.model_choice,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tile_png = _draw_potato_tile_png(res["tile_rgb_array"], res["boxes"])
    return {
        "fold": res["fold"],
        "tile_id": res["tile_id"],
        "model_used": res["model_used"],
        "wavelengths_nm": res["wavelengths_nm"],
        "tile_image": tile_png,
        "total_evaluated_boxes": res["total_evaluated_boxes"],
        "tile_accuracy": res["tile_accuracy"],
        "boxes": res["boxes"],
        "disclaimer": (
            "Experimental Wageningen potato box classification only (20-band spatial-spectral Deep MLP / RF). "
            "Not a confirmed field diagnosis and does not generalize to grapevine or UAVINE Korinthos data."
        ),
    }
