"""
Self-contained unit tests for Task 8A Grapevine dashboard helpers
(`src/datasets/grapevine_dashboard.py`) and graceful missing-data handling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.cube import HyperspectralCube
from src.datasets.grapevine import SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM
from src.datasets.grapevine_dashboard import (
    check_grapevine_dataset_availability,
    extract_grapevine_spectrum,
    get_grapevine_sample_spec,
    list_grapevine_sample_ids,
    load_grapevine_sample_cube,
    run_grapevine_sample_analysis,
)


def _synthetic_specim_cube() -> HyperspectralCube:
    """Create an offline synthetic 204-band Specim IQ-like cube (soil + leaf + puck + glare)."""
    h, w = 32, 32
    wls = np.array(SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM, dtype=np.float64)
    cube = np.full((h, w, len(wls)), 0.08, dtype=np.float32)

    # Vegetation spectral profile in center rows 6..26, cols 6..26
    veg_curve = np.where(
        wls < 500.0,
        0.04,
        np.where(
            wls < 600.0,
            0.12,
            np.where(wls < 685.0, 0.05, np.where(wls < 740.0, 0.05 + (wls - 685.0) * 0.008, 0.50)),
        ),
    ).astype(np.float32)
    cube[6:26, 6:26, :] = veg_curve

    # Bright Spectralon puck top-left [1..5, 1..5]
    cube[1:5, 1:5, :] = 0.72
    # Specular ridge (> 1.0 reflectance) inside leaf [12..14, 12..14]
    cube[12:14, 12:14, :] = veg_curve * 2.25

    return HyperspectralCube(
        cube=cube,
        wavelengths=wls,
        wavelength_unit="nm",
        radiometric_status="Reflectance",
        source="synthetic_grapevine_dashboard_test",
    )


def test_manifest_ids_and_graceful_missing_dataset(tmp_path: Path):
    """Manifest exposes 8 verified sample IDs and missing dataset dirs fail cleanly without crash."""
    ids = list_grapevine_sample_ids()
    assert ids == ("Fdga1", "Okga1", "Noga1", "Fdfe1", "Okfe1", "Nofe1", "Fdga11", "Okga6")
    spec = get_grapevine_sample_spec("Okga1")
    assert spec.variety == "Gamay"
    assert spec.symptom == "healthy"

    with pytest.raises(KeyError):
        get_grapevine_sample_spec("InvalidSample")

    avail = check_grapevine_dataset_availability(tmp_path / "does_not_exist")
    assert avail["root_exists"] is False
    assert avail["all_present"] is False
    assert len(avail["missing_sample_ids"]) == 8

    with pytest.raises(FileNotFoundError):
        load_grapevine_sample_cube("Fdga1", dataset_root=tmp_path)


def test_grapevine_dashboard_end_to_end_pipeline_synthetic():
    """Verify composites, conservative/inclusive masks, 5 supported indices (no NDWI), and summary."""
    cube = _synthetic_specim_cube()
    out = run_grapevine_sample_analysis(cube, tolerance_nm=20.0, savi_l=0.5)

    cons_res = out["conservative"]
    inc_res = out["inclusive"]
    assert cons_res.label_map.shape == (32, 32)
    assert inc_res.label_map.shape == (32, 32)
    assert inc_res.stats["inclusive_leaf_total_pixels"] >= cons_res.stats["candidate_leaf_total_pixels"]

    # Composites in [0, 1] float32 while underlying cube > 1.0 stays unclipped
    comps = out["composites"]
    assert comps["rgb"].shape == (32, 32, 3)
    assert comps["cir"].shape == (32, 32, 3)
    assert float(np.max(cube.cube)) > 1.0

    # Strictly 5 indices (NDVI, NDRE, GNDVI, SAVI, PRI) — NDWI excluded
    idx_results = out["index_results"]
    assert set(idx_results.keys()) == {"NDVI", "NDRE", "GNDVI", "SAVI", "PRI"}
    assert "NDWI" not in idx_results
    assert all(r.is_available for r in idx_results.values())

    stats_df = out["leaf_index_stats_df"]
    assert list(stats_df["Index"]) == ["NDVI", "NDRE", "GNDVI", "SAVI", "PRI"]
    summary_df = out["mask_comparison_df"]
    assert "TOTAL CANDIDATE LEAF (with glare)" in list(summary_df["Class / Summary Group"])
    assert summary_df["Delta (Inc - Cons px)"].iloc[-1] == (
        inc_res.stats["inclusive_leaf_total_pixels"] - cons_res.stats["candidate_leaf_total_pixels"]
    )


def test_extract_grapevine_spectrum_single_pixel_roi_and_errors():
    """Single-pixel and ROI spectral extraction preserve actual 204-band grid and validate bounds."""
    cube = _synthetic_specim_cube()

    px = extract_grapevine_spectrum(cube, 10, 11, 10, 11)
    assert px["mode"] == "single_pixel"
    assert px["pixel_count"] == 1
    assert px["wavelengths"].shape == (204,)
    assert px["wavelength_unit"] == "nm"
    assert np.allclose(px["mean_spectrum"], cube.cube[10, 10, :])

    roi = extract_grapevine_spectrum(cube, 8, 16, 8, 16)
    assert roi["mode"] == "region"
    assert roi["pixel_count"] == 64
    assert roi["finite_pixel_count"] == 64

    glare_roi = extract_grapevine_spectrum(cube, 12, 14, 12, 14)
    assert glare_roi["pixel_count"] == 4
    assert np.max(glare_roi["mean_spectrum"]) > 1.0  # Unclipped glare ridge preserved > 1.0

    with pytest.raises(ValueError, match="exceed cube shape"):
        extract_grapevine_spectrum(cube, 0, 5, 0, 99)

    cube.cube[0, 0, :] = np.nan
    with pytest.raises(ValueError, match="zero pixels with fully finite reflectance"):
        extract_grapevine_spectrum(cube, 0, 1, 0, 1)


def test_streamlit_app_handles_missing_grapevine_dir_gracefully(tmp_path: Path):
    """Streamlit UI smoke test: missing dataset path renders cleanly without unhandled exceptions."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    at.text_input(key="gv_dataset_root").set_value(str(tmp_path / "missing_poc")).run()
    assert len(at.exception) == 0
    assert any("does not exist" in err.value for err in at.error)

