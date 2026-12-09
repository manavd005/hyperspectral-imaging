"""
Self-contained FastAPI backend tests for Task 10A (`backend/main.py`).

Uses synthetic 204-band Specim IQ-like cubes and `tmp_path` overrides so the
full test suite stays offline and independent of `datasets/grapevine_poc/`.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Tuple

from fastapi.testclient import TestClient
import numpy as np
import pytest

import backend.main as web_backend
from src.data.cube import HyperspectralCube
from src.datasets.grapevine import (
    SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM,
)
from src.datasets.grapevine_dashboard import get_grapevine_sample_spec


def _clear_backend_caches() -> None:
    with web_backend._CACHE_LOCK:
        web_backend._CUBE_CACHE.clear()
        web_backend._ANALYSIS_CACHE.clear()
        web_backend._INDEX_MAP_PNG_CACHE.clear()


def _synthetic_cube(with_nan_corner: bool = False) -> HyperspectralCube:
    """Create a 32x32x204 synthetic Specim IQ cube with tray, puck, leaf, and glare."""
    h, w = 32, 32
    wls = np.array(SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM, dtype=np.float64)
    cube = np.full((h, w, len(wls)), 0.08, dtype=np.float32)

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
    cube[1:5, 1:5, :] = 0.72
    cube[12:14, 12:14, :] = veg_curve * 2.25
    if with_nan_corner:
        cube[0:2, 0:2, :] = np.nan

    return HyperspectralCube(
        cube=cube,
        wavelengths=wls,
        wavelength_unit="nm",
        radiometric_status="Reflectance",
        source="synthetic_web_backend_test",
    )


def test_missing_dataset_returns_graceful_status_and_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Missing datasets root reports cleanly via /health and /samples and returns 404 on cube routes."""
    _clear_backend_caches()
    missing_dir = tmp_path / "missing_grapevine_poc"
    monkeypatch.setenv("HYPERCROP_GRAPEVINE_DIR", str(missing_dir))
    client = TestClient(web_backend.app)

    health = client.get("/api/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["dataset_availability"]["root_exists"] is False
    assert h_json["dataset_availability"]["all_present"] is False
    assert len(h_json["dataset_availability"]["missing_sample_ids"]) == 8

    samples = client.get("/api/samples")
    assert samples.status_code == 200
    s_json = samples.json()
    assert len(s_json["samples"]) == 8
    assert all(not item["available_locally"] for item in s_json["samples"])

    for route in ("metadata", "visualizations", "indices", "segmentation"):
        resp = client.get(f"/api/samples/Okga1/{route}")
        assert resp.status_code == 404

    spec_resp = client.post("/api/samples/Okga1/spectrum", json={"mode": "single_pixel", "col": 10, "row": 10})
    assert spec_resp.status_code == 404


def test_unknown_sample_id_returns_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Invalid sample IDs always return explicit 404 without crashing."""
    _clear_backend_caches()
    monkeypatch.setenv("HYPERCROP_GRAPEVINE_DIR", str(tmp_path))
    client = TestClient(web_backend.app)

    for route in ("metadata", "visualizations", "indices", "segmentation"):
        resp = client.get(f"/api/samples/NonExistent99/{route}")
        assert resp.status_code == 404

    spec_resp = client.post("/api/samples/NonExistent99/spectrum", json={"mode": "single_pixel", "col": 5, "row": 5})
    assert spec_resp.status_code == 404


def test_end_to_end_endpoints_with_synthetic_cube_and_single_cube_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Verify metadata, visualizations, indices across scopes, segmentation, spectrum, and cache limit."""
    _clear_backend_caches()
    monkeypatch.setenv("HYPERCROP_GRAPEVINE_DIR", str(tmp_path))

    synthetic_okga1 = _synthetic_cube(with_nan_corner=True)
    synthetic_fdga1 = _synthetic_cube(with_nan_corner=False)

    def _fake_loader(sample_id: str, dataset_root: Path) -> Tuple[object, HyperspectralCube]:
        entry = get_grapevine_sample_spec(sample_id)
        cube = synthetic_okga1 if sample_id == "Okga1" else synthetic_fdga1
        return entry, cube

    monkeypatch.setattr(web_backend, "load_grapevine_sample_cube", _fake_loader)
    client = TestClient(web_backend.app)

    # 1. Metadata
    meta_resp = client.get("/api/samples/Okga1/metadata")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["sample_id"] == "Okga1"
    assert meta["dimensions"] == {"height": 32, "width": 32, "bands": 204}
    assert meta["non_uniform_grid"] is True
    assert meta["radiometric_status"] == "Reflectance"
    assert "disclaimer" in meta["dualex_leaf_level"]

    # 2. Visualizations
    vis_resp = client.get("/api/samples/Okga1/visualizations?tolerance_nm=20.0")
    assert vis_resp.status_code == 200
    vis = vis_resp.json()
    assert len(vis["legend"]) == 7
    for key in ("rgb", "cir", "conservative_mask", "inclusive_mask", "comparison_overlay"):
        data_url = vis["images"][key]
        assert data_url.startswith("data:image/png;base64,")
        raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
        assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # 3. Indices across all 3 scopes + NDWI omitted notice
    for scope in ("inclusive_leaf", "conservative_leaf", "full_scene"):
        idx_resp = client.get(f"/api/samples/Okga1/indices?scope={scope}&tolerance_nm=20.0&savi_l=0.5")
        assert idx_resp.status_code == 200
        idx_json = idx_resp.json()
        assert idx_json["scope"] == scope
        names = [item["name"] for item in idx_json["indices"]]
        assert names == ["NDVI", "NDRE", "GNDVI", "SAVI", "PRI"]
        assert idx_json["unavailable_indices"][0]["name"] == "NDWI"
        for item in idx_json["indices"]:
            assert item["status"] == "Available"
            assert item["heatmap_image"].startswith("data:image/png;base64,")
            assert item["statistics"]["valid_pixels"] > 0

    # 4. Segmentation comparison
    seg_resp = client.get("/api/samples/Okga1/segmentation?tolerance_nm=20.0")
    assert seg_resp.status_code == 200
    seg = seg_resp.json()
    summary = seg["summary"]
    assert summary["total_pixels"] == 32 * 32
    assert summary["inclusive_leaf_total_pixels"] >= summary["conservative_leaf_total_pixels"]
    assert len(seg["comparison_rows"]) >= 6
    assert "conservative_vs_inclusive" in seg["explanations"]
    assert "uncertain_vs_internal_shadow" in seg["explanations"]

    # 5. Spectrum: single_pixel on specular glare pixel (row=12, col=12)
    px_resp = client.post(
        "/api/samples/Okga1/spectrum",
        json={"mode": "single_pixel", "col": 12, "row": 12},
    )
    assert px_resp.status_code == 200
    px_json = px_resp.json()
    assert px_json["mode"] == "single_pixel"
    assert px_json["pixel_count"] == 1
    assert len(px_json["wavelengths"]) == 204
    assert len(px_json["mean_spectrum"]) == 204
    assert px_json["has_gt_one"] is True
    assert px_json["class_breakdown"].get("potential_specular_glare") == 1

    # 6. Spectrum: region inside healthy leaf
    roi_resp = client.post(
        "/api/samples/Okga1/spectrum",
        json={"mode": "region", "col_start": 8, "col_end": 18, "row_start": 8, "row_end": 18},
    )
    assert roi_resp.status_code == 200
    roi_json = roi_resp.json()
    assert roi_json["mode"] == "region"
    assert roi_json["pixel_count"] == 100
    assert roi_json["finite_pixel_count"] == 100
    assert len(roi_json["q25_spectrum"]) == 204
    assert len(roi_json["q75_spectrum"]) == 204

    # 7. Spectrum validation errors (out-of-bounds and all-NaN ROI)
    oob_resp = client.post(
        "/api/samples/Okga1/spectrum",
        json={"mode": "single_pixel", "col": 40, "row": 10},
    )
    assert oob_resp.status_code == 400

    nan_resp = client.post(
        "/api/samples/Okga1/spectrum",
        json={"mode": "region", "col_start": 0, "col_end": 2, "row_start": 0, "row_end": 2},
    )
    assert nan_resp.status_code == 400

    # 8. Loading second sample evicts first from single-cube cache
    second_resp = client.get("/api/samples/Fdga1/metadata")
    assert second_resp.status_code == 200
    assert len(web_backend._CUBE_CACHE) == 1
    assert next(reversed(web_backend._CUBE_CACHE))[1] == "Fdga1"
