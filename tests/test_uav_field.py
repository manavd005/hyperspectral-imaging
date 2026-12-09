"""
Self-contained unit tests for UAV Hyperspectral Field Monitoring (`src/datasets/uav_field.py`).

Uses tiny synthetic `tmp_path` ENVI BIL cubes and headers so tests never
require raw `datasets/uav_field_poc/` downloads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.datasets.uav_field import (
    UavFieldCube,
    compute_uav_composites,
    compute_uav_vegetation_indices,
    discover_uav_flights,
    extract_uav_region_summary,
)


def _create_synthetic_uav_flight(root: Path, reflectance_mode: bool = False) -> Path:
    flight_dir = root / "HS_images-Day2"
    flight_dir.mkdir(parents=True, exist_ok=True)
    stem = "korinthos_flight_test_line1_2023-rect"
    hdr_path = flight_dir / f"{stem}.hdr"
    dat_path = flight_dir / f"{stem}.dat"
    txt_path = flight_dir / f"{stem}.txt"

    lines, samples = 36, 40
    # 20 non-uniform wavelengths covering 450..850 nm including 465, 531, 550, 570, 650, 665, 705, 800
    wls = np.array(
        [
            405.0, 440.0, 465.0, 495.0, 531.0,
            550.0, 570.0, 600.0, 630.0, 650.0,
            665.0, 685.0, 705.0, 725.0, 750.0,
            780.0, 800.0, 830.0, 900.0, 995.0,
        ],
        dtype=np.float64,
    )
    bands = len(wls)

    if reflectance_mode:
        dtype_code = 4
        np_dtype = "<f4"
        desc = "Georeferenced UAV test cube calibrated to Reflectance"
    else:
        dtype_code = 12
        np_dtype = "<u2"
        desc = "Georeferenced AISA data file radiometrically corrected to radiance (mW/cm^2*str*um)*1000.00"

    wl_str = ", ".join(f"{w:.6f}" for w in wls)
    hdr_text = f"""ENVI
description = {{
  {desc}}}
samples = {samples}
lines   = {lines}
bands   = {bands}
header offset = 0
file type = ENVI Standard
data type = {dtype_code}
interleave = bil
byte order = 0
map info = {{UTM, 1.000, 1.000, 655000.000, 4202000.000, 0.03, 0.03, 34, North, WGS-84, units=Meters}}
wavelength units = Unknown
wavelength = {{ {wl_str} }}
"""
    hdr_path.write_text(hdr_text, encoding="utf-8")

    # Build BIL cube: shape (lines, bands, samples)
    cube = np.zeros((lines, bands, samples), dtype=np_dtype)
    scale = 1.0 if reflectance_mode else 10000.0

    # Valid imaged strip: rows [4..32), cols [4..36) -> bare soil base
    soil = np.linspace(0.18, 0.22, bands) * scale
    for b in range(bands):
        cube[4:32, b, 4:36] = soil[b].astype(np_dtype)

    # Dense vineyard canopy strip: rows [10..24), cols [10..30)
    veg = np.where(
        wls < 580.0,
        0.10,
        np.where(wls < 690.0, 0.05, np.where(wls < 740.0, 0.25, 0.55)),
    ) * scale
    for b in range(bands):
        cube[10:24, b, 10:30] = veg[b].astype(np_dtype)

    cube.tofile(dat_path)

    txt_path.write_text(
        "AISA navigation data file: line, time, Latitude, Longitude, Alt., Heading, Roll, Pitch\n"
        "0 28964.9 37.954800 22.771500 50.10 44.50 0.0 0.0\n"
        "1 28965.0 37.954900 22.771600 50.20 44.60 0.0 0.0\n",
        encoding="utf-8",
    )
    return flight_dir


def test_discover_and_process_uav_radiance_flight(tmp_path: Path):
    """Discover ENVI BIL flight strip, verify memmap, radiance provenance, UTM mapping, and indices."""
    _create_synthetic_uav_flight(tmp_path, reflectance_mode=False)
    flights = discover_uav_flights(tmp_path)
    assert len(flights) == 1
    entry = flights[0]

    uav = UavFieldCube(entry)
    try:
        assert (uav.height, uav.width, uav.bands) == (36, 40, 20)
        assert uav.is_radiometric_reflectance is False
        assert "Radiance" in uav.radiometric_status
        assert uav.map_info is not None
        assert uav.map_info.utm_zone == 34
        assert uav.nav_summary is not None
        assert uav.nav_summary["line_records"] == 2

        comps = compute_uav_composites(uav, tolerance_nm=20.0)
        assert comps["rgb"].shape == (36, 40, 3)
        assert comps["cir"].shape == (36, 40, 3)
        footprint = comps["valid_footprint"]
        assert footprint[0, 0] is np.False_
        assert footprint[15, 15] is np.True_

        idx_out = compute_uav_vegetation_indices(uav, tolerance_nm=20.0)
        avail_names = [r["name"] for r in idx_out["results"] if r["status"] == "Available"]
        assert avail_names == ["NDVI", "NDRE", "GNDVI", "PRI"]
        unavail_names = {u["name"] for u in idx_out["unavailable_indices"]}
        assert unavail_names == {"NDWI", "SAVI"}

        # Zero-border corner must remain NaN in NDVI map
        assert np.isnan(idx_out["maps"]["NDVI"][0, 0])
        assert idx_out["maps"]["NDVI"][15, 15] > 0.7

        # Region summary inside canopy strip + UTM bounding calculation
        reg = extract_uav_region_summary(
            uav,
            idx_out["maps"],
            idx_out["condition_labels"],
            row_start=12,
            row_end=20,
            col_start=12,
            col_end=22,
        )
        assert reg["valid_swath_pixels"] == 80
        assert reg["utm_bounds"] is not None
        assert reg["utm_bounds"]["west_easting_m"] == pytest.approx(655000.36, abs=1e-2)
        assert reg["regional_indices"]["NDVI"]["mean"] > 0.7
        assert reg["condition_breakdown"]["dense_canopy"]["pct_of_valid"] == pytest.approx(100.0)

        # Region strictly in zero-padded corner raises clean ValueError
        with pytest.raises(ValueError, match="outside the imaged flight swath"):
            extract_uav_region_summary(uav, idx_out["maps"], idx_out["condition_labels"], 0, 3, 0, 3)
    finally:
        uav.close()


def test_missing_uav_dir_returns_empty(tmp_path: Path):
    """Missing UAV folder gracefully discovers zero flights without error."""
    assert discover_uav_flights(tmp_path / "does_not_exist") == []


def test_uav_fastapi_endpoints_synthetic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify FastAPI /api/uav/* routes cleanly with offline synthetic ENVI flight data."""
    from fastapi.testclient import TestClient
    import backend.main as web_backend

    with web_backend._CACHE_LOCK:
        for cube_obj in web_backend._UAV_CUBE_CACHE.values():
            cube_obj.close()
        web_backend._UAV_CUBE_CACHE.clear()
        web_backend._UAV_ANALYSIS_CACHE.clear()

    # Empty dir reports available=False cleanly
    empty_dir = tmp_path / "empty_uav"
    monkeypatch.setenv("HYPERCROP_UAV_DIR", str(empty_dir))
    client = TestClient(web_backend.app)
    empty_resp = client.get("/api/uav/flights")
    assert empty_resp.status_code == 200
    assert empty_resp.json()["available"] is False

    # Synthetic flight dir
    uav_root = tmp_path / "uav_root"
    _create_synthetic_uav_flight(uav_root, reflectance_mode=False)
    monkeypatch.setenv("HYPERCROP_UAV_DIR", str(uav_root))

    list_resp = client.get("/api/uav/flights")
    assert list_resp.status_code == 200
    list_json = list_resp.json()
    assert list_json["available"] is True
    flight_id = list_json["flights"][0]["flight_id"]

    an_resp = client.get(f"/api/uav/flights/{flight_id}/analysis")
    assert an_resp.status_code == 200
    an_json = an_resp.json()
    assert an_json["metadata"]["dimensions"] == {"height": 36, "width": 40, "bands": 20}
    assert an_json["images"]["rgb"].startswith("data:image/png;base64,")
    assert an_json["images"]["cir"].startswith("data:image/png;base64,")
    assert an_json["images"]["canopy_condition"].startswith("data:image/png;base64,")
    assert [x["name"] for x in an_json["indices"]] == ["NDVI", "NDRE", "GNDVI", "PRI"]

    reg_resp = client.post(
        f"/api/uav/flights/{flight_id}/region",
        json={"mode": "region", "col_start": 10, "col_end": 22, "row_start": 12, "row_end": 22},
    )
    assert reg_resp.status_code == 200
    reg_json = reg_resp.json()
    assert reg_json["valid_swath_pixels"] == 120
    assert reg_json["utm_bounds"] is not None
    assert reg_json["regional_indices"]["NDVI"]["mean"] > 0.7

    # Zero-padded border ROI raises clean 400
    bad_roi = client.post(
        f"/api/uav/flights/{flight_id}/region",
        json={"mode": "region", "col_start": 0, "col_end": 3, "row_start": 0, "row_end": 3},
    )
    assert bad_roi.status_code == 400

    # Unknown flight returns 404
    missing_flight = client.get("/api/uav/flights/unknown_flight/analysis")
    assert missing_flight.status_code == 404
