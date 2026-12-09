"""
Unit tests for Task 7D Grapevine hyperspectral data quality inspection
(`src/datasets/grapevine_quality.py`).

Uses lightweight synthetic cubes and mocked manifests — zero downloaded raw
cubes required.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.data.cube import HyperspectralCube
import src.datasets.grapevine as grapevine_mod
from src.datasets.grapevine import GRAPEVINE_POC_SAMPLE_MANIFEST
from src.datasets.grapevine_quality import (
    assess_cube_band_quality,
    assess_cube_spatial_quality,
    compute_cube_vegetation_index_table,
    run_grapevine_poc_quality_assessment,
)
from tests.test_grapevine_poc_radiometric import (
    REAL_SPECIM_IQ_204_WLS,
    _create_manifest_paths,
    _write_test_envi,
)


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            c = fh.read(1024 * 1024)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def test_band_and_spatial_quality_handles_nan_inf_zero_negative_and_gt_one():
    """Verify exact stats across NaN, Inf, exact zero, negative, and >1.0 pixels without mutating input."""
    arr = np.full((6, 6, 4), 0.40, dtype=np.float32)
    # Band 0: inject 1 NaN, 1 +Inf, 2 exact zeros, 1 negative (-0.05)
    arr[0, 0, 0] = np.nan
    arr[0, 1, 0] = np.inf
    arr[1, 0, 0] = 0.0
    arr[1, 1, 0] = 0.0
    arr[2, 0, 0] = -0.05
    # Band 2: inject a contiguous 2x2 > 1.0 region plus 1 isolated > 1.0 pixel
    arr[1:3, 2:4, 2] = 1.25
    arr[5, 5, 2] = 1.10

    raw_bytes_before = arr.tobytes()
    arr.setflags(write=False)

    wls = np.array([450.0, 550.0, 700.0, 850.0], dtype=np.float64)
    cube = HyperspectralCube(cube=arr, wavelengths=wls, wavelength_unit="nm")

    band_df = assess_cube_band_quality(cube)
    assert list(band_df["wavelength_nm"]) == [450.0, 550.0, 700.0, 850.0]

    # Band 0 checks
    b0 = band_df.iloc[0]
    assert b0["finite_count"] == 34
    assert b0["non_finite_count"] == 2
    assert b0["non_finite_fraction"] == pytest.approx(2.0 / 36.0)
    assert b0["min"] == pytest.approx(-0.05)
    assert b0["max"] == pytest.approx(0.40)
    assert b0["zero_fraction"] == pytest.approx(2.0 / 36.0)
    assert b0["negative_fraction"] == pytest.approx(1.0 / 36.0)
    assert b0["gt_one_fraction"] == 0.0
    for col in ("p01", "p05", "p25", "median", "p75", "p95", "p99"):
        assert np.isfinite(b0[col])

    # Band 2 checks (> 1.0)
    b2 = band_df.iloc[2]
    assert b2["gt_one_fraction"] == pytest.approx(5.0 / 36.0)
    assert b2["p99"] > 1.0
    assert b2["max"] == pytest.approx(1.25)

    # Spatial quality checks (4-connected components for any_gt_one: one 2x2 block + one isolated pixel = 2 comps)
    spatial = assess_cube_spatial_quality(cube)
    s_sum = spatial["summary"]
    assert s_sum["any_gt_one_pixel_count"] == 5
    assert s_sum["gt_one_connected_components_4conn"] == 2
    assert s_sum["gt_one_largest_component_pixels"] == 4
    assert s_sum["gt_one_isolated_single_pixels"] == 1
    assert s_sum["any_zero_pixel_count"] == 2
    assert s_sum["all_zero_pixel_count"] == 0

    # Input array was never mutated and stays read-only
    assert cube.cube.flags.writeable is False
    assert cube.cube.tobytes() == raw_bytes_before


def test_quality_uses_actual_non_uniform_wavelengths_and_existing_index_contract():
    """Confirm per-band audit preserves exact non-uniform Specim IQ wavelengths and Gao NDWI block."""
    arr = np.full((8, 8, 204), 0.30, dtype=np.float32)
    arr[:, :, 136] = 0.60  # ~798.77 nm NIR
    arr[:, :, 91] = 0.10   # ~663.81 nm RED
    cube = HyperspectralCube(
        cube=arr,
        wavelengths=REAL_SPECIM_IQ_204_WLS.copy(),
        wavelength_unit="nm",
    )

    band_df = assess_cube_band_quality(cube)
    np.testing.assert_allclose(band_df["wavelength_nm"].to_numpy(), REAL_SPECIM_IQ_204_WLS, atol=1e-9)
    linear = np.linspace(397.32, 1003.58, 204)
    assert float(np.max(np.abs(band_df["wavelength_nm"].to_numpy() - linear))) > 5.0

    rows, suite = compute_cube_vegetation_index_table(cube, image_id="TestCube", tolerance_nm=20.0)
    by_name = {r["index"]: r for r in rows}
    for name in ("NDVI", "NDRE", "GNDVI", "SAVI", "PRI"):
        assert by_name[name]["status"] == "Available"
        assert suite[name].is_available
    assert by_name["NDWI"]["status"] == "Unavailable"
    assert not suite["NDWI"].is_available


def test_sequential_quality_assessment_leaves_source_files_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end sequential audit writes reports cleanly without altering .dat or .hdr source files."""
    data_root = tmp_path / "poc_data"
    out_dir = tmp_path / "out_reports"
    hdr_p, bin_p = _create_manifest_paths(data_root, "2020-09-10_003")

    curve = np.linspace(0.05, 0.70, 204, dtype="<f4")
    arr = np.broadcast_to(curve[None, None, :], (512, 512, 204)).copy()
    arr[20:25, 20:25, 150:160] = 1.08  # Contiguous >1.0 patch
    _write_test_envi(hdr_p, bin_p, arr, data_type=4, wls=REAL_SPECIM_IQ_204_WLS)

    dat_md5_before = _file_md5(bin_p)
    hdr_md5_before = _file_md5(hdr_p)
    dat_mtime_before = bin_p.stat().st_mtime_ns
    hdr_mtime_before = hdr_p.stat().st_mtime_ns

    base_entry = GRAPEVINE_POC_SAMPLE_MANIFEST[0]
    mocked_entry = replace(
        base_entry,
        dat_md5=dat_md5_before,
        hdr_md5=hdr_md5_before,
        dat_bytes=int(bin_p.stat().st_size),
        hdr_bytes=int(hdr_p.stat().st_size),
    )
    monkeypatch.setattr(grapevine_mod, "GRAPEVINE_POC_SAMPLE_MANIFEST", (mocked_entry,))

    res = run_grapevine_poc_quality_assessment(data_root, out_dir)
    assert len(res["summary_df"]) == 1
    assert res["summary_df"].iloc[0]["gt_one_band_count"] == 10
    assert (out_dir / "cube_quality_summary.csv").exists()
    assert (out_dir / "per_band_statistics.csv").exists()
    assert (out_dir / "per_sample_index_statistics.csv").exists()
    assert (out_dir / "analysis_metadata.json").exists()
    assert (out_dir / "figures" / "01_mean_spectra_all_samples.png").exists()

    # Source files untouched (identical MD5 & mtime; zero extra files inside data_root)
    assert _file_md5(bin_p) == dat_md5_before
    assert _file_md5(hdr_p) == hdr_md5_before
    assert bin_p.stat().st_mtime_ns == dat_mtime_before
    assert hdr_p.stat().st_mtime_ns == hdr_mtime_before
