"""
Unit tests for Task 7E exploratory candidate leaf masking and leaf-level
spectral/index analysis (`src/datasets/grapevine_leaf_analysis.py`).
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
from src.datasets.grapevine_leaf_analysis import (
    GrapevineMaskConfig,
    build_grapevine_candidate_leaf_mask,
    compute_masked_index_statistics,
    compute_masked_spectral_statistics,
    run_grapevine_poc_leaf_analysis,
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


def _make_synthetic_scene_cube() -> HyperspectralCube:
    """Create a synthetic 48x48x204 Specim IQ scene with tray, bottom-right puck, leaf, glare, and uncertain zones."""
    arr = np.full((48, 48, 204), 0.11, dtype=np.float32)
    wls = REAL_SPECIM_IQ_204_WLS.copy()

    # Background tray with realistic low reflectance (~0.10-0.13) -> NDVI ~ 0.10
    arr[:, :, wls < 700.0] = 0.10
    arr[:, :, wls >= 700.0] = 0.125

    # Bottom-tray halogen illumination gradient strip (NIR=0.23, NDVI~0.24): must stay background
    arr[44:48, 0:20, wls < 700.0] = 0.14
    arr[44:48, 0:20, wls >= 700.0] = 0.23

    # Put white calibration puck in BOTTOM-RIGHT (proving non-fixed-coordinate detection)
    arr[34:44, 34:44, :] = 0.98
    arr[34:44, 34:44, (wls >= 500.0) & (wls < 700.0)] = 0.99

    # Candidate leaf patch (18x18 = 324 px) with strong NDVI ~0.67 and NIR ~0.50
    arr[6:24, 6:24, :] = 0.10
    arr[6:24, 6:24, (wls >= 520.0) & (wls <= 580.0)] = 0.16
    arr[6:24, 6:24, wls >= 730.0] = 0.50

    # Contiguous glare patch inside leaf (3x4 = 12 px) with multi-band interior R > 1.0 (750-970 nm)
    arr[10:13, 10:14, (wls >= 750.0) & (wls < 970.0)] = 1.12

    # Edge-band-only >1.0 pixel inside leaf (only band >= 985 nm > 1.0): must remain non-glare leaf!
    arr[20, 20, wls >= 990.0] = 1.05
    # Limit edge-band spike on this synthetic check to 1 band (>= 990 nm), leaving [410, 985) unaffected
    arr[20, 20, wls < 985.0] = arr[18, 18, wls < 985.0]

    # Uncertain region 1: dark cast shadow on tray with high NDVI (>=0.45) but low NIR (0.09 < 0.18)
    arr[26:30, 6:12, wls < 700.0] = 0.02
    arr[26:30, 6:12, wls >= 700.0] = 0.09

    # Uncertain region 2: isolated tiny high-NDVI/high-NIR speck (< min_leaf_component_pixels=50)
    arr[40:42, 6:8, wls < 700.0] = 0.08
    arr[40:42, 6:8, wls >= 730.0] = 0.45

    # Uncertain region 3: transition zone pixel with NDVI ~ 0.435 in [0.42, 0.45)
    arr[30, 20, wls < 700.0] = 0.059
    arr[30, 20, wls >= 700.0] = 0.150

    # Non-finite pixel inside background
    arr[0, 0, 91] = np.nan

    arr.setflags(write=False)
    return HyperspectralCube(cube=arr, wavelengths=wls, wavelength_unit="nm")


def test_candidate_mask_exclusivity_coverage_puck_glare_and_uncertain():
    """Verify 5-class exclusivity, 100% coverage, puck relocation, uncertain isolation, and glare logic."""
    cube = _make_synthetic_scene_cube()
    raw_before = cube.cube.tobytes()

    cfg = GrapevineMaskConfig(min_leaf_component_pixels=50, min_puck_component_pixels=20)
    res = build_grapevine_candidate_leaf_mask(cube, config=cfg)

    assert res.label_map.shape == (48, 48)
    res.verify_exclusivity_and_coverage()

    # Exact total pixel accounting
    st = res.stats
    total_partition = (
        st["background_pixels"]
        + st["calibration_puck_pixels"]
        + st["uncertain_pixels"]
        + st["candidate_leaf_non_glare_pixels"]
        + st["potential_specular_glare_pixels"]
    )
    assert total_partition == 48 * 48
    assert st["candidate_leaf_total_pixels"] == (
        st["candidate_leaf_non_glare_pixels"] + st["potential_specular_glare_pixels"]
    )

    # Bottom-right puck detected reliably (not hard-coded to left)
    assert np.all(res.calibration_puck[34:44, 34:44])
    assert not np.any(res.candidate_leaf_total[34:44, 34:44])

    # Leaf region captured cleanly; multi-band interior >1.0 patch flagged as glare
    assert np.all(res.potential_specular_glare[10:13, 10:14])
    # Single edge-band (>=990nm) >1.0 pixel is NOT falsely flagged as glare
    assert res.candidate_leaf[20, 20] and not res.potential_specular_glare[20, 20]

    # Shadow, tiny speck, transition pixel, and NaN pixel all classified cleanly as uncertain (never leaf!)
    assert np.all(res.uncertain[26:30, 6:12])
    assert np.all(res.uncertain[40:42, 6:8])
    assert res.uncertain[30, 20]
    assert res.uncertain[0, 0]

    # Bottom-tray halogen gradient strip (NIR=0.23 < 0.27, NDVI<0.42) stays background
    assert np.all(res.background[44:48, 0:20])

    # Original cube completely unchanged and remains read-only
    assert cube.cube.flags.writeable is False
    assert cube.cube.tobytes() == raw_before
    # Original R > 1.0 glare values were NOT clipped or modified
    assert float(np.max(cube.cube[10:13, 10:14, :])) > 1.0


def test_leaf_spectral_and_index_statistics_use_actual_wavelengths_and_mask():
    """Verify spectral stats retain all 204 bands with edge flags and restrict indices strictly to mask."""
    cube = _make_synthetic_scene_cube()
    cfg = GrapevineMaskConfig(min_leaf_component_pixels=50, min_puck_component_pixels=20)
    res = build_grapevine_candidate_leaf_mask(cube, config=cfg)

    spec_df = compute_masked_spectral_statistics(cube, res.candidate_leaf_total, config=cfg)
    assert len(spec_df) == 204
    np.testing.assert_allclose(spec_df["wavelength_nm"].to_numpy(), REAL_SPECIM_IQ_204_WLS, atol=1e-9)
    assert spec_df.loc[spec_df["wavelength_nm"] < 406.0, "is_flagged_edge_band"].all()
    assert spec_df.loc[spec_df["wavelength_nm"] >= 985.0, "is_flagged_edge_band"].all()
    assert int(spec_df["valid_pixel_count"].iloc[100]) == res.stats["candidate_leaf_total_pixels"]

    # Index statistics restricted cleanly to candidate_leaf vs candidate_leaf excluding glare
    idx_rows = compute_masked_index_statistics(
        cube,
        candidate_leaf_total=res.candidate_leaf_total,
        candidate_leaf_no_glare=res.candidate_leaf,
        image_id="SynLeaf",
        tolerance_nm=20.0,
    )
    assert len(idx_rows) == 12  # 6 indices x 2 subsets
    ndvi_all = next(r for r in idx_rows if r["pixel_subset"] == "candidate_leaf_all" and r["index"] == "NDVI")
    ndvi_noglare = next(
        r for r in idx_rows
        if r["pixel_subset"] == "candidate_leaf_excluding_glare_exploratory" and r["index"] == "NDVI"
    )
    ndwi_row = next(r for r in idx_rows if r["pixel_subset"] == "candidate_leaf_all" and r["index"] == "NDWI")

    assert ndvi_all["valid_candidate_leaf_count"] == res.stats["candidate_leaf_total_pixels"]
    assert ndvi_noglare["valid_candidate_leaf_count"] == res.stats["candidate_leaf_non_glare_pixels"]
    assert ndvi_all["valid_candidate_leaf_count"] > ndvi_noglare["valid_candidate_leaf_count"]
    assert ndwi_row["status"] == "Unavailable"


def test_sequential_leaf_analysis_preserves_source_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end sequential Task 7E analysis generates reports cleanly without touching source cubes."""
    data_root = tmp_path / "poc_data"
    out_dir = tmp_path / "task7e_out"
    hdr_p, bin_p = _create_manifest_paths(data_root, "2020-09-10_003")

    arr = np.full((512, 512, 204), 0.11, dtype="<f4")
    wls = REAL_SPECIM_IQ_204_WLS
    arr[:, :, wls >= 700.0] = 0.125
    arr[200:260, 40:100, :] = 0.98
    arr[120:360, 180:400, wls < 700.0] = 0.10
    arr[120:360, 180:400, wls >= 730.0] = 0.48
    arr[180:200, 220:240, (wls >= 750.0) & (wls < 970.0)] = 1.10
    _write_test_envi(hdr_p, bin_p, arr, data_type=4, wls=wls)

    dat_md5_before = _file_md5(bin_p)
    hdr_md5_before = _file_md5(hdr_p)
    mocked_entry = replace(
        GRAPEVINE_POC_SAMPLE_MANIFEST[0],
        dat_md5=dat_md5_before,
        hdr_md5=hdr_md5_before,
        dat_bytes=int(bin_p.stat().st_size),
        hdr_bytes=int(hdr_p.stat().st_size),
    )
    monkeypatch.setattr(grapevine_mod, "GRAPEVINE_POC_SAMPLE_MANIFEST", (mocked_entry,))

    res = run_grapevine_poc_leaf_analysis(data_root, out_dir, save_masks=True)
    assert len(res["mask_summary_df"]) == 1
    assert res["mask_summary_df"].iloc[0]["calibration_puck_pixels"] >= 3600
    assert res["mask_summary_df"].iloc[0]["potential_specular_glare_pixels"] == 400
    assert (out_dir / "candidate_mask_summary.csv").exists()
    assert (out_dir / "per_sample_leaf_spectral_statistics.csv").exists()
    assert (out_dir / "per_sample_leaf_index_statistics.csv").exists()
    assert (out_dir / "glare_assessment.csv").exists()
    assert (out_dir / "figures" / "00_eight_sample_mask_comparison.png").exists()
    assert (out_dir / "masks" / "2020-09-10_003_Fdga1_mask.npz").exists()

    assert _file_md5(bin_p) == dat_md5_before
    assert _file_md5(hdr_p) == hdr_md5_before


@pytest.mark.parametrize(
    ("case_id", "rows", "cols", "band_idx", "fill_value"),
    [
        ("A_1x1_nan_core", slice(14, 15), slice(14, 15), 91, np.nan),
        ("B_1x1_posinf_core", slice(14, 15), slice(14, 15), 136, np.inf),
        ("C_1x1_neginf_core", slice(14, 15), slice(14, 15), 91, -np.inf),
        ("D_2x2_nan_core", slice(14, 16), slice(14, 16), 91, np.nan),
        ("E_2x2_inf_core", slice(14, 16), slice(14, 16), 136, np.inf),
        ("F_3x3_nan_core", slice(14, 17), slice(14, 17), 91, np.nan),
        ("G_1x1_nan_boundary", slice(6, 7), slice(16, 17), 18, np.nan),
    ],
)
def test_conservative_mask_post_closing_rejects_non_finite_core_and_boundary_pixels(
    case_id: str,
    rows: slice,
    cols: slice,
    band_idx: int,
    fill_value: float,
):
    """Task 7E-R2-R3: morphological closing must never reintroduce NaN/Inf into conservative leaf."""
    clean_cube = _make_synthetic_scene_cube()
    cfg = GrapevineMaskConfig(min_leaf_component_pixels=50, min_puck_component_pixels=20)
    clean_res = build_grapevine_candidate_leaf_mask(clean_cube, config=cfg)

    arr = clean_cube.cube.copy()
    arr[rows, cols, band_idx] = fill_value
    arr.setflags(write=False)
    corrupt_cube = HyperspectralCube(
        cube=arr, wavelengths=clean_cube.wavelengths, wavelength_unit="nm"
    )

    # Confirm intended non-finite values exist in the synthetic cube
    injected_patch = corrupt_cube.cube[rows, cols, band_idx]
    if np.isnan(fill_value):
        assert np.all(np.isnan(injected_patch)), case_id
    elif fill_value > 0:
        assert np.all(np.isposinf(injected_patch)), case_id
    else:
        assert np.all(np.isneginf(injected_patch)), case_id

    raw_before = corrupt_cube.cube.tobytes()
    res = build_grapevine_candidate_leaf_mask(corrupt_cube, config=cfg)
    res.verify_exclusivity_and_coverage()
    assert corrupt_cube.cube.flags.writeable is False
    assert corrupt_cube.cube.tobytes() == raw_before

    invalid_mask = np.zeros((48, 48), dtype=bool)
    invalid_mask[rows, cols] = True

    # Invalid pixels must NEVER enter conservative leaf or glare; must route to uncertain (label 2)
    assert not np.any(res.candidate_leaf_total[invalid_mask]), case_id
    assert not np.any(res.candidate_leaf[invalid_mask]), case_id
    assert not np.any(res.potential_specular_glare[invalid_mask]), case_id
    assert np.all(res.uncertain[invalid_mask]), case_id
    assert np.all(res.label_map[invalid_mask] == 2), case_id

    # Explicitly verify all 4 corners for 3x3 NaN core block (F)
    if case_id == "F_3x3_nan_core":
        for cr, cc in ((14, 14), (14, 16), (16, 14), (16, 16)):
            assert res.uncertain[cr, cc] and not res.candidate_leaf_total[cr, cc]

    # Immediate valid interior neighbors remain preserved in conservative leaf
    if case_id != "G_1x1_nan_boundary":
        r0, r1 = rows.start, rows.stop
        c0, c1 = cols.start, cols.stop
        ring_mask = np.zeros((48, 48), dtype=bool)
        ring_mask[r0 - 1 : r1 + 1, c0 - 1 : c1 + 1] = True
        ring_mask &= ~invalid_mask
        assert np.all(res.candidate_leaf[ring_mask]), case_id
        assert np.all(clean_res.candidate_leaf[ring_mask]), case_id
    else:
        assert res.candidate_leaf[7, 16] and res.candidate_leaf[6, 15] and res.candidate_leaf[6, 17]

    # Unrelated calibration puck & background classifications remain untouched
    np.testing.assert_array_equal(res.calibration_puck, clean_res.calibration_puck)
    np.testing.assert_array_equal(res.background, clean_res.background)
    np.testing.assert_array_equal(res.potential_specular_glare, clean_res.potential_specular_glare)
