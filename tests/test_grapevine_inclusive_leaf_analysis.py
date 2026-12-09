"""
Unit tests for Task 7E-R2 exploratory multi-cue inclusive Grapevine leaf mask
(`src/datasets/grapevine_inclusive_leaf_analysis.py`).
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
from src.datasets.grapevine_inclusive_leaf_analysis import (
    GrapevineInclusiveMaskConfig,
    build_grapevine_inclusive_candidate_leaf_mask,
    run_grapevine_poc_inclusive_analysis,
)
from src.datasets.grapevine_leaf_analysis import (
    GrapevineMaskConfig,
    build_grapevine_candidate_leaf_mask,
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


def _build_comprehensive_synthetic_cube() -> HyperspectralCube:
    """Create a 64x64x204 Specim IQ scene exercising all 10 Part G cases."""
    wls = REAL_SPECIM_IQ_204_WLS.copy()
    arr = np.full((64, 64, 204), 0.10, dtype=np.float32)

    # 0. Tray background (low NDVI ~ 0.11, NIR=0.125) + bottom-tray gradient strip (NIR=0.24, NDVI~0.26)
    arr[:, :, wls >= 700.0] = 0.125
    arr[56:62, 0:22, wls < 700.0] = 0.14
    arr[56:62, 0:22, wls >= 700.0] = 0.24

    # 1. Main conservative leaf blade [8:30, 14:38] (green peak 0.17, red 0.07, RE 0.30, NIR 0.65, NDVI~0.81)
    arr[8:30, 14:38, wls < 500.0] = 0.07
    arr[8:30, 14:38, (wls >= 500.0) & (wls < 600.0)] = 0.17
    arr[8:30, 14:38, (wls >= 600.0) & (wls < 700.0)] = 0.07
    arr[8:30, 14:38, (wls >= 700.0) & (wls < 730.0)] = 0.30
    arr[8:30, 14:38, wls >= 730.0] = 0.65

    # Case 1: Red/discoloured internal leaf hole inside leaf [13:18, 19:24] (NIR=0.60, RE=0.42, Red=0.26, Blue=0.08 -> NDVI~0.395)
    arr[13:18, 19:24, wls < 500.0] = 0.08
    arr[13:18, 19:24, (wls >= 500.0) & (wls < 600.0)] = 0.09
    arr[13:18, 19:24, (wls >= 600.0) & (wls < 700.0)] = 0.26
    arr[13:18, 19:24, (wls >= 700.0) & (wls < 730.0)] = 0.42
    arr[13:18, 19:24, wls >= 730.0] = 0.60

    # Case 2: Chlorotic/red outer margin connected on top-left of leaf [10:15, 11:14] (NIR=0.48, Red=0.20, RE=0.35, Green=0.14, Blue=0.07 -> NDVI~0.41)
    arr[10:15, 11:14, wls < 500.0] = 0.07
    arr[10:15, 11:14, (wls >= 500.0) & (wls < 600.0)] = 0.14
    arr[10:15, 11:14, (wls >= 600.0) & (wls < 700.0)] = 0.20
    arr[10:15, 11:14, (wls >= 700.0) & (wls < 730.0)] = 0.35
    arr[10:15, 11:14, wls >= 730.0] = 0.48

    # Case 3: Internal leaf-fold shadow [20:25, 19:24] enclosed inside leaf (high NDVI~0.83, low NIR=0.11 < 0.18)
    arr[20:25, 19:24, wls < 700.0] = 0.01
    arr[20:25, 19:24, (wls >= 700.0) & (wls < 730.0)] = 0.04
    arr[20:25, 19:24, wls >= 730.0] = 0.11

    # Case 4a: Exterior cast tray shadow adjacent to right margin [12:18, 38:42] (NDVI~0.64, NIR=0.09) -> must remain uncertain!
    arr[12:18, 38:42, wls < 700.0] = 0.02
    arr[12:18, 38:42, wls >= 700.0] = 0.09

    # Case 4b: Adversarial elevated-NIR cast-shadow tray edge [20:24, 38:41] (NIR=0.22 < 0.28, Red=0.085 -> NDVI=0.443) -> must remain uncertain!
    arr[20:24, 38:41, wls < 700.0] = 0.085
    arr[20:24, 38:41, wls >= 700.0] = 0.22

    # Case 5b: Disconnected distant red/low-NDVI high-NIR patch on tray [56:60, 28:32] (NDVI~0.35, NIR=0.50, disconnected) -> uncertain, NEVER background or leaf!
    arr[56:60, 28:32, wls < 500.0] = 0.08
    arr[56:60, 28:32, (wls >= 500.0) & (wls < 600.0)] = 0.09
    arr[56:60, 28:32, (wls >= 600.0) & (wls < 700.0)] = 0.24
    arr[56:60, 28:32, (wls >= 700.0) & (wls < 730.0)] = 0.36
    arr[56:60, 28:32, wls >= 730.0] = 0.50

    # Case 6: Calibration puck in [36:48, 44:56] + dark holder ring abutting an attached leaf corner / arm [29:38, 35:45]
    # First place dark holder zone & leaf overlap right near [35:38, 37:44]
    arr[28:39, 34:42, wls < 500.0] = 0.07
    arr[28:39, 34:42, (wls >= 500.0) & (wls < 600.0)] = 0.15
    arr[28:39, 34:42, (wls >= 600.0) & (wls < 700.0)] = 0.07
    arr[28:39, 34:42, (wls >= 700.0) & (wls < 730.0)] = 0.30
    arr[28:39, 34:42, wls >= 730.0] = 0.62
    arr[36:48, 44:56, :] = 0.98
    arr[35, 44:56, :] = 0.04  # dark puck holder border right on top edge

    # Case 7: Petiole-like 1-pixel narrow connection [19, 8:14] attached to leaf blade
    arr[19, 8:14, wls < 500.0] = 0.07
    arr[19, 8:14, (wls >= 500.0) & (wls < 600.0)] = 0.14
    arr[19, 8:14, (wls >= 600.0) & (wls < 700.0)] = 0.08
    arr[19, 8:14, (wls >= 700.0) & (wls < 730.0)] = 0.28
    arr[19, 8:14, wls >= 730.0] = 0.55

    # Case 8: Isolated detached high-NDVI fragment [46:48, 8:10] (< min_leaf_component_pixels)
    arr[46:48, 8:10, wls < 700.0] = 0.08
    arr[46:48, 8:10, wls >= 730.0] = 0.45

    # Case 9a: Multi-band (>1.0) interior glare [11:13, 25:28]
    arr[11:13, 25:28, (wls >= 750.0) & (wls < 970.0)] = 1.12
    # Case 9b: Broadband glare (VIS >= 0.35 & NIR >= 0.90) without >1.0 [15:17, 29:32]
    arr[15:17, 29:32, wls < 700.0] = 0.38
    arr[15:17, 29:32, wls >= 730.0] = 0.94
    # Case 9c: Legitimate bright diffuse high-NIR leaf (NIR=0.95 >= 0.90, VIS~0.10 < 0.35, no >1.0) [22:25, 29:33]
    arr[22:25, 29:33, wls >= 730.0] = 0.95

    # Case 10: Non-finite pixels (one in tray (0, 0), one abutting chlorotic margin (12, 10))
    arr[0, 0, 91] = np.nan
    arr[12, 10, 136] = np.inf

    arr.setflags(write=False)
    return HyperspectralCube(cube=arr, wavelengths=wls, wavelength_unit="nm")


def test_inclusive_mask_covers_all_10_multi_cue_and_safety_cases():
    """Verify multi-cue recovery, shadow separation, puck locking, glare, determinism, and immutability."""
    cube = _build_comprehensive_synthetic_cube()
    raw_before = cube.cube.tobytes()

    base_cfg = GrapevineMaskConfig(min_leaf_component_pixels=50, min_puck_component_pixels=20)
    inc_cfg = GrapevineInclusiveMaskConfig(conservative_config=base_cfg)

    res1 = build_grapevine_inclusive_candidate_leaf_mask(cube, config=inc_cfg)
    res2 = build_grapevine_inclusive_candidate_leaf_mask(cube, config=inc_cfg)
    cons_only = build_grapevine_candidate_leaf_mask(cube, config=base_cfg)

    # Spatial shape, determinism, 7-class exclusivity, and unchanged Task 7E baseline
    assert res1.label_map.shape == (64, 64)
    np.testing.assert_array_equal(res1.label_map, res2.label_map)
    np.testing.assert_array_equal(res1.conservative_leaf_total, cons_only.candidate_leaf_total)
    res1.verify_exclusivity_and_coverage()

    # Immutability: original array untouched & read-only, R > 1.0 never clipped
    assert cube.cube.flags.writeable is False
    assert cube.cube.tobytes() == raw_before
    assert float(np.max(cube.cube[11:13, 25:28, :])) > 1.0

    # 1. Red internal leaf hole recovered as inclusive_leaf_extension (label 4)
    assert not np.any(cons_only.candidate_leaf_total[14:17, 20:23])
    assert np.all(res1.inclusive_leaf_extension[14:17, 20:23])
    assert np.all(res1.label_map[14:17, 20:23] == 4)

    # 2. Chlorotic/red leaf margin recovered as inclusive_leaf_extension
    assert np.all(res1.inclusive_leaf_extension[10:15, 11:14])

    # 3. Internal leaf-fold shadow enclosed in leaf stays internal_shadow_candidate (label 6), separate from leaf
    assert np.all(res1.internal_shadow_candidate[21:24, 20:23])
    assert not np.any(res1.inclusive_leaf_total[21:24, 20:23])
    assert np.all(res1.label_map[21:24, 20:23] == 6)

    # 4a & 4b. Adjacent exterior cast shadows (both low-NIR and elevated-NIR=0.22) remain uncertain (NEVER leaf or internal_shadow!)
    assert np.all(res1.uncertain[12:18, 38:42])
    assert np.all(res1.uncertain[20:24, 38:41])
    assert not np.any(res1.inclusive_leaf_total[12:18, 38:42])
    assert not np.any(res1.internal_shadow_candidate[12:18, 38:42])

    # 5a & 5b. Elevated-NIR tray gradient stays background; distant disconnected red/NIR patch stays uncertain (neither bg nor leaf!)
    assert np.all(res1.background[56:62, 0:22])
    assert np.all(res1.uncertain[56:60, 28:32])
    assert not np.any(res1.background[56:60, 28:32])
    assert not np.any(res1.inclusive_leaf_total[56:60, 28:32])

    # 6. Calibration puck & dark holder boundary take top precedence over overlapping/adjacent leaf pixels
    assert np.all(res1.calibration_puck[36:48, 44:56])
    assert res1.calibration_puck[35, 44]
    assert not np.any(res1.inclusive_leaf_total[35:48, 44:56])

    # 7. 1-pixel narrow petiole connection stripped by conservative opening(1) is recovered by inclusive propagation
    assert not np.any(cons_only.candidate_leaf_total[19, 8:13])
    assert np.all(res1.inclusive_leaf_extension[19, 8:13])
    assert np.all(res1.inclusive_leaf_total[19, 8:14])

    # 8. Small detached fragment remains uncertain
    assert np.all(res1.uncertain[46:48, 8:10])

    # 9. Multi-band >1.0 glare AND broadband glare flagged as label 5; bright diffuse NIR=0.95 stays non-glare conservative leaf (label 3)
    assert np.all(res1.potential_specular_glare[11:13, 25:28])
    assert np.all(res1.potential_specular_glare[15:17, 29:32])
    assert np.all(res1.conservative_candidate_leaf[22:25, 29:33])
    assert not np.any(res1.potential_specular_glare[22:25, 29:33])

    # 10. Non-finite pixels strictly in uncertain
    assert res1.uncertain[0, 0] and res1.uncertain[12, 10]


def test_sequential_inclusive_analysis_generates_isolated_outputs_and_preserves_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end Task 7E-R2 sequential runner writes expected CSVs/figures without mutating raw files."""
    data_root = tmp_path / "poc_data"
    out_dir = tmp_path / "task7e_r2_out"
    hdr_p, bin_p = _create_manifest_paths(data_root, "2020-09-10_003")

    wls = REAL_SPECIM_IQ_204_WLS
    arr = np.full((512, 512, 204), 0.10, dtype="<f4")
    arr[:, :, wls >= 700.0] = 0.125
    arr[200:260, 40:100, :] = 0.98
    arr[120:360, 180:400, wls < 500.0] = 0.07
    arr[120:360, 180:400, (wls >= 500.0) & (wls < 600.0)] = 0.16
    arr[120:360, 180:400, (wls >= 600.0) & (wls < 700.0)] = 0.07
    arr[120:360, 180:400, (wls >= 700.0) & (wls < 730.0)] = 0.30
    arr[120:360, 180:400, wls >= 730.0] = 0.60
    # Red interior patch inside leaf
    arr[180:200, 240:260, wls < 600.0] = 0.08
    arr[180:200, 240:260, (wls >= 600.0) & (wls < 700.0)] = 0.26
    arr[180:200, 240:260, (wls >= 700.0) & (wls < 730.0)] = 0.42
    arr[180:200, 240:260, wls >= 730.0] = 0.60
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

    res = run_grapevine_poc_inclusive_analysis(data_root, out_dir, save_masks=True)
    assert res["mask_summary_df"].iloc[0]["recovered_pixels"] == 400
    assert (out_dir / "inclusive_mask_summary.csv").exists()
    assert (out_dir / "recovered_region_summary.csv").exists()
    assert (out_dir / "inclusive_spectral_comparison.csv").exists()
    assert (out_dir / "inclusive_index_sensitivity.csv").exists()
    assert (out_dir / "figures" / "00_conservative_vs_inclusive_8cubes.png").exists()
    assert (out_dir / "figures" / "01_spectral_sensitivity_8cubes.png").exists()
    assert (out_dir / "masks" / "2020-09-10_003_Fdga1_inclusive_mask.npz").exists()

    # Confirm NDWI stays Unavailable per Gao (1996)
    ndwi_rows = res["index_df"][res["index_df"]["index"] == "NDWI"]
    assert (ndwi_rows["status"] == "Unavailable").all()
    assert _file_md5(bin_p) == dat_md5_before
    assert _file_md5(hdr_p) == hdr_md5_before


def _make_clean_finite_audit_cube() -> HyperspectralCube:
    """Build a 64x64x204 scene with a large uniform leaf core, inclusive lobe, shadow, glare, and puck."""
    wls = REAL_SPECIM_IQ_204_WLS.copy()
    arr = np.full((64, 64, 204), 0.10, dtype=np.float32)
    arr[:, :, wls >= 700.0] = 0.125

    # Uniform conservative leaf core [8:36, 14:42]
    arr[8:36, 14:42, wls < 500.0] = 0.07
    arr[8:36, 14:42, (wls >= 500.0) & (wls < 600.0)] = 0.17
    arr[8:36, 14:42, (wls >= 600.0) & (wls < 700.0)] = 0.07
    arr[8:36, 14:42, (wls >= 700.0) & (wls < 730.0)] = 0.30
    arr[8:36, 14:42, wls >= 730.0] = 0.65

    # Inclusive extension lobe [12:24, 10:14] attached along left margin
    arr[12:24, 10:14, wls < 500.0] = 0.07
    arr[12:24, 10:14, (wls >= 500.0) & (wls < 600.0)] = 0.14
    arr[12:24, 10:14, (wls >= 600.0) & (wls < 700.0)] = 0.20
    arr[12:24, 10:14, (wls >= 700.0) & (wls < 730.0)] = 0.35
    arr[12:24, 10:14, wls >= 730.0] = 0.48

    # Enclosed internal shadow patch [27:32, 30:35]
    arr[27:32, 30:35, wls < 700.0] = 0.01
    arr[27:32, 30:35, (wls >= 700.0) & (wls < 730.0)] = 0.04
    arr[27:32, 30:35, wls >= 730.0] = 0.11

    # Multi-band specular glare patch [10:13, 35:39]
    arr[10:13, 35:39, (wls >= 750.0) & (wls < 970.0)] = 1.12

    # Calibration puck [46:58, 46:58]
    arr[46:58, 46:58, :] = 0.98

    arr.setflags(write=False)
    return HyperspectralCube(cube=arr, wavelengths=wls, wavelength_unit="nm")


@pytest.mark.parametrize(
    ("scenario", "rows", "cols", "band_idx", "fill_value", "expected_region"),
    [
        ("A_1x1_nan_conservative_core", slice(18, 19), slice(22, 23), 91, np.nan, "conservative"),
        ("B_1x1_posinf_conservative_core", slice(18, 19), slice(22, 23), 136, np.inf, "conservative"),
        ("C_1x1_neginf_conservative_core", slice(18, 19), slice(22, 23), 18, -np.inf, "conservative"),
        ("D_2x2_nan_conservative_core", slice(18, 20), slice(22, 24), 91, np.nan, "conservative"),
        ("E_2x2_inf_conservative_core", slice(18, 20), slice(22, 24), 136, np.inf, "conservative"),
        ("F_3x3_nan_conservative_core", slice(17, 20), slice(21, 24), 91, np.nan, "conservative"),
        ("G_1x1_nan_conservative_boundary", slice(8, 9), slice(22, 23), 52, np.nan, "boundary"),
        ("H_1x1_inf_inclusive_extension", slice(18, 19), slice(11, 12), 105, np.inf, "extension"),
    ],
)
def test_inclusive_and_conservative_finite_pixel_integrity_scenarios(
    scenario: str,
    rows: slice,
    cols: slice,
    band_idx: int,
    fill_value: float,
    expected_region: str,
):
    """Task 7E-R2-R3: verify Scenarios A–H independently keep invalid pixels out of leaf masks."""
    clean_cube = _make_clean_finite_audit_cube()
    base_cfg = GrapevineMaskConfig(min_leaf_component_pixels=50, min_puck_component_pixels=20)
    inc_cfg = GrapevineInclusiveMaskConfig(conservative_config=base_cfg)

    clean_cons = build_grapevine_candidate_leaf_mask(clean_cube, config=base_cfg)
    clean_inc = build_grapevine_inclusive_candidate_leaf_mask(clean_cube, config=inc_cfg)

    arr = clean_cube.cube.copy()
    arr[rows, cols, band_idx] = fill_value
    arr.setflags(write=False)
    corrupt_cube = HyperspectralCube(
        cube=arr, wavelengths=clean_cube.wavelengths, wavelength_unit="nm"
    )

    # 1. Independently verify invalid values exist in the synthetic cube
    injected = corrupt_cube.cube[rows, cols, band_idx]
    if np.isnan(fill_value):
        assert np.all(np.isnan(injected)), scenario
    elif fill_value > 0:
        assert np.all(np.isposinf(injected)), scenario
    else:
        assert np.all(np.isneginf(injected)), scenario

    raw_before = corrupt_cube.cube.tobytes()
    cons_res = build_grapevine_candidate_leaf_mask(corrupt_cube, config=base_cfg)
    inc_res1 = build_grapevine_inclusive_candidate_leaf_mask(corrupt_cube, config=inc_cfg)
    inc_res2 = build_grapevine_inclusive_candidate_leaf_mask(corrupt_cube, config=inc_cfg)

    # Determinism, immutability, exclusivity & baseline alignment
    np.testing.assert_array_equal(inc_res1.label_map, inc_res2.label_map)
    np.testing.assert_array_equal(inc_res1.conservative_leaf_total, cons_res.candidate_leaf_total)
    cons_res.verify_exclusivity_and_coverage()
    inc_res1.verify_exclusivity_and_coverage()
    assert corrupt_cube.cube.flags.writeable is False
    assert corrupt_cube.cube.tobytes() == raw_before

    invalid_mask = np.zeros((64, 64), dtype=bool)
    invalid_mask[rows, cols] = True

    # Confirm the baseline region was genuinely leaf before corruption
    if expected_region == "conservative":
        assert np.all(clean_cons.candidate_leaf[invalid_mask]), scenario
        assert np.all(clean_inc.conservative_candidate_leaf[invalid_mask]), scenario
    elif expected_region == "extension":
        assert np.all(clean_inc.inclusive_leaf_extension[invalid_mask]), scenario

    # 2. Invalid pixels NEVER enter conservative or inclusive leaf, glare, shadow, or background
    assert not np.any(cons_res.candidate_leaf_total[invalid_mask]), scenario
    assert not np.any(cons_res.candidate_leaf[invalid_mask]), scenario
    assert not np.any(cons_res.potential_specular_glare[invalid_mask]), scenario
    assert np.all(cons_res.uncertain[invalid_mask]), scenario
    assert np.all(cons_res.label_map[invalid_mask] == 2), scenario

    assert not np.any(inc_res1.inclusive_leaf_total[invalid_mask]), scenario
    assert not np.any(inc_res1.conservative_candidate_leaf[invalid_mask]), scenario
    assert not np.any(inc_res1.inclusive_leaf_extension[invalid_mask]), scenario
    assert not np.any(inc_res1.potential_specular_glare[invalid_mask]), scenario
    assert not np.any(inc_res1.internal_shadow_candidate[invalid_mask]), scenario
    assert not np.any(inc_res1.background[invalid_mask]), scenario
    assert np.all(inc_res1.uncertain[invalid_mask]), scenario
    assert np.all(inc_res1.label_map[invalid_mask] == 2), scenario

    # 3. For 3x3 NaN block (F), explicitly verify all four corners
    if scenario == "F_3x3_nan_conservative_core":
        for cr, cc in ((17, 21), (17, 23), (19, 21), (19, 23)):
            assert cons_res.uncertain[cr, cc] and not cons_res.candidate_leaf_total[cr, cc]
            assert inc_res1.uncertain[cr, cc] and not inc_res1.inclusive_leaf_total[cr, cc]

    # 4. Valid neighboring pixels remain preserved
    r0, r1 = rows.start, rows.stop
    c0, c1 = cols.start, cols.stop
    ring = np.zeros((64, 64), dtype=bool)
    ring[r0 - 1 : r1 + 1, c0 - 1 : c1 + 1] = True
    ring &= ~invalid_mask
    if expected_region == "conservative":
        assert np.all(cons_res.label_map[ring] == 3), scenario
        assert np.all(inc_res1.label_map[ring] == 3), scenario
    elif expected_region == "extension":
        assert np.all(inc_res1.label_map[ring] == 4), scenario
    elif expected_region == "boundary":
        assert inc_res1.label_map[9, 22] == 3
        assert inc_res1.label_map[8, 21] == 3
        assert inc_res1.label_map[8, 23] == 3

    # 5. Unrelated classes (puck, internal shadow, glare, background) remain unchanged
    np.testing.assert_array_equal(inc_res1.calibration_puck, clean_inc.calibration_puck)
    np.testing.assert_array_equal(inc_res1.internal_shadow_candidate, clean_inc.internal_shadow_candidate)
    np.testing.assert_array_equal(inc_res1.potential_specular_glare, clean_inc.potential_specular_glare)
    np.testing.assert_array_equal(inc_res1.background, clean_inc.background)
    if expected_region != "extension":
        np.testing.assert_array_equal(inc_res1.inclusive_leaf_extension, clean_inc.inclusive_leaf_extension)

