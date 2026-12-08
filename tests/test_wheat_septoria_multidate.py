"""
Task 6.4 Tests: Multi-Date Biological Identity Audit, Missing/Duplicate/Conflict Handling,
Date-Specific Coordinate Invariants, Calibration Status Handling, and No Training/Export Guardrails.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.datasets import (
    CalibrationStatus,
    CoordinateTransformConfig,
    CoordinateTransformMode,
    IdentityMatchLevel,
    ReadinessLevel,
    TemporalLeafObservation,
    VerificationStatus,
    assess_experimental_label_support,
    assess_multidate_readiness,
    audit_date_coordinate_consistency,
    audit_metadata_tables_strict,
    audit_wheat_septoria_integrity,
    build_temporal_identity_audit,
    create_swir_transform_config,
    inspect_radiometric_calibration_readiness,
    parse_leaf_coordinate_csv,
)


def _obs(
    pot: int = 14,
    side: str = "G",
    leaf: int = 1,
    date: str = "2021-03-11",
    dpi: int = -1,
    genotype: str = "EPO_68",
    treatment: str = "Infected",
    conf: int = 1,
    row_mean: float = 140.0,
    mono: bool = True,
    exp_cnt: int = 3,
    obs_cnt: int = 3,
    clean: bool = True,
    csv_valid: bool = True,
) -> TemporalLeafObservation:
    return TemporalLeafObservation(
        leaf_id=f"POT{pot:02d}_{side}_L{leaf}",
        plant_id=f"POT{pot:02d}_{side}",
        pot=pot,
        side=side,
        leaf_num=leaf,
        sensor="SWIR",
        acquisition_date=date,
        dpi=dpi,
        group_id=f"{pot:02d}_{side}",
        group_exists=True,
        group_is_clean=clean,
        csv_exists=True,
        csv_valid=csv_valid,
        pixel_count=3200,
        row_mean=row_mean,
        genotype=genotype,
        treatment=treatment,
        confidence_level=conf,
        expected_leaves_in_table=exp_cnt,
        observed_leaves_in_group=obs_cnt,
        scan_order_monotonic=mono,
    )


def test_temporal_identity_matching_and_no_false_physical_claim():
    """4-date matching POT_SIDE_L links metadata plausibly but NEVER falsely claims verified physical leaf tracking."""
    dates = [("2021-03-11", -1, 140.0), ("2021-03-20", 8, 180.0), ("2021-03-24", 12, 155.0), ("2021-03-30", 18, 210.0)]
    obs = [_obs(pot=14, side="G", leaf=1, date=d, dpi=dpi, row_mean=rm) for d, dpi, rm in dates]

    recs, summary = build_temporal_identity_audit(obs, target_dpis=(-1, 8, 12, 18), has_physical_leaf_tags=False)
    assert len(recs) == 1
    r = recs[0]
    assert r.is_complete_sequence is True
    assert r.is_partial_sequence is False
    assert r.missing_dpis == []
    assert r.metadata_identity_matched is True
    assert r.plausible_biological_match is True
    # Guardrail: metadata match must NOT promote physical leaf correspondence without tag provenance
    assert r.physical_leaf_correspondence_verified is False
    assert r.identity_classification == IdentityMatchLevel.PLAUSIBLE_POT_SIDE_TRACKING
    assert r.row_mean_shift_range_px == pytest.approx(70.0)
    assert summary["complete_4date_leaf_ids"] == 1
    assert summary["independently_verified_physical_leaves"] == 0


def test_missing_dates_and_partial_sequences_preserved():
    """Missing dates must remain explicitly missing without imputation."""
    obs = [
        _obs(pot=25, side="D", leaf=1, date="2021-03-11", dpi=-1),
        _obs(pot=25, side="D", leaf=1, date="2021-03-20", dpi=8),
        _obs(pot=25, side="D", leaf=1, date="2021-03-24", dpi=12),
        # 18 dpi missing
        _obs(pot=1, side="G", leaf=1, date="2021-03-11", dpi=-1),
    ]
    recs, summary = build_temporal_identity_audit(obs, target_dpis=(-1, 8, 12, 18))
    by_id = {r.leaf_id: r for r in recs}

    r_part = by_id["POT25_D_L1"]
    assert r_part.is_complete_sequence is False
    assert r_part.is_partial_sequence is True
    assert r_part.missing_dpis == [18]
    assert r_part.sequence_pattern == "-1,8,12"

    r_single = by_id["POT01_G_L1"]
    assert r_single.is_single_date_only is True
    assert r_single.missing_dpis == [8, 12, 18]
    assert r_single.metadata_identity_matched is False
    assert r_single.identity_classification == IdentityMatchLevel.SINGLE_DATE_ONLY

    assert summary["partial_multidate_leaf_ids"] == 1
    assert summary["single_date_only_leaf_ids"] == 1
    assert summary["complete_4date_leaf_ids"] == 0


def test_duplicate_observations_and_conflicting_metadata_detected():
    """Duplicates, genotype/treatment conflicts, confidence conflicts, and table mismatches are caught."""
    obs = [
        # Duplicate date on POT13_G_L1
        _obs(pot=13, side="G", leaf=1, date="2021-03-11", dpi=-1),
        _obs(pot=13, side="G", leaf=1, date="2021-03-11", dpi=-1),
        # Conflicting treatment + genotype across dates on POT20_D_L2
        _obs(pot=20, side="D", leaf=2, date="2021-03-11", dpi=-1, genotype="EPO_67", treatment="Infected", conf=1, mono=False),
        _obs(pot=20, side="D", leaf=2, date="2021-03-20", dpi=8, genotype="EPO_68", treatment="Non-infected", conf=2, exp_cnt=2, obs_cnt=3),
    ]
    recs, _ = build_temporal_identity_audit(obs, target_dpis=(-1, 8, 12, 18))
    by_id = {r.leaf_id: r for r in recs}

    r_dup = by_id["POT13_G_L1"]
    assert r_dup.duplicate_observation_dates == ["2021-03-11"]
    assert r_dup.metadata_identity_matched is False
    assert r_dup.identity_classification == IdentityMatchLevel.CONFLICTING_OR_AMBIGUOUS

    r_conf = by_id["POT20_D_L2"]
    assert len(r_conf.metadata_conflicts) >= 4  # genotype, treatment, conf, count mismatch
    assert r_conf.rank_order_swap_detected is True
    assert r_conf.metadata_identity_matched is False
    assert r_conf.plausible_biological_match is False
    assert r_conf.physical_leaf_correspondence_verified is False


def test_strict_metadata_table_audit_flags_duplicates_and_sensor_conflicts(tmp_path: Path):
    """Strict metadata audit catches duplicate Data_description keys and VNIR/SWIR table conflicts."""
    ann_dir = tmp_path / "dataverse_files" / "Data annotation"
    ann_dir.mkdir(parents=True)
    (ann_dir / "Data_description.csv").write_text(
        "\n".join(
            [
                "Table: desc;;;;;;",
                ";;;;;;",
                "Pot [1];Side [2];Leaf [3];Genotype [4];Treatment [5];Confidence level [6];;",
                "13;G;1;EPO_68;Infected;1;;",
                "13;G;1;EPO_68;Non-infected;2;;",  # duplicate conflicting key!
                "13;G;2;EPO_68;Infected;2;;",
            ]
        ),
        encoding="latin-1",
    )
    (ann_dir / "SWIR_data.csv").write_text(
        "\n".join(
            [
                "SWIR table;;;;;",
                ";;;;;",
                ";;Date (dpi) [1];-1;;8;",
                "Pot [2];Genotype [3];Treatment [4];G [5];D [6];G;D",
                "13;EPO_68;Infected;1;2;2;2",
            ]
        ),
        encoding="latin-1",
    )
    (ann_dir / "VNIR_data.csv").write_text(
        "\n".join(
            [
                "VNIR table;;;;;",
                ";;;;;",
                ";;Date (dpi) [1];-1;;8;",
                "Pot [2];Genotype [3];Treatment [4];G [5];D [6];G;D",
                "13;EPO_68;Infected;2;1;2;2",
            ]
        ),
        encoding="latin-1",
    )

    strict = audit_metadata_tables_strict(tmp_path)
    assert strict.duplicate_dd_leaf_keys == [(13, "G", 1)]
    assert len(strict.dd_key_conflicts) == 2
    assert any("Duplicate differing row" in c for c in strict.dd_key_conflicts)
    assert any("Intra-group conflict" in c for c in strict.dd_key_conflicts)
    assert len(strict.vnir_vs_swir_table_differences) == 2
    assert len(strict.pot_side_confidence_variations) >= 1


def _write_minimal_envi_swir_group(
    folder: Path,
    gid: str,
    acq_date: str,
    true_dc: int = -4,
    with_slope: bool = True,
) -> Path:
    """Create a synthetic valid SWIR BIL ENVI group + 2 sloped leaf CSVs."""
    h, w, b = 90, 80, 12
    ann_w = 64
    gdir = folder / gid
    gdir.mkdir(parents=True, exist_ok=True)
    hdr_text = "\n".join(
        [
            "ENVI",
            "description = {",
            " Frameperiod = 17400",
            " Integration time = 12000",
            " NumberOfAvg = 5",
            " CalibAvailable = 1",
            " Number of background = 200",
            " FPA temperature (Start\\End): = 0\\205",
            "}",
            f"lines = {h}",
            f"samples = {w}",
            f"bands = {b}",
            "header offset = 0",
            f"acquisition date = {acq_date}",
            "data type = 12",
            "data ignore value = 16383",
            "interleave = bil",
            "byte order = 0",
            "wavelength units = nm",
            f"wavelength = {{{', '.join(f'{1000 + i * 100:.2f}' for i in range(b))}}}",
        ]
    )
    (gdir / f"{gid}.hdr").write_text(hdr_text, encoding="utf-8")

    # Build BIL payload: uniform bright top reference strip + 2 sloped leaves
    cube_bil = np.full((h, b, w), 300, dtype="<u2")
    cube_bil[:8, :, :] = 10000
    xs = np.arange(w)
    leaves_cfg = [(1, 25, 0.22 if with_slope else 0.0), (2, 55, 0.18 if with_slope else 0.0)]
    for lnum, r_base, slp in leaves_cfg:
        y_c = np.round(r_base + slp * xs + (2.5 * np.sin(xs / 10.0) if with_slope else 0.0)).astype(int)
        for x in xs:
            yc = int(np.clip(y_c[x], 15, h - 7))
            cube_bil[yc - 4 : yc + 5, :, x] = 3200
        rows_txt = []
        for c1 in range(1, ann_w + 1):
            x_nat = w - c1 + true_dc
            if 0 <= x_nat < w:
                yc = int(np.clip(y_c[x_nat], 15, h - 7))
                for r0b in range(yc - 4, yc + 5):
                    rows_txt.append(f"{r0b + 1},{c1}")
        (gdir / f"{gid}_leaf{lnum}.csv").write_text("\n".join(rows_txt), encoding="utf-8")

    cube_bil.tofile(gdir / f"{gid}.hyspex")
    return gdir


def test_date_specific_coordinate_validation_preserves_raw_and_blocks_verified_and_export(tmp_path: Path):
    """Coordinate audit preserves raw coordinates, blocks pixel export, and refuses VERIFIED / export configs."""
    # Metadata CSVs required by audit_wheat_septoria_integrity
    ann_dir = tmp_path / "dataverse_files" / "Data annotation"
    ann_dir.mkdir(parents=True)
    (ann_dir / "Data_description.csv").write_text(
        "Pot;Side;Leaf;Genotype;Treatment;Confidence level;;\n"
        "13;G;1;EPO_68;Infected;1;;\n"
        "13;G;2;EPO_68;Infected;1;;\n",
        encoding="latin-1",
    )
    (ann_dir / "SWIR_data.csv").write_text(
        "Table;;;;\n;;;;\n;;Date (dpi) [1];-1;;8;\nPot [2];Genotype [3];Treatment [4];G [5];D [6];G;D\n"
        "13;EPO_68;Infected;2;;2;\n",
        encoding="latin-1",
    )

    f1 = tmp_path / "20210311SWIR"
    f2 = tmp_path / "20210320SWIR"
    _write_minimal_envi_swir_group(f1, "13_G", "2021-03-11", true_dc=-5, with_slope=True)
    _write_minimal_envi_swir_group(f2, "13_G", "2021-03-20", true_dc=-2, with_slope=False)

    integ = audit_wheat_septoria_integrity(
        tmp_path,
        scan_binary_payloads=True,
        folder_filter=["20210311SWIR", "20210320SWIR"],
        date_dpi_map={"2021-03-11": -1, "2021-03-20": 8},
    )
    assert len(integ.valid_clean_groups) == 2

    cfg = CoordinateTransformConfig(
        sensor="SWIR",
        native_height=90,
        native_width=80,
        expected_annotation_width=64,
        row_offset=-1,
        horizontal_flip=True,
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        dc_range=(-10, 0),
        trim_margin_x_px=4,
        erode_margin_y_px=1,
        min_fit_landmarks=25,
        min_val_landmarks=25,
        min_fit_ambiguity_delta_px=0.05,
        min_val_y_std_px=1.5,
        max_val_rmse_px=1.5,
        max_val_max_error_px=3.5,
        max_fit_val_dc_gap_px=5,
        ambiguity_shift_margin_px=3,
        min_extracted_pixels=40,
        require_independent_validation=True,
        allow_labelled_pixel_export=False,
    )

    raw_before_bytes = (f1 / "13_G" / "13_G_leaf1.csv").read_bytes()
    raw_before_parsed = parse_leaf_coordinate_csv(f1 / "13_G" / "13_G_leaf1.csv", expected_max_row=90, expected_max_col=64)

    group_rows, leaf_rows, date_sum = audit_date_coordinate_consistency(integ.groups, config=cfg, read_cube_strips=True)

    # Original files and parsed coordinates preserved identically
    assert (f1 / "13_G" / "13_G_leaf1.csv").read_bytes() == raw_before_bytes
    raw_after_parsed = parse_leaf_coordinate_csv(f1 / "13_G" / "13_G_leaf1.csv", expected_max_row=90, expected_max_col=64)
    np.testing.assert_array_equal(raw_after_parsed.original_coords, raw_before_parsed.original_coords)

    # Date 1 sloped -> PARTIALLY_VERIFIED (never VERIFIED), Date 2 flat -> AMBIGUOUS
    by_date = {r["acquisition_date"]: r for r in group_rows}
    assert by_date["2021-03-11"]["verification_status"] == VerificationStatus.PARTIALLY_VERIFIED.value
    assert by_date["2021-03-20"]["verification_status"] == VerificationStatus.AMBIGUOUS.value
    assert all(r["verification_status"] != "VERIFIED" for r in group_rows)
    assert all(r["labelled_pixel_export_allowed"] is False for r in group_rows)
    assert all(r["labelled_pixel_export_allowed"] is False for r in leaf_rows)
    assert len(date_sum) == 2

    # Explicitly refuse any attempt to run audit with labelled pixel export enabled
    bad_cfg = create_swir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        allow_labelled_pixel_export=True,
    )
    with pytest.raises(ValueError, match="prohibits enabling labelled pixel export"):
        audit_date_coordinate_consistency(integ.groups, config=bad_cfg, read_cube_strips=False)


def test_calibration_status_and_readiness_guardrails(tmp_path: Path):
    """Calibration audit never invents reflectance conversion and readiness matrix refuses premature GO."""
    ann_dir = tmp_path / "dataverse_files" / "Data annotation"
    ann_dir.mkdir(parents=True)
    (ann_dir / "Data_description.csv").write_text(
        "Pot;Side;Leaf;Genotype;Treatment;Confidence level;;\n"
        "13;G;1;EPO_68;Infected;1;;\n"
        "13;G;2;EPO_68;Infected;1;;\n",
        encoding="latin-1",
    )
    (ann_dir / "SWIR_data.csv").write_text(
        "Table;;;;\n;;;;\n;;Date (dpi) [1];-1;\nPot [2];Genotype [3];Treatment [4];G [5];D [6]\n13;EPO_68;Infected;2;\n",
        encoding="latin-1",
    )
    f1 = tmp_path / "20210311SWIR"
    _write_minimal_envi_swir_group(f1, "13_G", "2021-03-11", true_dc=-4)
    integ = audit_wheat_septoria_integrity(tmp_path, scan_binary_payloads=True, folder_filter=["20210311SWIR"])

    calib = inspect_radiometric_calibration_readiness(tmp_path, groups=integ.groups, probe_bright_strip=True)
    assert calib.overall_status == CalibrationStatus.PARTIALLY_AVAILABLE
    assert calib.can_convert_dn_to_reflectance is False
    assert any(it.status == CalibrationStatus.NOT_FOUND for it in calib.items)
    assert "2021-03-11" in calib.in_scene_bright_strip_detected

    strict = audit_metadata_tables_strict(tmp_path)
    label_audit = assess_experimental_label_support(strict)
    assert label_audit["disease_severity"]["supported"] is False
    assert label_audit["pixel_level_disease_masks"]["supported"] is False

    readiness = assess_multidate_readiness(
        identity_summary={
            "complete_4date_pot_sides": 0,
            "complete_4date_leaf_ids": 0,
            "independently_verified_physical_leaves": 0,
        },
        coord_date_summary={
            "2021-03-11": {"groups_total": 1, "status_counts": {"AMBIGUOUS": 1}},
        },
        calib_report=calib,
    )
    by_code = {it.code: it for it in readiness}
    assert len(by_code) == 7
    assert by_code["D"].readiness == ReadinessLevel.NOT_READY
    assert by_code["F"].readiness == ReadinessLevel.NOT_READY
    assert by_code["G"].readiness == ReadinessLevel.NOT_READY
