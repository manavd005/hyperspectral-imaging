"""
Task 6.2 Tests: Independent Registration Validation, Ambiguity / Insufficient
Landmark Rejection, Leaf-Level Extraction Readiness, Status Integrity, and
Leaf-vs-Pixel Label Separation.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.datasets import (
    CoordinateTransformConfig,
    CoordinateTransformMode,
    LabelGranularity,
    VerificationStatus,
    assess_group_leaf_extraction_readiness,
    create_swir_transform_config,
    create_vnir_transform_config,
    create_wheat_septoria_candidate_schema,
    evaluate_independent_group_registration,
    map_group_leaf_coordinates,
    parse_leaf_coordinate_csv,
)
from src.datasets.wheat_septoria_coordinates import apply_coordinate_transform


def _make_synthetic_sloped_group(
    tmp_path: Path,
    sensor: str = "VNIR",
    true_dc: int = 12,
    slopes: tuple = (0.18, 0.15, 0.10),
    flat: bool = False,
):
    """Build synthetic gray cube + 2 or 3 non-overlapping leaf CSVs with known geometry."""
    if sensor == "VNIR":
        h, w, ann_w = 160, 120, 80
        cfg = CoordinateTransformConfig(
            sensor="VNIR",
            native_height=h,
            native_width=w,
            expected_annotation_width=ann_w,
            row_offset=-1,
            horizontal_flip=False,
            mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
            dc_range=(8, 16),
            trim_margin_x_px=5,
            erode_margin_y_px=2,
            min_fit_landmarks=40,
            min_val_landmarks=40,
            min_fit_ambiguity_delta_px=0.08,
            min_val_y_std_px=2.0,
            max_val_rmse_px=1.25,
            max_val_max_error_px=4.0,
            max_fit_val_dc_gap_px=6,
            ambiguity_shift_margin_px=4,
            min_extracted_pixels=100,
            require_independent_validation=True,
        )
        base_rows = (16, 66, 114)[: len(slopes)]
        half_thick = 6
    else:
        h, w, ann_w = 90, 70, 56
        cfg = CoordinateTransformConfig(
            sensor="SWIR",
            native_height=h,
            native_width=w,
            expected_annotation_width=ann_w,
            row_offset=-1,
            horizontal_flip=True,
            mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
            dc_range=(-10, -2),
            trim_margin_x_px=4,
            erode_margin_y_px=1,
            min_fit_landmarks=30,
            min_val_landmarks=30,
            min_fit_ambiguity_delta_px=0.05,
            min_val_y_std_px=1.5,
            max_val_rmse_px=1.50,
            max_val_max_error_px=3.5,
            max_fit_val_dc_gap_px=5,
            ambiguity_shift_margin_px=4,
            min_extracted_pixels=50,
            require_independent_validation=True,
        )
        base_rows = (14, 48, 72)[: len(slopes)]
        half_thick = 4

    gray = np.full((h, w), 100.0, dtype=np.float64)
    xs = np.arange(w)
    leaves = []

    for idx, (r_base, slp) in enumerate(zip(base_rows, slopes), start=1):
        eff_slp = 0.0 if flat else slp
        y_curve = (r_base + eff_slp * xs + (0.0 if flat else 3.5 * np.sin(xs / 14.0))).round().astype(int)
        for x in xs:
            yc = int(np.clip(y_curve[x], half_thick + 1, h - half_thick - 2))
            gray[yc - half_thick : yc + half_thick + 1, x] = 3000.0

        rows_txt = []
        for c1 in range(1, ann_w + 1):
            x_nat = (w - c1 + true_dc) if cfg.horizontal_flip else (c1 - 1 + true_dc)
            if 0 <= x_nat < w:
                yc = int(np.clip(y_curve[x_nat], half_thick + 1, h - half_thick - 2))
                for r0b in range(yc - half_thick, yc + half_thick + 1):
                    rows_txt.append(f"{r0b + 1},{c1}")
        csv_p = tmp_path / f"{sensor}_leaf{idx}.csv"
        csv_p.write_text("\n".join(rows_txt), encoding="utf-8")
        parsed = parse_leaf_coordinate_csv(csv_p, expected_max_row=h, expected_max_col=ann_w)
        leaves.append((idx, parsed))

    return cfg, gray, leaves


def test_disjoint_fitting_and_validation_landmarks_vnir_and_swir(tmp_path: Path):
    """Verify fitting & validation landmarks come from disjoint leaves and never exceed PARTIALLY_VERIFIED."""
    cfg_v, gray_v, leaves_v = _make_synthetic_sloped_group(tmp_path, sensor="VNIR", true_dc=12)
    reg_v = evaluate_independent_group_registration(leaves_v, cfg_v, gray_v)

    assert reg_v.has_sufficient_evidence is True
    assert reg_v.verification_status == VerificationStatus.PARTIALLY_VERIFIED
    assert set(reg_v.fitting_leaf_nums).isdisjoint(set(reg_v.validation_leaf_nums))
    assert reg_v.fitting_landmark_type == "broadband_otsu_centerline"
    assert reg_v.validation_landmark_type == "vertical_intensity_gradient_edges"
    assert reg_v.fitting_landmark_count >= cfg_v.min_fit_landmarks
    assert reg_v.validation_landmark_count >= cfg_v.min_val_landmarks
    assert abs(reg_v.dc_fit - 12) <= 2
    assert reg_v.val_rmse_px is not None and reg_v.val_rmse_px < 1.25
    assert reg_v.val_max_error_px is not None and reg_v.val_max_error_px <= 4.0

    # SWIR flipped geometry with true_dc=-6
    cfg_s, gray_s, leaves_s = _make_synthetic_sloped_group(tmp_path, sensor="SWIR", true_dc=-6, slopes=(0.24, 0.22))
    reg_s = evaluate_independent_group_registration(leaves_s, cfg_s, gray_s)
    assert reg_s.has_sufficient_evidence is True
    assert reg_s.verification_status == VerificationStatus.PARTIALLY_VERIFIED
    assert set(reg_s.fitting_leaf_nums).isdisjoint(set(reg_s.validation_leaf_nums))
    assert abs(reg_s.dc_fit - (-6)) <= 2


def test_insufficient_landmarks_and_flat_ambiguity_rejection(tmp_path: Path):
    """Single-leaf groups -> INSUFFICIENT_EVIDENCE; flat curves -> AMBIGUOUS."""
    cfg_1, gray_1, leaves_1 = _make_synthetic_sloped_group(tmp_path, sensor="VNIR", true_dc=12, slopes=(0.20,))
    reg_1 = evaluate_independent_group_registration(leaves_1, cfg_1, gray_1)
    assert reg_1.has_sufficient_evidence is False
    assert reg_1.verification_status == VerificationStatus.INSUFFICIENT_EVIDENCE

    cfg_f, gray_f, leaves_f = _make_synthetic_sloped_group(tmp_path, sensor="VNIR", true_dc=12, slopes=(0.0, 0.0, 0.0), flat=True)
    reg_f = evaluate_independent_group_registration(leaves_f, cfg_f, gray_f)
    assert reg_f.has_sufficient_evidence is False
    assert reg_f.verification_status == VerificationStatus.AMBIGUOUS
    assert reg_f.confidence == "LOW_AMBIGUOUS"

    # When mapped via independent validation gate, labelled pixel extraction stays blocked
    mapped = map_group_leaf_coordinates([p for _, p in leaves_f], cfg_f, gray_f)
    assert all(m.pixel_extraction_allowed is False for m in mapped)
    assert all(m.valid_extracted_coords.shape == (0, 2) for m in mapped)


def test_heldout_validation_catches_misaligned_validation_leaf_and_preserves_raw_coords(tmp_path: Path):
    """If held-out leaf sits at wrong row vs cube, QC_FAILED triggers and raw coords remain unchanged."""
    cfg, gray, leaves = _make_synthetic_sloped_group(tmp_path, sensor="VNIR", true_dc=12, slopes=(0.20, 0.16))
    # Shift physical leaf 2 down by 5 pixels inside the search strip (mismatch on held-out validation leaf!)
    l2_csv = leaves[1][1]
    raw_before = l2_csv.original_coords.copy()
    strip_copy = gray[54:96, :].copy()
    gray[54:96, :] = 100.0
    gray[59:96, :] = strip_copy[: 96 - 59, :]

    reg = evaluate_independent_group_registration(leaves, cfg, gray)
    assert reg.has_sufficient_evidence is False
    assert reg.verification_status == VerificationStatus.QC_FAILED
    assert reg.val_rmse_px is not None and reg.val_rmse_px > cfg.max_val_rmse_px
    # Raw original coordinates untouched
    np.testing.assert_array_equal(l2_csv.original_coords, raw_before)


def test_out_of_bounds_rejection_and_never_verified_promotion(tmp_path: Path):
    """Prevent accidental promotion to VERIFIED and reject out-of-bounds mappings."""
    with pytest.raises(ValueError, match="cannot assert VERIFIED"):
        CoordinateTransformConfig(
            sensor="VNIR",
            native_height=1370,
            native_width=1024,
            expected_annotation_width=781,
            verification_status="VERIFIED",  # type: ignore[arg-type]
        )

    csv_p = tmp_path / "oob.csv"
    csv_p.write_text("\n".join(f"{r},{c}" for c in range(1, 30) for r in range(10, 15)), encoding="utf-8")
    parsed = parse_leaf_coordinate_csv(csv_p, expected_max_row=1370, expected_max_col=781)
    oob_cfg = create_vnir_transform_config(
        mode=CoordinateTransformMode.EXPLICIT_FIXED,
        fixed_dc=1010,  # shifts col1=15..29 beyond native_width=1024!
    )
    res = map_group_leaf_coordinates([parsed], oob_cfg)[0]
    assert res.verification_status == VerificationStatus.QC_FAILED
    assert res.qc_passed is False
    assert res.pixel_extraction_allowed is False
    assert res.in_bounds_fraction < 0.85


def test_leaf_extraction_readiness_and_leaf_vs_pixel_label_separation(tmp_path: Path):
    """Verify readiness checks contamination, adjacent leaf gaps, and blocks pixel label export."""
    cfg, gray, leaves = _make_synthetic_sloped_group(tmp_path, sensor="VNIR", true_dc=12)
    reg = evaluate_independent_group_registration(leaves, cfg, gray)
    readiness = assess_group_leaf_extraction_readiness(
        "VNIR", "01_G", leaves, cfg, reg, gray, cube_valid=True
    )
    assert len(readiness) == 3
    for r in readiness:
        assert r.cube_valid is True
        assert r.csv_valid is True
        assert r.transformation_supported is True
        assert r.within_cube_bounds is True
        assert r.adjacent_leaf_min_gap_px is not None and r.adjacent_leaf_min_gap_px >= 5
        assert r.contamination_risk == "LOW"
        assert r.conditional_geometrically_ready is True
        # Policy invariant: never allow labelled-pixel ML export for PARTIALLY_VERIFIED mappings
        assert r.labelled_pixel_export_allowed is False
        assert r.verification_status == VerificationStatus.PARTIALLY_VERIFIED

    # Schema enforces leaf-level vs unmasked pixel-level separation
    schema = create_wheat_septoria_candidate_schema()
    ok_nomask, msg = schema.check_granularity_conversion(LabelGranularity.PIXEL_LEVEL, has_verified_spatial_mask=False)
    assert ok_nomask is False
    assert "verified pixel-level mask" in msg.lower()
