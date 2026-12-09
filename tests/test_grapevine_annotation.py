"""
Isolated unit tests for Task 7F manual polygon annotation schema, validation,
template generation, and rasterization (`src/datasets/grapevine_annotation.py`).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.datasets.grapevine_annotation import (
    RASTER_AMBIGUOUS,
    RASTER_LEAF,
    RASTER_NON_LEAF,
    RASTER_UNANNOTATED,
    build_annotation_json_schema,
    create_blank_annotation_template,
    rasterize_annotation_to_region_masks,
    validate_annotation_document,
    validate_annotation_file,
)


def _sample_valid_doc() -> dict:
    doc = create_blank_annotation_template(
        sample_id="Fdga1",
        directory_name="2020-09-10_003",
        region_id="Fdga1_R01",
        row_start=60,
        row_end=170,
        col_start=110,
        col_end=220,
        image_height=512,
        image_width=512,
        notes="Test annotation",
    )
    doc["annotator_id"] = "annotator_01"
    doc["annotation_date"] = "2026-12-09"
    doc["polygons"] = [
        {
            "polygon_id": "poly_leaf_1",
            "category": "leaf",
            # (col, row) coordinates strictly inside cols [110, 220), rows [60, 170)
            "exterior": [[120, 70], [160, 70], [160, 100], [120, 100]],
            "holes": [],
        }
    ]
    return doc


def test_valid_polygon_and_interior_hole():
    """Valid single polygon with a valid nested hole passes cleanly and rasterizes accurately."""
    doc = _sample_valid_doc()
    doc["polygons"][0]["holes"] = [[[135, 80], [145, 80], [145, 90], [135, 90]]]

    res = validate_annotation_document(doc)
    assert res.is_valid, res.error_messages()
    assert res.polygon_count == 1
    assert res.category_counts == {"leaf": 1, "non_leaf": 0, "ambiguous": 0}

    rast = rasterize_annotation_to_region_masks(doc, full_cube=False)
    assert rast.leaf_mask.shape == (110, 110)
    # Interior of exterior ring outside hole must be True; center of hole must be False
    assert rast.leaf_mask[15, 15]  # row 75 (15 local), col 125 (15 local)
    assert not rast.leaf_mask[25, 30]  # row 85 (25 local), col 140 (30 local) inside hole


def test_multiple_polygons_and_ambiguous_separation():
    """Multiple polygons across leaf, non_leaf, and ambiguous categories stay cleanly separated."""
    doc = _sample_valid_doc()
    doc["polygons"].extend(
        [
            {
                "polygon_id": "poly_nonleaf_1",
                "category": "non_leaf",
                "exterior": [[170, 70], [200, 70], [200, 95], [170, 95]],
            },
            {
                "polygon_id": "poly_amb_1",
                "category": "ambiguous",
                "exterior": [[125, 110], [155, 110], [155, 130], [125, 130]],
            },
        ]
    )

    res = validate_annotation_document(doc)
    assert res.is_valid, res.error_messages()
    assert res.polygon_count == 3
    assert res.category_counts == {"leaf": 1, "non_leaf": 1, "ambiguous": 1}

    rast = rasterize_annotation_to_region_masks(doc, full_cube=False)
    # Ambiguous pixels remain strictly separate from leaf & non_leaf
    assert rast.ambiguous_mask[60, 30]  # row 120 (60 local), col 140 (30 local)
    assert not rast.leaf_mask[60, 30]
    assert not rast.non_leaf_mask[60, 30]
    assert rast.label_map[60, 30] == RASTER_AMBIGUOUS
    assert rast.label_map[22, 75] == RASTER_NON_LEAF  # row 82, col 185
    assert rast.label_map[22, 30] == RASTER_LEAF  # row 82, col 140
    assert rast.label_map[0, 0] == RASTER_UNANNOTATED


def test_ambiguous_polygon_alone_is_valid_and_distinct():
    """An annotation containing only ambiguous polygons passes without forcing leaf/non_leaf."""
    doc = _sample_valid_doc()
    doc["polygons"] = [
        {
            "polygon_id": "amb_only",
            "category": "ambiguous",
            "exterior": [[130, 80], [150, 80], [140, 95]],
        }
    ]
    res = validate_annotation_document(doc)
    assert res.is_valid
    rast = rasterize_annotation_to_region_masks(doc, full_cube=False)
    assert np.any(rast.ambiguous_mask)
    assert not np.any(rast.leaf_mask)
    assert not np.any(rast.non_leaf_mask)


def test_invalid_category_rejected():
    """Biological/disease labels or arbitrary strings must fail category validation."""
    doc = _sample_valid_doc()
    doc["polygons"][0]["category"] = "flavescence_doree"
    res = validate_annotation_document(doc)
    assert not res.is_valid
    assert any(e.code == "INVALID_CATEGORY" and e.polygon_id == "poly_leaf_1" for e in res.errors)


def test_missing_or_invalid_metadata_and_forbidden_geo_rejected():
    """Missing metadata, invalid date, sample mismatch, and geographic keys must fail."""
    doc_no_ann = _sample_valid_doc()
    doc_no_ann["annotator_id"] = ""
    res1 = validate_annotation_document(doc_no_ann)
    assert not res1.is_valid
    assert any(e.code == "MISSING_ANNOTATOR_ID" for e in res1.errors)

    doc_bad_date = _sample_valid_doc()
    doc_bad_date["annotation_date"] = "09-12-2026"
    res2 = validate_annotation_document(doc_bad_date)
    assert not res2.is_valid
    assert any(e.code == "INVALID_ANNOTATION_DATE" for e in res2.errors)

    doc_missing_key = _sample_valid_doc()
    del doc_missing_key["coordinate_system"]
    res3 = validate_annotation_document(doc_missing_key)
    assert not res3.is_valid
    assert any(e.code == "MISSING_REQUIRED_FIELD" and e.field_name == "coordinate_system" for e in res3.errors)

    doc_geo = _sample_valid_doc()
    doc_geo["crs"] = "EPSG:4326"
    res4 = validate_annotation_document(doc_geo)
    assert not res4.is_valid
    assert any(e.code == "FORBIDDEN_GEOGRAPHIC_FIELD" for e in res4.errors)


def test_out_of_bounds_coordinates_rejected():
    """Coordinates outside image dimensions or region_bounds must fail explicitly."""
    doc_img_oob = _sample_valid_doc()
    doc_img_oob["polygons"][0]["exterior"] = [[512, 70], [160, 70], [160, 100]]
    res1 = validate_annotation_document(doc_img_oob)
    assert not res1.is_valid
    assert any(e.code == "COORDINATE_OUT_OF_IMAGE_BOUNDS" for e in res1.errors)

    doc_reg_oob = _sample_valid_doc()
    doc_reg_oob["polygons"][0]["exterior"] = [[109, 70], [160, 70], [160, 100]]
    res2 = validate_annotation_document(doc_reg_oob)
    assert not res2.is_valid
    assert any(e.code == "COORDINATE_OUT_OF_REGION_BOUNDS" for e in res2.errors)


def test_invalid_polygon_structure_non_finite_self_intersecting_and_outside_hole():
    """Bowtie self-intersection, collinear zero-area, non-finite coords, and external hole fail."""
    doc_bowtie = _sample_valid_doc()
    doc_bowtie["polygons"][0]["exterior"] = [[120, 70], [160, 100], [160, 70], [120, 100]]
    res1 = validate_annotation_document(doc_bowtie)
    assert not res1.is_valid
    assert any(e.code == "SELF_INTERSECTING_RING" for e in res1.errors)

    doc_collinear = _sample_valid_doc()
    doc_collinear["polygons"][0]["exterior"] = [[120, 70], [140, 70], [160, 70]]
    res2 = validate_annotation_document(doc_collinear)
    assert not res2.is_valid
    assert any(e.code == "DEGENERATE_ZERO_AREA_POLYGON" for e in res2.errors)

    doc_nan = _sample_valid_doc()
    doc_nan["polygons"][0]["exterior"][0] = [math.nan, 70]
    res3 = validate_annotation_document(doc_nan)
    assert not res3.is_valid
    assert any(e.code == "NON_FINITE_COORDINATE" for e in res3.errors)

    doc_hole_out = _sample_valid_doc()
    doc_hole_out["polygons"][0]["holes"] = [[[180, 120], [195, 120], [195, 135], [180, 135]]]
    res4 = validate_annotation_document(doc_hole_out)
    assert not res4.is_valid
    assert any(e.code == "HOLE_OUTSIDE_EXTERIOR" for e in res4.errors)


def test_duplicate_and_insufficient_vertices_rejected():
    """Fewer than 3 distinct vertices or consecutive duplicates must fail explicitly."""
    doc_two = _sample_valid_doc()
    doc_two["polygons"][0]["exterior"] = [[120, 70], [160, 70]]
    res1 = validate_annotation_document(doc_two)
    assert not res1.is_valid
    assert any(e.code == "INSUFFICIENT_DISTINCT_VERTICES" for e in res1.errors)

    doc_dup3 = _sample_valid_doc()
    doc_dup3["polygons"][0]["exterior"] = [[120, 70], [120, 70], [160, 70]]
    res2 = validate_annotation_document(doc_dup3)
    assert not res2.is_valid
    assert any(e.code == "INSUFFICIENT_DISTINCT_VERTICES" for e in res2.errors)

    doc_adj_dup = _sample_valid_doc()
    doc_adj_dup["polygons"][0]["exterior"] = [[120, 70], [120, 70], [160, 70], [160, 100]]
    res3 = validate_annotation_document(doc_adj_dup)
    assert not res3.is_valid
    assert any(e.code == "DUPLICATE_ADJACENT_VERTEX" for e in res3.errors)


def test_empty_annotation_rejected_and_source_file_never_mutated(tmp_path: Path):
    """Empty polygon collections fail strict validation; file validation never alters file bytes."""
    tpl = create_blank_annotation_template(
        sample_id="Okga1",
        directory_name="2020-09-10_013",
        region_id="Okga1_R01",
        row_start=80,
        row_end=190,
        col_start=200,
        col_end=310,
    )
    # Valid only as explicit empty template, strictly rejected as completed annotation
    assert validate_annotation_document(tpl, allow_empty_template=True).is_valid
    strict_res = validate_annotation_document(tpl, allow_empty_template=False)
    assert not strict_res.is_valid
    assert any(e.code == "EMPTY_POLYGONS" for e in strict_res.errors)

    bad_path = tmp_path / "empty_ann.json"
    bad_bytes = json.dumps(tpl, indent=2).encode("utf-8")
    bad_path.write_bytes(bad_bytes)
    file_res = validate_annotation_file(bad_path)
    assert not file_res.is_valid
    assert bad_path.read_bytes() == bad_bytes  # Never repaired or mutated


def test_column_row_orientation_and_rasterization_dimensions():
    """Verify explicit (column, row) mapping and exact region vs 512x512 raster shapes."""
    doc = create_blank_annotation_template(
        sample_id="Noga1",
        directory_name="2020-09-10_018",
        region_id="Noga1_R01",
        row_start=80,
        row_end=190,
        col_start=190,
        col_end=300,
        image_height=512,
        image_width=512,
    )
    doc["annotator_id"] = "annotator_02"
    doc["annotation_date"] = "2026-12-09"
    # Wide horizontal strip: cols [200..280] (width 80), rows [100..115] (height 15)
    doc["polygons"] = [
        {
            "polygon_id": "horiz_strip",
            "category": "leaf",
            "exterior": [[200, 100], [280, 100], [280, 115], [200, 115]],
        }
    ]
    doc_before = copy.deepcopy(doc)
    assert validate_annotation_document(doc).is_valid

    reg_rast = rasterize_annotation_to_region_masks(doc, full_cube=False)
    assert reg_rast.leaf_mask.shape == (110, 110)
    # Local rows ~20..35, cols ~10..90: check center [27, 50] is True, transposed [50, 27] is False
    assert reg_rast.leaf_mask[27, 50]
    assert not reg_rast.leaf_mask[50, 27]

    full_rast = rasterize_annotation_to_region_masks(doc, full_cube=True)
    assert full_rast.leaf_mask.shape == (512, 512)
    assert full_rast.leaf_mask[107, 240]  # original row 107, col 240
    assert not full_rast.leaf_mask[240, 107]  # transposed pixel must stay False
    assert doc == doc_before  # Input dictionary untouched

    schema = build_annotation_json_schema()
    assert schema["properties"]["coordinate_system"]["properties"]["order"]["const"] == "column_row"


def test_duplicate_polygon_id_rejected():
    """Duplicate polygon_id values within one document must fail explicitly."""
    doc = _sample_valid_doc()
    doc["polygons"].append(
        {
            "polygon_id": "poly_leaf_1",
            "category": "leaf",
            "exterior": [[170, 70], [200, 70], [200, 100], [170, 100]],
        }
    )
    res = validate_annotation_document(doc)
    assert not res.is_valid
    assert any(e.code == "DUPLICATE_POLYGON_ID" and e.polygon_id == "poly_leaf_1" for e in res.errors)


def test_concave_polygon_hole_validation_and_disjoint_holes():
    """Validate concave exteriors, concave C-bay crossing regression, hole contacts, overlaps, and self-intersections."""
    # Concave C-shaped polygon in cols [115, 210), rows [65, 160)
    c_exterior = [
        [115, 65],
        [210, 65],
        [210, 95],
        [145, 95],
        [145, 130],
        [210, 130],
        [210, 160],
        [115, 160],
    ]

    # 1. Valid hole inside the vertical spine of the concave C-polygon
    doc_concave_ok = _sample_valid_doc()
    doc_concave_ok["polygons"][0]["exterior"] = c_exterior
    doc_concave_ok["polygons"][0]["holes"] = [[[120, 75], [135, 75], [135, 150], [120, 150]]]
    res_ok = validate_annotation_document(doc_concave_ok)
    assert res_ok.is_valid, res_ok.error_messages()
    rast_ok = rasterize_annotation_to_region_masks(doc_concave_ok, full_cube=False)
    assert not rast_ok.leaf_mask[50, 18]  # row 110 (50 local), col 128 (18 local) inside hole

    # 1b. Hole wholly inside the open bay of concave C-shape (outside exterior)
    doc_bay_out = _sample_valid_doc()
    doc_bay_out["polygons"][0]["exterior"] = c_exterior
    doc_bay_out["polygons"][0]["holes"] = [[[160, 100], [195, 100], [195, 125], [160, 125]]]
    res_bay_out = validate_annotation_document(doc_bay_out)
    assert not res_bay_out.is_valid
    assert any(e.code == "HOLE_OUTSIDE_EXTERIOR" for e in res_bay_out.errors)

    # 2. Regression: concave C-shaped bay-crossing hole (all 4 vertices inside arms, edges cross bay!)
    doc_bay = _sample_valid_doc()
    doc_bay["polygons"][0]["exterior"] = c_exterior
    doc_bay["polygons"][0]["holes"] = [[[180, 75], [200, 75], [200, 150], [180, 150]]]
    res_bay = validate_annotation_document(doc_bay)
    assert not res_bay.is_valid
    assert any(e.code == "HOLE_CROSSES_OR_TOUCHES_EXTERIOR" for e in res_bay.errors)

    # 3. Hole crossing exterior boundary
    doc_cross = _sample_valid_doc()
    doc_cross["polygons"][0]["exterior"] = [[120, 70], [180, 70], [180, 120], [120, 120]]
    doc_cross["polygons"][0]["holes"] = [[[140, 80], [190, 80], [190, 100], [140, 100]]]
    res_cross = validate_annotation_document(doc_cross)
    assert not res_cross.is_valid
    assert any(e.code == "HOLE_CROSSES_OR_TOUCHES_EXTERIOR" for e in res_cross.errors)

    # 4. Hole touching exterior boundary
    doc_touch = _sample_valid_doc()
    doc_touch["polygons"][0]["exterior"] = [[120, 70], [180, 70], [180, 120], [120, 120]]
    doc_touch["polygons"][0]["holes"] = [[[120, 80], [140, 80], [140, 100], [120, 100]]]
    res_touch = validate_annotation_document(doc_touch)
    assert not res_touch.is_valid
    assert any(
        e.code in ("HOLE_CROSSES_OR_TOUCHES_EXTERIOR", "HOLE_OUTSIDE_EXTERIOR") for e in res_touch.errors
    )

    # 5. Two disjoint valid holes -> allowed and both masked out
    doc_two_ok = _sample_valid_doc()
    doc_two_ok["polygons"][0]["exterior"] = [[120, 70], [200, 70], [200, 150], [120, 150]]
    doc_two_ok["polygons"][0]["holes"] = [
        [[130, 80], [150, 80], [150, 100], [130, 100]],
        [[165, 115], [185, 115], [185, 135], [165, 135]],
    ]
    res_two_ok = validate_annotation_document(doc_two_ok)
    assert res_two_ok.is_valid, res_two_ok.error_messages()
    rast_two = rasterize_annotation_to_region_masks(doc_two_ok, full_cube=False)
    assert not rast_two.leaf_mask[30, 30]  # row 90, col 140 inside hole 0
    assert not rast_two.leaf_mask[65, 65]  # row 125, col 175 inside hole 1

    # 6. Two overlapping holes -> rejected
    doc_hole_ov = _sample_valid_doc()
    doc_hole_ov["polygons"][0]["exterior"] = [[120, 70], [200, 70], [200, 150], [120, 150]]
    doc_hole_ov["polygons"][0]["holes"] = [
        [[130, 80], [165, 80], [165, 110], [130, 110]],
        [[155, 95], [185, 95], [185, 125], [155, 125]],
    ]
    res_hole_ov = validate_annotation_document(doc_hole_ov)
    assert not res_hole_ov.is_valid
    assert any(e.code == "OVERLAPPING_OR_NESTED_HOLES" for e in res_hole_ov.errors)

    # 7. Nested hole -> rejected
    doc_hole_nest = _sample_valid_doc()
    doc_hole_nest["polygons"][0]["exterior"] = [[120, 70], [200, 70], [200, 150], [120, 150]]
    doc_hole_nest["polygons"][0]["holes"] = [
        [[130, 80], [185, 80], [185, 135], [130, 135]],
        [[145, 95], [165, 95], [165, 115], [145, 115]],
    ]
    res_hole_nest = validate_annotation_document(doc_hole_nest)
    assert not res_hole_nest.is_valid
    assert any(e.code == "OVERLAPPING_OR_NESTED_HOLES" for e in res_hole_nest.errors)

    # 8. Self-intersecting hole -> rejected
    doc_hole_bowtie = _sample_valid_doc()
    doc_hole_bowtie["polygons"][0]["exterior"] = [[120, 70], [200, 70], [200, 150], [120, 150]]
    doc_hole_bowtie["polygons"][0]["holes"] = [[[135, 85], [165, 115], [165, 85], [135, 115]]]
    res_hole_bowtie = validate_annotation_document(doc_hole_bowtie)
    assert not res_hole_bowtie.is_valid
    assert any(e.code == "SELF_INTERSECTING_RING" and e.field_name == "holes[0]" for e in res_hole_bowtie.errors)


def test_same_category_overlaps_allowed_and_different_category_overlaps_rejected():
    """Same-category overlaps union cleanly; different-category overlaps fail; adjacent boundaries partition cleanly."""
    # 1. Two overlapping leaf polygons -> allowed & unioned
    doc_leaf2 = _sample_valid_doc()
    doc_leaf2["polygons"] = [
        {
            "polygon_id": "leaf_a",
            "category": "leaf",
            "exterior": [[120, 70], [160, 70], [160, 110], [120, 110]],
        },
        {
            "polygon_id": "leaf_b",
            "category": "leaf",
            "exterior": [[140, 90], [180, 90], [180, 130], [140, 130]],
        },
    ]
    assert validate_annotation_document(doc_leaf2).is_valid
    rast_leaf2 = rasterize_annotation_to_region_masks(doc_leaf2, full_cube=False)
    assert rast_leaf2.leaf_mask[35, 35]  # row 95, col 145 inside overlap
    assert rast_leaf2.leaf_mask[55, 55]  # row 115, col 165 only in leaf_b
    assert rast_leaf2.overlapping_category_pixels == 0

    # 2. Two overlapping non_leaf polygons -> allowed & unioned
    doc_nl2 = _sample_valid_doc()
    doc_nl2["polygons"] = [
        {
            "polygon_id": "nl_a",
            "category": "non_leaf",
            "exterior": [[120, 70], [160, 70], [160, 110], [120, 110]],
        },
        {
            "polygon_id": "nl_b",
            "category": "non_leaf",
            "exterior": [[150, 70], [190, 70], [190, 110], [150, 110]],
        },
    ]
    assert validate_annotation_document(doc_nl2).is_valid
    rast_nl2 = rasterize_annotation_to_region_masks(doc_nl2, full_cube=False)
    assert np.count_nonzero(rast_nl2.non_leaf_mask) == 70 * 40
    assert rast_nl2.overlapping_category_pixels == 0

    # 3-6. Different-category overlaps must fail explicitly (leaf+non_leaf, leaf+ambiguous, non_leaf+ambiguous, 3-way)
    for cat_a, cat_b in [("leaf", "non_leaf"), ("leaf", "ambiguous"), ("non_leaf", "ambiguous")]:
        doc_c = _sample_valid_doc()
        doc_c["polygons"] = [
            {
                "polygon_id": f"poly_{cat_a}",
                "category": cat_a,
                "exterior": [[120, 70], [170, 70], [170, 110], [120, 110]],
            },
            {
                "polygon_id": f"poly_{cat_b}",
                "category": cat_b,
                "exterior": [[150, 90], [200, 90], [200, 130], [150, 130]],
            },
        ]
        res_c = validate_annotation_document(doc_c)
        assert not res_c.is_valid
        assert any(
            e.code == "CONFLICTING_CATEGORY_OVERLAP"
            and e.region_id == "Fdga1_R01"
            and f"poly_{cat_a}" in (e.polygon_id or "")
            and f"poly_{cat_b}" in (e.polygon_id or "")
            for e in res_c.errors
        )
        with pytest.raises(ValueError, match="CONFLICTING_CATEGORY_OVERLAP"):
            rasterize_annotation_to_region_masks(doc_c)

    # Diagonal-chord triangle overlap inside square (shared vertices, no proper crossings)
    doc_diag = _sample_valid_doc()
    doc_diag["polygons"] = [
        {
            "polygon_id": "sq_leaf",
            "category": "leaf",
            "exterior": [[120, 70], [160, 70], [160, 110], [120, 110]],
        },
        {
            "polygon_id": "tri_amb",
            "category": "ambiguous",
            "exterior": [[120, 70], [160, 70], [160, 110]],
        },
    ]
    res_diag = validate_annotation_document(doc_diag)
    assert not res_diag.is_valid
    assert any(e.code == "CONFLICTING_CATEGORY_OVERLAP" for e in res_diag.errors)

    # Three-category overlap
    doc_3way = _sample_valid_doc()
    doc_3way["polygons"] = [
        {"polygon_id": "p_leaf", "category": "leaf", "exterior": [[120, 70], [170, 70], [170, 120], [120, 120]]},
        {"polygon_id": "p_nl", "category": "non_leaf", "exterior": [[130, 80], [180, 80], [180, 130], [130, 130]]},
        {"polygon_id": "p_amb", "category": "ambiguous", "exterior": [[140, 90], [190, 90], [190, 140], [140, 140]]},
    ]
    res_3way = validate_annotation_document(doc_3way)
    assert not res_3way.is_valid
    overlap_errs = [e for e in res_3way.errors if e.code == "CONFLICTING_CATEGORY_OVERLAP"]
    assert len(overlap_errs) == 3

    # 7. Adjacent polygons sharing an axis-aligned AND diagonal boundary without sharing interior -> valid & zero overlap
    doc_adj = _sample_valid_doc()
    doc_adj["polygons"] = [
        {
            "polygon_id": "left_leaf",
            "category": "leaf",
            "exterior": [[120, 70], [150, 70], [150, 110], [120, 110]],
        },
        {
            "polygon_id": "right_non_leaf",
            "category": "non_leaf",
            "exterior": [[150, 70], [180, 70], [180, 110], [150, 110]],
        },
        {
            "polygon_id": "tri_top",
            "category": "leaf",
            "exterior": [[120, 120], [160, 120], [120, 160]],
        },
        {
            "polygon_id": "tri_bot",
            "category": "ambiguous",
            "exterior": [[160, 120], [160, 160], [120, 160]],
        },
    ]
    res_adj = validate_annotation_document(doc_adj)
    assert res_adj.is_valid, res_adj.error_messages()
    rast_adj = rasterize_annotation_to_region_masks(doc_adj, full_cube=False)
    assert rast_adj.overlapping_category_pixels == 0
    assert np.count_nonzero(rast_adj.leaf_mask & rast_adj.non_leaf_mask) == 0
    assert np.count_nonzero(rast_adj.leaf_mask & rast_adj.ambiguous_mask) == 0

    # 8. Different-category non_leaf polygon sitting strictly inside a leaf polygon's hole -> allowed
    doc_in_hole = _sample_valid_doc()
    doc_in_hole["polygons"] = [
        {
            "polygon_id": "outer_leaf",
            "category": "leaf",
            "exterior": [[120, 70], [200, 70], [200, 150], [120, 150]],
            "holes": [[[135, 85], [185, 85], [185, 135], [135, 135]]],
        },
        {
            "polygon_id": "inner_hole_non_leaf",
            "category": "non_leaf",
            "exterior": [[145, 95], [175, 95], [175, 125], [145, 125]],
        },
    ]
    res_in_hole = validate_annotation_document(doc_in_hole)
    assert res_in_hole.is_valid, res_in_hole.error_messages()
    rast_in_hole = rasterize_annotation_to_region_masks(doc_in_hole, full_cube=False)
    assert rast_in_hole.overlapping_category_pixels == 0
    assert rast_in_hole.non_leaf_mask[45, 45]  # row 105, col 155 inside hole non_leaf
    assert not rast_in_hole.leaf_mask[45, 45]


def test_json_schema_parity_rejects_unexpected_keys_at_all_levels():
    """Python validator must reject additionalProperties at root, nested metadata, polygon, and ring levels."""
    # Top-level unexpected key
    doc_root = _sample_valid_doc()
    doc_root["custom_tag"] = "unexpected"
    r1 = validate_annotation_document(doc_root)
    assert not r1.is_valid
    assert any(e.code == "UNEXPECTED_FIELD" and e.field_name == "custom_tag" for e in r1.errors)

    # image_dimensions unexpected key
    doc_dim = _sample_valid_doc()
    doc_dim["image_dimensions"]["bands"] = 204
    r2 = validate_annotation_document(doc_dim)
    assert not r2.is_valid
    assert any(e.code == "UNEXPECTED_FIELD" and e.field_name == "image_dimensions.bands" for e in r2.errors)

    # region_bounds unexpected key
    doc_rb = _sample_valid_doc()
    doc_rb["region_bounds"]["stride"] = 1
    r3 = validate_annotation_document(doc_rb)
    assert not r3.is_valid
    assert any(e.code == "UNEXPECTED_FIELD" and e.field_name == "region_bounds.stride" for e in r3.errors)

    # coordinate_system unexpected key
    doc_cs = _sample_valid_doc()
    doc_cs["coordinate_system"]["handedness"] = "right"
    r4 = validate_annotation_document(doc_cs)
    assert not r4.is_valid
    assert any(e.code == "UNEXPECTED_FIELD" and e.field_name == "coordinate_system.handedness" for e in r4.errors)

    # polygon unexpected key
    doc_poly = _sample_valid_doc()
    doc_poly["polygons"][0]["confidence"] = 0.99
    r5 = validate_annotation_document(doc_poly)
    assert not r5.is_valid
    assert any(e.code == "UNEXPECTED_FIELD" and e.field_name == "polygons[0].confidence" for e in r5.errors)

    # ring/hole-level object with unexpected key instead of [col, row] array
    doc_ring_obj = _sample_valid_doc()
    doc_ring_obj["polygons"][0]["exterior"] = {"points": [[120, 70], [160, 70], [160, 100]], "extra": True}
    r6 = validate_annotation_document(doc_ring_obj)
    assert not r6.is_valid
    assert any(e.code == "INVALID_RING_TYPE" and e.field_name == "exterior" for e in r6.errors)

    doc_hole_obj = _sample_valid_doc()
    doc_hole_obj["polygons"][0]["holes"] = [{"ring": [[135, 80], [145, 80], [145, 90]]}]
    r7 = validate_annotation_document(doc_hole_obj)
    assert not r7.is_valid
    assert any(e.code == "INVALID_RING_TYPE" and e.field_name == "holes[0]" for e in r7.errors)

    # Blank template with unexpected key still rejected in empty-template mode
    tpl_bad = create_blank_annotation_template(
        sample_id="Okga1",
        directory_name="2020-09-10_013",
        region_id="Okga1_R01",
        row_start=80,
        row_end=190,
        col_start=200,
        col_end=310,
    )
    tpl_bad["extra_tpl_key"] = 123
    r8 = validate_annotation_document(tpl_bad, allow_empty_template=True)
    assert not r8.is_valid
    assert any(e.code == "UNEXPECTED_FIELD" and e.field_name == "extra_tpl_key" for e in r8.errors)


def test_last_row_last_column_and_full_region_partitioning():
    """Region envelope [col_start-0.5, col_end-0.5] x [row_start-0.5, row_end-0.5] covers first & last pixels."""
    # 1. Last column inclusion (col 219 = local index 109) & Last row inclusion (row 169 = local index 109)
    doc_full = _sample_valid_doc()  # bounds rows [60, 170), cols [110, 220) -> 110x110
    doc_full["polygons"] = [
        {
            "polygon_id": "full_region",
            "category": "leaf",
            "exterior": [[109.5, 59.5], [219.5, 59.5], [219.5, 169.5], [109.5, 169.5]],
        }
    ]
    res_full = validate_annotation_document(doc_full)
    assert res_full.is_valid, res_full.error_messages()
    rast_full = rasterize_annotation_to_region_masks(doc_full, full_cube=False)
    assert rast_full.leaf_mask.shape == (110, 110)
    assert np.count_nonzero(rast_full.leaf_mask) == 110 * 110
    assert rast_full.leaf_mask[0, 0]
    assert rast_full.leaf_mask[-1, -1]  # last row (169) and last column (219)
    assert np.all(rast_full.leaf_mask[:, -1])
    assert np.all(rast_full.leaf_mask[-1, :])

    # 2. Full-cube edge pixels (0, 0) and (511, 511) cleanly reachable while [-0.6, 512] stay OOB
    doc_cube = _sample_valid_doc()
    doc_cube["region_bounds"] = {"row_start": 0, "row_end": 512, "col_start": 0, "col_end": 512}
    doc_cube["polygons"] = [
        {
            "polygon_id": "corner_tl",
            "category": "non_leaf",
            "exterior": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        },
        {
            "polygon_id": "corner_br",
            "category": "leaf",
            "exterior": [[510.5, 510.5], [511.5, 510.5], [511.5, 511.5], [510.5, 511.5]],
        },
    ]
    assert validate_annotation_document(doc_cube).is_valid
    rast_cube = rasterize_annotation_to_region_masks(doc_cube, full_cube=True)
    assert rast_cube.non_leaf_mask[0, 0]
    assert np.count_nonzero(rast_cube.non_leaf_mask) == 1
    assert rast_cube.leaf_mask[511, 511]
    assert np.count_nonzero(rast_cube.leaf_mask) == 1

    # Exceeding [-0.5, 511.5] must still fail OOB
    doc_oob = copy.deepcopy(doc_cube)
    doc_oob["polygons"][0]["exterior"][0] = [-0.6, 0.0]
    assert any(e.code == "COORDINATE_OUT_OF_IMAGE_BOUNDS" for e in validate_annotation_document(doc_oob).errors)

    # 3. Adjacent polygons sharing outer and diagonal boundaries tile all 12,100 region pixels with zero overlap
    doc_tile = _sample_valid_doc()
    doc_tile["polygons"] = [
        {
            "polygon_id": "tile_left",
            "category": "leaf",
            "exterior": [[109.5, 59.5], [164.5, 59.5], [164.5, 169.5], [109.5, 169.5]],
        },
        {
            "polygon_id": "tile_right_top",
            "category": "non_leaf",
            "exterior": [[164.5, 59.5], [219.5, 59.5], [164.5, 169.5]],
        },
        {
            "polygon_id": "tile_right_bot",
            "category": "ambiguous",
            "exterior": [[219.5, 59.5], [219.5, 169.5], [164.5, 169.5]],
        },
    ]
    assert validate_annotation_document(doc_tile).is_valid
    rast_tile = rasterize_annotation_to_region_masks(doc_tile, full_cube=False)
    assert rast_tile.overlapping_category_pixels == 0
    assert np.count_nonzero(~rast_tile.unannotated_mask) == 110 * 110
    assert rast_tile.ambiguous_mask[-1, -1]
    assert rast_tile.non_leaf_mask[0, -1] or rast_tile.ambiguous_mask[0, -1]


def test_pixel_center_convention_and_zero_pixel_polygon_rejection():
    """Verify pixel-center sampling semantics and explicit rejection of thin/sub-pixel zero-pixel masks."""
    # Pixel-center convention: box [120.5, 121.5] x [70.5, 71.5] spans cell centered at (col=121, row=71)
    doc_ctr = _sample_valid_doc()
    doc_ctr["polygons"] = [
        {
            "polygon_id": "single_center_cell",
            "category": "leaf",
            "exterior": [[120.5, 70.5], [121.5, 70.5], [121.5, 71.5], [120.5, 71.5]],
        }
    ]
    assert validate_annotation_document(doc_ctr).is_valid
    rast_ctr = rasterize_annotation_to_region_masks(doc_ctr, full_cube=False)
    assert np.array_equal(np.argwhere(rast_ctr.leaf_mask), np.array([[11, 11]]))  # row 71 - 60, col 121 - 110

    # Thin diagonal sliver (area > 1e-6) missing pixel centers -> rejected explicitly (no silent 0-pixel mask)
    doc_thin = _sample_valid_doc()
    doc_thin["polygons"] = [
        {
            "polygon_id": "thin_diagonal_sliver",
            "category": "leaf",
            "exterior": [[120.1, 70.0], [120.4, 70.0], [200.4, 150.0], [200.1, 150.0]],
        }
    ]
    res_thin = validate_annotation_document(doc_thin)
    assert not res_thin.is_valid
    assert any(
        e.code == "EMPTY_RASTERIZED_POLYGON" and e.polygon_id == "thin_diagonal_sliver"
        for e in res_thin.errors
    )
    with pytest.raises(ValueError, match="EMPTY_RASTERIZED_POLYGON"):
        rasterize_annotation_to_region_masks(doc_thin)

    # Sub-pixel triangle inside single pixel gap -> rejected explicitly
    doc_subpx = _sample_valid_doc()
    doc_subpx["polygons"] = [
        {
            "polygon_id": "subpixel_tri",
            "category": "non_leaf",
            "exterior": [[120.1, 70.1], [120.9, 70.1], [120.5, 70.9]],
        }
    ]
    res_subpx = validate_annotation_document(doc_subpx)
    assert not res_subpx.is_valid
    assert any(e.code == "EMPTY_RASTERIZED_POLYGON" for e in res_subpx.errors)

    # Polygon whose hole consumes every pixel center -> rejected explicitly
    doc_eaten = _sample_valid_doc()
    doc_eaten["polygons"] = [
        {
            "polygon_id": "hole_eaten",
            "category": "leaf",
            "exterior": [[120.1, 70.1], [121.9, 70.1], [121.9, 71.9], [120.1, 71.9]],
            "holes": [[[120.5, 70.5], [121.5, 70.5], [121.5, 71.5], [120.5, 71.5]]],
        }
    ]
    res_eaten = validate_annotation_document(doc_eaten)
    assert not res_eaten.is_valid
    assert any(e.code == "EMPTY_RASTERIZED_POLYGON" for e in res_eaten.errors)


def test_schema_parity_for_padded_dates_and_blank_template_types():
    """Whitespace-padded annotation_date and non-string blank-template metadata types must be rejected."""
    doc_padded_date = _sample_valid_doc()
    doc_padded_date["annotation_date"] = " 2026-12-09 "
    res_pad = validate_annotation_document(doc_padded_date)
    assert not res_pad.is_valid
    assert any(e.code == "INVALID_ANNOTATION_DATE" for e in res_pad.errors)

    tpl_bad_ann = create_blank_annotation_template(
        sample_id="Okga1",
        directory_name="2020-09-10_013",
        region_id="Okga1_R01",
        row_start=80,
        row_end=190,
        col_start=200,
        col_end=310,
    )
    tpl_bad_ann["annotator_id"] = 999
    res_ann = validate_annotation_document(tpl_bad_ann, allow_empty_template=True)
    assert not res_ann.is_valid
    assert any(e.code == "MISSING_ANNOTATOR_ID" and e.field_name == "annotator_id" for e in res_ann.errors)

    tpl_bad_date_type = create_blank_annotation_template(
        sample_id="Okga1",
        directory_name="2020-09-10_013",
        region_id="Okga1_R01",
        row_start=80,
        row_end=190,
        col_start=200,
        col_end=310,
    )
    tpl_bad_date_type["annotation_date"] = False
    res_dt = validate_annotation_document(tpl_bad_date_type, allow_empty_template=True)
    assert not res_dt.is_valid
    assert any(e.code == "INVALID_ANNOTATION_DATE" and e.field_name == "annotation_date" for e in res_dt.errors)


