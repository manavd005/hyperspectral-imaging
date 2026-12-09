# TASK 7F-R3 — Independent Geometry and Rasterization Verification

**Project:** HyperCrop Health Intelligence (`Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping`)  
**Repository:** `/Users/mac/Desktop/Hyperspectral imaging` (`main`, `HEAD = 10fe479bee605206544a3e7a58132399d7c5ac0c`)  
**Audit Mode:** Strictly Read-Only Independent Verification (no existing files modified; only this report created)  
**Overall Readiness Assessment:** **`CONDITIONALLY READY FOR HUMAN ANNOTATION`** (all R2 geometry/conflict/doc blockers are fixed and verified; `3` non-blocking semantic/schema edge caveats discovered below should be understood before evaluation scripts rely on edge pixels or schema-only checks)

---

## 1. Files Inspected (Read-Only)

| File | Inspected Scope | Purpose |
| :--- | :--- | :--- |
| [`src/datasets/grapevine_annotation.py`](../../src/datasets/grapevine_annotation.py) | Lines `1–1314` (complete) | Overlap sweep (`_polygons_share_interior`), hole containment, ring validation, schema validator, and rasterizer |
| [`tests/test_grapevine_annotation.py`](../../tests/test_grapevine_annotation.py) | Lines `1–623` (complete) | Baseline (`10`) + R2 remediation (`4`) regression tests |
| [`reports/grapevine_task_7f_annotation_protocol/annotation_schema.json`](annotation_schema.json) | Lines `1–200` (complete) | JSON Schema Draft 2020-12 contract |
| [`reports/grapevine_task_7f_annotation_protocol/TASK_7F_ANNOTATION_PROTOCOL.md`](TASK_7F_ANNOTATION_PROTOCOL.md) | Lines `1–126` (complete) | Protocol wording, boundary convention, and evaluation design |

Independent installed libraries used in memory (no new packages installed): `numpy 2.4.4`, `matplotlib 3.10.9` (`matplotlib.path.Path`), and `jsonschema 4.26.0` (`Draft202012Validator`). `shapely` is not installed.

---

## 2. Polygon Overlap Algorithm Assessment — **`PASS`** *(with documented `eps = 1e-9` numerical floor)*

### Code Inspected (`src/datasets/grapevine_annotation.py`)
- `_single_crossing_y()` (`lines 377–394`)
- `_interior_x_intervals_at_y()` (`lines 397–416`)
- `_polygons_share_interior()` (`lines 419–477`)
- Invocation inside `validate_annotation_document()` (`lines 1111–1128`)

### Findings
- **Verified Behavior (20/21 targeted synthetic probes + 15/15 randomized fine-grid `MplPath` comparisons matched):**
  - Correctly **accepts** (returns `False`, allowing adjacent annotation) disjoint polygons, concave C/U bay-disjoint polygons whose bounding boxes overlap, shared vertical/horizontal/diagonal edges, single shared vertices, interlocking sawtooth shared edges, polygons wholly inside another polygon's cutout hole, and polygons filling a cutout hole edge-for-edge (`exact_fill_hole`).
  - Correctly **rejects** (returns `True` → `CONFLICTING_CATEGORY_OVERLAP`) convex intersections, concave interlocking overlaps, identical polygons, strict containment, hole-boundary crossings, bridges across two separated holes, diagonal-chord triangles whose vertices lie on another polygon's boundary without proper edge crossings, and overlapping annuli.
- **Numerical Tolerance & Edge Limitations (Verified):**
  1. **Spatial overlap floor (`eps = 1e-9 px`):** `_polygons_share_interior()` deduplicates `y_events` (`y - y_events[-1] > 1e-9`, `line 462`) and checks `min(a1, b1) - max(a0, b0) > 1e-9` (`line 475`). Any continuous positive-area overlap thinner than `1e-9 px` (verified: `tiny_overlap_1e_10_below_eps`, `width = 1e-10`) returns `False`, whereas `1e-6 px` and `1e-2 px` return `True`.
  2. **Vertex `y` event merging near `6e-10`:** When consecutive distinct `y_events` sit within `1e-9`, skipping intermediate events can place a slab midpoint `y_mid` onto a skipped vertex `y`. Tested explicitly (`y_events merge vertex coincidence`): returned `True` cleanly because `_interior_x_intervals_at_y()` normalizes edges (`y1 <= y2`) and applies half-open `(y1 > y_mid) != (y2 > y_mid)`.
  3. **Caller precondition on self-overlapping holes:** If `_polygons_share_interior()` were called directly on an invalid polygon containing two *overlapping* holes, even-odd parity inside `_interior_x_intervals_at_y()` would flip back to "inside" inside the doubly cut hole overlap. Within `validate_annotation_document()`, this is masked safely because `OVERLAPPING_OR_NESTED_HOLES` already rejects the document (`lines 1087–1106`), and rasterization does `poly_mask &= ~hole_mask` cleanly.
  4. **Parallel-crossing guard (`|denom| <= 1e-12`, `line 386`):** Shallow collinear/nearly-parallel overlaps skip `_single_crossing_y()`, relying on vertex `y` coordinates already present in `y_raw`.

---

## 3. Hole Containment Assessment — **`PASS`**

### Code Inspected (`src/datasets/grapevine_annotation.py`)
- `_point_on_ring_boundary()`, `_ray_cast_ring()`, `_point_in_ring()`, `_point_strictly_inside_ring()`, `_rings_edges_intersect_or_touch()` (`lines 318–374`)
- Exterior + hole validation inside `validate_annotation_document()` (`lines 1033–1106`)
- Self-intersection check `_has_self_intersection()` (`lines 302–316`)

### Findings
- **Verified Behavior:**
  - Exterior-crossing, exterior-touching (including at interior edge midpoints, verified via `Hole vertex on exterior edge`), concave C-bay crossing, and E-shape double-bay-crossing holes (`Hole crossing E-shape bays twice`) are all rejected with `HOLE_CROSSES_OR_TOUCHES_EXTERIOR` / `HOLE_OUTSIDE_EXTERIOR`.
  - Mathematical completeness: Because `_rings_edges_intersect_or_touch()` rejects any segment crossing/touching and both hole vertices and edge midpoints are checked via `_point_strictly_inside_ring()`, by the Jordan Curve Theorem a connected valid hole ring cannot leave a concave exterior and re-enter it.
  - Pairwise hole checks (`lines 1087–1106`) reject crossing, boundary-touching, overlapping, and nested holes (`OVERLAPPING_OR_NESTED_HOLES`). Note that two holes kissing at even a single vertex (`Two holes touching at single vertex`) are intentionally rejected by `_rings_edges_intersect_or_touch()`.
  - Adjacent/interior foldbacks (`Collinear foldback spike`, `Adjacent 180-deg foldback`) and figure-8 pinch polygons (`Figure-8 pinch vertex`) are rejected by `_has_self_intersection()`.
  - Valid holes inside concave L/U shapes (`Valid L/U hole inside concave U exterior`) and different-category polygons inside valid holes (`inside_hole_strict`, `exact_fill_hole`) pass validation and rasterize cleanly.

---

## 4. Rasterization Convention Assessment — **`PARTIAL PASS`**

### Code Inspected (`src/datasets/grapevine_annotation.py` & `TASK_7F_ANNOTATION_PROTOCOL.md`)
- `_rasterize_ring()` (`lines 1170–1218`)
- `rasterize_annotation_to_region_masks()` (`lines 1221–1314`)
- `_validate_ring()` bounds rule (`lines 545–557`)
- Protocol coordinate description (`TASK_7F_ANNOTATION_PROTOCOL.md`, lines `63–70`)

### Findings — Verified Behavior (**`PASS`** items)
- `(column, row)` order, top-left origin, exact region shape `(row_end - row_start, col_end - col_start)`, exact shift equivalence between `full_cube=False` and `full_cube=True` (`True`, zero outside-region leaks), hole subtraction (`~hole_mask`), same-category union (`|=`), deterministic `1 px` vertical/horizontal strips (`30/30`), zero-gap/zero-overlap tiling across adjacent axis-aligned and diagonal category boundaries (`6050/6050` pixels tiled, `overlapping_category_pixels == 0`), and `ValueError` abortion on conflicting categories all work as designed.

### Findings — Unresolved Semantic / Boundary Concerns (**Reasons for `PARTIAL PASS`**)
1. **Pixel-Center Sampling vs. Documentation Corner Wording:**
   - **Implementation (`_rasterize_ring`, `lines 1180–1218`):** Tests integer pixel centers `(c, r)` (`cols_grid = 0..width-1`, `y_local = float(r)`). Confirmed by `Probe R5`: square `[[120.5, 70.5], [121.5, 70.5], [121.5, 71.5], [120.5, 71.5]]` fills only pixel `[row=71, col=121]`, NOT `[70, 120]`, proving integer coordinates represent **pixel centers `(c, r)`**, not `[c, c+1) × [r, r+1)` pixel cell bounding boxes!
   - **Documentation wording (`TASK_7F_ANNOTATION_PROTOCOL.md`, line `65`):** Describes `"origin": "top_left"` as *"row 0, col 0 at top-left pixel corner of the full 512 x 512 image"*, while `_rasterize_ring()` docstring (`line 1180`) correctly states *"pixel center `(c, r)`"*. The two descriptions use conflicting geometric terminology (`corner` vs `center`) for `[0, 0]`, although for an axis-aligned integer rectangle `[c0, c1) × [r0, r1)` the top-left half-open rule happens to include the same integer pixels `[c0..c1-1] × [r0..r1-1]`.
2. **Last Row & Rightmost Column Unreachable Using Integer Vertices at `region_bounds` Max Edges:**
   - `_validate_ring()` (`line 547`) enforces strict upper bounds `col_f < float(col_end)` and `row_f < float(row_end)` (e.g., max integer vertex inside `[110, 220) × [60, 170)` is `(col=219, row=169)`).
   - However, `_rasterize_ring()` enforces half-open exclusion `y1 <= r < y2` and `c < x_intersect` (`lines 1212–1214`). Consequently, an integer-vertex rectangle `[[110, 60], [219, 60], [219, 169], [110, 169]]` fills only `109 × 109 = 11,881` pixels (`cols 110..218`, `rows 60..168`): **the last column (`219`) and last row (`169`) remain `False` (`unannotated`) unless non-integer coordinates up to `219.999` / `169.999` are entered** (`Probe R2`). Same effect applies to full-cube right/bottom edge `(511, 511)`.
3. **Sub-Pixel / Thin-Diagonal Valid Polygons Can Rasterize to Zero Pixels:**
   - Because validation checks continuous signed area (`> 1e-6`, `line 602`) while rasterization point-samples only integer `(c, r)` coordinates, a valid sub-pixel triangle (`[120.1..120.9, 70.1..70.9]`, area `0.32`, `Probe R3`) and a valid `0.3 px × 80 px` diagonal strip (`area = 24.0`, `Probe R4`) both pass `validate_annotation_document()` (`is_valid=True`) yet produce **`0` positive pixels** in `rasterize_annotation_to_region_masks()`.

---

## 5. Schema Parity Assessment (`annotation_schema.json` vs. `validate_annotation_document()`) — **`PARTIAL PASS`**

`annotation_schema.json` equals `build_annotation_json_schema()` (`True`). Testing against `jsonschema.Draft202012Validator` (`4.26.0`) confirmed full parity on `additionalProperties: false` across all object levels (root, `image_dimensions`, `region_bounds`, `coordinate_system`, `polygons[*]`), forbidden geo keys, `notes` string types, boolean rejection in coordinates, and required fields.

However, **two unintended mismatches** and **two intentional scope divergences** remain:

| Case Tested | JSON Schema (`Draft202012`) | Python `validate_annotation_document()` | Classification |
| :--- | :---: | :---: | :--- |
| **`annotation_date = " 2026-12-09 "`** (whitespace-padded) | **REJECT** (`pattern`) | **ACCEPT** (`line 761` calls `.strip()`) | **Unintended parity defect** (schema rejects what Python accepts) |
| **`allow_empty_template=True` with `"annotator_id": 999`** (int) | **REJECT** (`type: string`) | **ACCEPT** (`lines 751–769` skip type checks) | **Unintended parity gap** in empty-template mode |
| **Whitespace-only IDs (`"   "`), in-memory `math.nan`** | **ACCEPT** (`minLength: 1` / `float` number) | **REJECT** (`INVALID_IDENTIFIER`, `NON_FINITE_COORDINATE`) | **Intentional stricter Python guard** |
| **Blank templates (`polygons: []`, empty metadata)** | **REJECT** (`minItems: 1`) | **ACCEPT** (`allow_empty_template=True`) / **REJECT** (`False`) | **Intentional blank-template exception** |
| **Bounds, duplicates, collinearity, concave holes, overlaps, manifest IDs** | **ACCEPT** | **REJECT** (structural geometry/domain errors) | **Intentional Python geometric/domain checks** beyond JSON Schema |

---

## 6. Test Coverage Assessment (`tests/test_grapevine_annotation.py`) — **`PASS`** *(gaps noted)*

All **`14`** tests in `tests/test_grapevine_annotation.py` pass (`14 passed in 2.14s` observed prior to audit; full suite untouched in this read-only audit). Every R2 test asserts both validation result and (where valid) rasterized mask invariants:

| Test Function (`tests/test_grapevine_annotation.py`) | Geometry / Scenario Tested | Expected Outcome | Actual Assertion & Check Level |
| :--- | :--- | :--- | :--- |
| `test_valid_polygon_and_interior_hole` (`L56`) | Rect exterior + 1 interior hole | Valid, hole excluded | Validation + `rast.leaf_mask` shape & hole check |
| `test_multiple_polygons_and_ambiguous_separation` (`L73`) | Disjoint `leaf`, `non_leaf`, `ambiguous` rects | Valid, distinct labels | Validation + rasterized `label_map` separation |
| `test_ambiguous_polygon_alone_is_valid_and_distinct` (`L107`) | Single `ambiguous` triangle | Valid, no leaf/non_leaf | Validation + raster mask exclusivity |
| `test_duplicate_polygon_id_rejected` (`L291`) | Two disjoint `leaf` rects sharing `"poly_leaf_1"` | Invalid | Validation `DUPLICATE_POLYGON_ID` |
| `test_concave_polygon_hole_validation_and_disjoint_holes` (`L306`) | Concave C-shape valid hole, open-bay hole, **C-bay edge-crossing R1 regression**, boundary-cross, boundary-touch, 2 disjoint valid holes, overlapping holes, nested holes, bowtie self-intersecting hole | Cases 1 & 5 valid; others invalid | Validation error codes + `rast_ok` / `rast_two` hole pixel checks |
| `test_same_category_overlaps_allowed_and_different_category_overlaps_rejected` (`L407`) | `leaf+leaf` union, `non_leaf+non_leaf` union, `leaf+non_leaf` / `leaf+ambiguous` / `non_leaf+ambiguous` overlaps, diagonal-chord triangle inside square, 3-category overlap, adjacent vertical & diagonal boundary sharing (`leaf`/`non_leaf`/`ambiguous`), `non_leaf` strictly inside `leaf` hole | Unions/adjacent/in-hole valid with `overlap == 0`; conflicts invalid | Validation `CONFLICTING_CATEGORY_OVERLAP` + `ValueError` on `rasterize` + raster area / `overlap == 0` checks |
| `test_json_schema_parity_rejects_unexpected_keys_at_all_levels` (`L559`) | Extra keys at root, `image_dimensions`, `region_bounds`, `coordinate_system`, polygon object, ring dict, hole dict, blank template extra key | All invalid | Validation `UNEXPECTED_FIELD` / `INVALID_RING_TYPE` |

### Scenarios Verified Only by Manual In-Memory Probes (Not Yet in Permanent Regression Tests)
1. Reaching `col_end - 1` / `row_end - 1` at `region_bounds` max edge with integer vs fractional (`219.999`) vertices (`Probe R2`).
2. Valid sub-pixel (`0.8×0.8` triangle) or thin-diagonal (`0.3 px`) polygons rasterizing to `0` pixels (`Probe R3`, `Probe R4`).
3. Pixel-center grid alignment verification (`[120.5..121.5]` mapping strictly to `(121, 71)`, `Probe R5`).
4. Full-cube vs local-region `label_map` equivalence with multiple polygons + multiple holes (`Probe R6`).
5. Exact-fill polygon sharing all 4 edges of another polygon's cutout hole (`exact_fill_hole`).
6. Cross-hole wall intersection (`cross_hole_boundary`) and bridge spanning across two holes (`bridge_across_two_holes`).
7. Two holes kissing at a single vertex (`Two holes touching at single vertex`) & E-shape multi-bay double-crossing hole (`Hole crossing E-shape bays twice`).
8. Overlap width below `eps = 1e-9` (`tiny_overlap_1e_10_below_eps`) vs above (`1e-6`).
9. Schema parity probes for whitespace-padded `" 2026-12-09 "` and non-string `annotator_id` when `allow_empty_template=True`.

---

## 7. Summary Table of Synthetic Independent Probes

| Probe | Result Observed | Expected / Standard | Agreement |
| :--- | :--- | :--- | :---: |
| `convex_overlap`, `concave_interlock_overlap`, `identical_polygons`, `contained_strictly`, `diagonal_chord_across_square` | `True` (`CONFLICTING_CATEGORY_OVERLAP`) | Overlapping interior → `True` | **Match** |
| `concave_bay_disjoint_bbox_overlap`, `disjoint_far`, `shared_vertical/horizontal/diagonal_edge`, `shared_single_vertex`, `sawtooth_interlocking_shared_edge` | `False` (`is_valid=True`) | Interior-disjoint → `False` | **Match** |
| `inside_hole_strict`, `exact_fill_hole`, `cross_hole_boundary`, `bridge_across_two_holes`, `annulus_vs_subannulus_overlap` | `False`, `False`, `True`, `True`, `True` | Correct hole interior exclusion & crossing rejection | **Match** |
| `tiny_overlap_1e_2`, `tiny_overlap_1e_6` vs `tiny_overlap_1e_10_below_eps` | `True`, `True`, `False` | `False` at `1e-10` due to `eps=1e-9` tolerance | **Known floor** |
| 15 randomized `MplPath` concave + hole comparisons (`200×200` fine grid) | `0 / 15` disagreements | Reference continuous interior parity | **Match** |
| `Collinear foldback spike`, `Adjacent 180-deg foldback`, `Figure-8 pinch vertex` | Rejected (`SELF_INTERSECTING_RING`) | Invalid self-contacting rings rejected | **Match** |
| `Hole vertex on exterior edge`, `Hole crossing E-shape bays twice`, `Two holes touching at single vertex` | Rejected (`HOLE_*` / `OVERLAPPING_OR_NESTED_HOLES`) | Hole edge/vertex contact rejected | **Match** |
| `Valid L/U hole inside concave U exterior` | Accepted (`is_valid=True`) | Valid concave hole accepted | **Match** |
| `Probe R1` (Full `55×110` 3-category region tiling) | `3025 + 1540 + 1485 = 6050`, `overlap = 0` | Zero-gap, zero-overlap tiling | **Match** |
| `Probe R2` (`[[110,60]..[219,169]]` in `[110,220)×[60,170)`) | `11,881 / 12,100`; last col/row `False` | Integer vertices miss `col_end-1`/`row_end-1` under `<` rule | **Caveat** |
| `Probe R3` / `Probe R4` (`0.8×0.8` triangle; `0.3px` strip) | `is_valid=True`, `raster_pixels = 0` | Valid continuous area but `0` integer centers hit | **Caveat** |
| `Probe R5` (`[120.5..121.5]×[70.5..71.5]`) | Pixel `[row=71, col=121]` (`[11,11]` local) | Confirms integer `(c,r)` = pixel center, not corner | **Doc mismatch** |
| Schema parity: `" 2026-12-09 "`, `allow_empty_template=True` int `annotator_id` | Python `True`, JSON Schema `False` | Minor validation parity gap | **Caveat** |

---

## 8. Remaining Limitations & Readiness Recommendation

1. **Non-blocking geometric/raster caveats (no silent data corruption):** Overlap detection has a `1e-9 px` floor, adjacent/boundary integer polygons leave `col_end - 1` / `row_end - 1` unfilled unless fractional right/bottom bounds `< end` are used, thin `< 1 px` valid polygons can rasterize to empty masks, `TASK_7F_ANNOTATION_PROTOCOL.md#L65` mentions `"top-left pixel corner"` whereas `_rasterize_ring` implements integer pixel centers `(c, r)`, and two minor schema parity edges (`" 2026-12-09 "` date trimming; `allow_empty_template=True` metadata types) remain.
2. **Readiness Determination:** Because human visible leaf annotations span multi-pixel botanical blades (typically `> 10 px` across, annotated with fractional or interior coordinates and evaluated per protocol rules excluding region frame boundaries), none of these edge caveats block starting careful human polygon annotation. However, the team should record whether `(col, row)` means pixel center vs pixel corner consistently before building Task `7G` evaluation scripts, and decide whether to add permanent tests or narrow fixes for the edge cases later. **Decision: `CONDITIONALLY READY FOR HUMAN ANNOTATION` (awaiting user review; Task 7G not started).**
