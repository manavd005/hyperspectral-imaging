# TASK 7F — Manual Polygon Leaf Boundary Validation: Annotation Protocol & Metrics Design

**Project:** HyperCrop Health Intelligence  
**Dataset:** Grapevine Hyperspectral Leaf Technical POC (`doi:10.57745/WW7TY7`, `8` Specim IQ reflectance cubes, `2020-09-10`, `512 × 512 × 204`, `397.32–1003.58 nm`)  
**Protocol Version:** `7F-1.0` | **Schema Version:** `1.0.0` (Updated for Task `7F-R2` Geometry & Conflict Remediation)  
**Status:** Preparation Artifacts Only — **Zero manual annotations have been created and zero segmentation accuracy metrics have been calculated.**

---

## 1. Phase A — Manual Annotation Protocol

### A. What Should Be Annotated?
Human annotators delineate **visible vegetation boundaries** solely from image evidence within each assigned region using **three mutually exclusive classes**:

1. **`leaf`**: Pixels/regions showing clear, direct visible evidence of grapevine leaf tissue (blade lamina, midrib/veins, petiole, serrated margins, curled rims, discoloured/red/chlorotic leaf tissue, or surface glare/shadows resting *on* visibly continuous leaf blade).
2. **`non_leaf`**: Pixels/regions showing clear, direct visible evidence of non-leaf scene components (background tray, halogen-illuminated tray floor, white Spectralon calibration puck, black puck holder housing, or empty gaps cleanly separated from any leaf).
3. **`ambiguous`**: Pixels/regions where visual evidence inside the RGB and NIR/Red/Green false-color panels is insufficient to distinguish leaf tissue from non-leaf background/shadow with high confidence (for example, dark rolled rims blending seamlessly into cast shadows, indistinct fine serration tips, mixed border transition pixels, or petiole/puck-holder contact seams). **Never force ambiguous zones into `leaf` or `non_leaf`.**

### B. What MUST NOT Be Annotated?
Annotators must **NEVER** draw or record:
- Disease severity, disease presence, or asymptomatic/symptomatic status.
- *Flavescence dorée*, *water stress*, or healthy sample labels as pixel classes.
- Hyperspectral physiological health states or nutrient/chlorophyll traits.
- Speculative leaf boundaries occluded behind heavy shadow without visual support.

> **Epistemic Boundary:** Sample metadata labels (`flavescence dorée`, `healthy`, `water stress`) and Dualex measurements describe whole-leaf acquisitions, **never** pixel-level ground truth. Task `7F` annotations evaluate *visible leaf-boundary segmentation agreement only*.

### C. Explicit Boundary Rules
- **Leaf Edges & Serrations:** Trace outer leaf contours tightly along visible edge contrast on the RGB + CIR false-color views; if tip serration sub-pixel blurring leaves edge placement uncertain (`1–2 px` fuzzy halo), label that narrow collar or blurry tip `ambiguous`.
- **Curved Boundaries & Rolling Blades:** Trace visible surface lamina continuously; where severe 3D roll hides the true physical rim in near-black shadow, label the visible top surface `leaf` and any indistinct transition strip `ambiguous`.
- **Internal Holes:** Delineate true through-holes (where dark background tray is plainly visible *inside* the blade silhouette) as `holes` inside the enclosing `leaf` polygon (or as a disjoint interior `non_leaf` polygon inside a matching cutout `hole`). All `holes` must lie strictly inside the enclosing `exterior` ring without crossing its edges (including across concave bays), and multiple holes within one polygon must be pairwise disjoint and non-nested.
- **External Cast Shadows (on Tray):** Shadows cast onto the tray outside the physical leaf rim belong to **`non_leaf`** when the dark tray boundary is clear, or **`ambiguous`** if the shadow edge merges inseparably with the curled blade margin.
- **Internal Fold Shadows (Self-Shadowed Creases Inside Blade):** Dark creases folded *within* the visible leaf contour where continuity shows the underlying material is physically leaf blade belong to **`leaf`** if clearly visible (often clearer in the CIR false-color panel via residual NIR edge contrast), or **`ambiguous`** if completely pitch black without structure.
- **Discoloured / Reddened / Chlorotic Leaf Tissue:** Anthocyanin-reddened, yellowed, or russet tissue physically continuous with the leaf lamina MUST be labeled **`leaf`**—**never `non_leaf`** solely because redness lowers green reflectance or NDVI.
- **Specular Glare:** Bright white/mirror highlights located visibly *on* shiny interior veins or lamina belong to **`leaf`** (since specular reflection occurs on top of the physical leaf surface); do not carve specular sheen spots out as background holes.
- **Calibration Puck & Black Holder:** Both the circular white Spectralon target and its dark cylindrical mount belong strictly to **`non_leaf`**. Where a petiole abuts the dark holder (`Fdga11_R02`, `Okga6_R02`), label touching ambiguous contact pixels **`ambiguous`** rather than guessing.
- **Partially Visible Leaves & Cropped Frame Edges:** Annotate all visible pixels up to the cropped `[col_start, col_end) × [row_start, row_end)` region boundary (`region_bounds`); do not extrapolate outside region bounds.
- **Uncertain Optical Borders:** Label genuine mixed/blurred boundary zones **`ambiguous`**.
- **Shared Boundaries & Overlap Prohibition:** Adjacent polygons belonging to *different* categories may share vertices or boundary edges cleanly without sharing interior area, whereas **overlapping different-category polygons are strictly rejected** (ambiguities or disagreements must be drawn cleanly as non-overlapping zones rather than layering `ambiguous` or `non_leaf` over `leaf`). Same-category overlapping polygons are permitted and unioned.

### D. Annotation Independence (Mandatory Blinded Workflow)
1. **Masks Hidden:** Task `7E` (`conservative`) and Task `7E-R2` (`inclusive`) segmentation masks, NDVI maps, and algorithmic metrics **must remain hidden** from human annotators during initial annotation.
2. **Evidence Source:** Annotators use **only** the mask-free visualization panels (`visualizations/panels/<region_id>_panel.png` and `visualizations/contact_sheets/<sample>_contact_sheet.png`), which display side-by-side **Visible RGB (`663.81 / 548.55 / 449.35 nm`)** and **CIR False-Color (`798.77 / 663.81 / 548.55 nm`)** extracted dynamically from actual cube wavelengths.
3. **Rationale:** Tracing or adjusting algorithmic masks introduces severe circular confirmation bias, invalidating any comparison between Task `7E` and Task `7E-R2`.

---

## 2. Phase B — Purposive Validation Sampling Plan (`annotation_region_plan.csv`)

> **Sampling Scope Disclaimer:** The `31` selected windows (`~14.2%` of full-cube surface area across `8` POC cubes) constitute a **purposive validation sample** stratified toward challenging optical, anatomical, and illumination edge cases—**not** a statistically representative random sample of the entire cubes or broader grapevine canopies. Aggregated scores quantify performance on these audited boundary-challenge windows only.

A total of **`31` regions (`3–4` per cube)** across all `8` Specim IQ cubes (`110×110` to `110×100 px` windows) were selected via full-cube inspection ([annotation_region_plan.csv](annotation_region_plan.csv)):
- **Variety & Site Coverage:** Gamay & Fer varieties; Couffouleux (`6` cubes) & Rabastens (`2` cubes); all three sample conditions (*healthy*, *flavescence dorée*, *water stress*).
- **Feature Stratification:** Clean healthy & diseased interiors (`Okga1_R01`, `Fdfe1_R01`), intense anthocyanin/chlorotic recovery zones (`Noga1_R01`, `Nofe1_R01`, `Fdga1_R01`, `Fdga11_R03`), internal fold shadows (`Okga1_R02`, `Noga1_R02`), specular glare ridges (`Fdga1_R02`, `Fdga11_R01`, `Okga6_R01`), critical calibration puck & petiole proximity (`Fdga11_R02`, `Okga6_R02`, plus dedicated puck controls on all `8` cubes), bottom-tray halogen gradient (`Fdfe1_R04`, `Nofe1_R03`), and severe cast tray shadows (`Fdfe1_R02`, `Okfe1_R02`, `Fdga11_R04`).

---

## 3. Phase D — Reproducible JSON Format & Human Annotator Guide

### Format & Coordinate Semantics ([`annotation_schema.json`](annotation_schema.json))
- **Validator & Rasterizer Module:** [`src/datasets/grapevine_annotation.py`](../../src/datasets/grapevine_annotation.py)
- **Strict JSON Schema Parity (`additionalProperties: false`):** Both the JSON Schema and `validate_annotation_document()` enforce exact key whitelists at the root object, `image_dimensions`, `region_bounds`, `coordinate_system`, and every `polygons[i]` entry—unexpected custom fields fail with `UNEXPECTED_FIELD` rather than being ignored or discarded.
- **Coordinate System (Strictly Non-Geographic Pixel-Center Grid):**
  - `order`: `"column_row"` (`[col, row]`, equivalently `[x, y]`) representing **pixel centers** on the original `512 × 512` cube spatial grid (`0`-indexed pixel `[row=r, col=c]` centered at `(c, r)` and occupying unit cell `[c - 0.5, c + 0.5) × [r - 0.5, r + 0.5)`).
  - `origin`: `"top_left"` (`(col=0, row=0)` is the top-left pixel center of the full `512 × 512` image; columns increase rightward and rows increase downward; full-image cell envelope spans `[-0.5, 511.5] × [-0.5, 511.5]`).
  - Polygon coordinates in cropped region files use **original cube `(column, row)` coordinates** (read directly off the panel axes!) bounded inside `[col_start - 0.5, col_end - 0.5] × [row_start - 0.5, row_end - 0.5]` so polygons can cleanly cover the first and last column/row (`col_start .. col_end - 1`, `row_start .. row_end - 1`).
- **Boundary, Hole & Rasterization Convention (`rasterize_annotation_to_region_masks`):**
  - Translates original `(col, row)` vertices to local region offsets (`col - col_start`, `row - row_start`) and rasterizes via a **deterministic top-left half-open pixel-center scanline rule** (normalized edges `y1 <= y2`, active band `y1 <= r < y2`, even-odd crossings `c < x_intersect`) onto exact shape `(row_end - row_start, col_end - col_start)` (or `(512, 512)` with `full_cube=True`), subtracting validated `holes`.
  - Under this pixel-center convention, adjacent polygons that share geometric edges without sharing interior area partition integer pixels cleanly with zero boundary overlap (`overlapping_category_pixels == 0`), and sub-pixel or ultra-thin polygons covering `0` pixel centers are explicitly rejected during validation (`EMPTY_RASTERIZED_POLYGON`).
  - **Same-category overlap** (`leaf` + `leaf`, `non_leaf` + `non_leaf`, `ambiguous` + `ambiguous`) is allowed and unioned; **different-category interior overlap** is explicitly rejected at validation (`CONFLICTING_CATEGORY_OVERLAP`) and aborted before rasterization (`ValueError`), never silently resolved by category priority. Label codes are `0 = unannotated`, `1 = non_leaf`, `2 = leaf`, `3 = ambiguous`.

### Concise Guide for Human Annotators
1. Open the region's mask-free dual image `visualizations/panels/<region_id>_panel.png` and copy its matching blank file `templates/<region_id>_template.json` to a separate completed-annotations working directory (do **not** overwrite blanks in `templates/`).
2. Fill in pseudonymous `"annotator_id"` (e.g., `"annotator_A"`) and `"annotation_date"` (`"YYYY-MM-DD"`). Keep `"schema_version"`, `"protocol_version"`, `"dataset_doi"`, `"sample_id"`, `"directory_name"`, `"region_id"`, `"image_dimensions"`, `"region_bounds"`, and `"coordinate_system"` unchanged, and do not add undocumented keys.
3. Read pixel coordinates directly from the **horizontal axis (`Original Cube Column x`)** and **vertical axis (`Original Cube Row y`)** on the panel—always enter points in **`[col, row]`** order! Notice the CIR False-Color panel (`NIR/Red/Green`) helps verify whether dark red leaf patches still exhibit leaf NIR scattering, whereas glare/cast shadows remain visually interpretable on RGB.
4. For every polygon object appended to `"polygons"`:
   - Give a unique `"polygon_id"` (e.g., `"Fdga1_R01_leaf_1"`).
   - Set `"category"` strictly to `"leaf"`, `"non_leaf"`, or `"ambiguous"`.
   - List `>= 3` distinct non-collinear `[col, row]` vertices in `"exterior"` within `[col_start - 0.5, col_end - 0.5] × [row_start - 0.5, row_end - 0.5]` covering at least one pixel center.
   - Put any interior non-leaf gaps strictly inside `"holes"` (strictly inside `"exterior"`, never crossing exterior edges or concave bays, and pairwise disjoint/non-nested with other holes), or carve out a matching bay if annotating an adjacent non-overlapping `"non_leaf"`/`"ambiguous"` polygon.
   - Ensure polygons of different categories (`leaf`, `non_leaf`, `ambiguous`) never overlap in interior area (touching along shared edges is valid).
5. Validate your completed JSON read-only without modifying it:
   ```python
   from src.datasets.grapevine_annotation import validate_annotation_file
   res = validate_annotation_file("path/to/Fdga1_R01_annotator_A.json")
   print(res.is_valid, res.error_messages())
   ```
   Validation enforces all rules: schema key parity (`additionalProperties: false`), metadata completeness, unique polygon IDs, category enum, finite numbers, `(col, row)` image & region bounds, valid non-self-intersecting rings (`>= 3` distinct non-collinear vertices), non-empty `polygons`, concave-aware disjoint hole integrity, zero different-category interior overlaps, and distinct `ambiguous` handling—never silently repairing errors.

---

## 4. Phase E — Mask Comparison & Metrics Evaluation Design (No Metrics Computed Yet)

### Verified Algorithmic Class Mapping (from Source Code)
Inspection of [`src/datasets/grapevine_leaf_analysis.py#L41-L47`](../../src/datasets/grapevine_leaf_analysis.py) (`Task 7E` conservative baseline `{0..4}`) and [`src/datasets/grapevine_inclusive_leaf_analysis.py#L50-L58`](../../src/datasets/grapevine_inclusive_leaf_analysis.py) (`Task 7E-R2` inclusive extension `{0..6}`):

- **Conservative Mask (`build_grapevine_candidate_leaf_mask`, updated in Task `7E-R2-R3`):**
  - Predicted Leaf Binary Positive (`P_cons`): `candidate_leaf_total` = union of labels `{3: candidate_leaf, 4: potential_specular_glare}`.
  - Predicted Non-Leaf Pool: `{0: background, 1: calibration_puck}` (and note `{2: uncertain}` is evaluated strictly per rule below, never counted as auto-correct!).
- **Inclusive Mask (`build_grapevine_inclusive_candidate_leaf_mask`):**
  - Predicted Leaf Binary Positive (`P_inc`): `inclusive_leaf_total` = union of labels `{3: conservative_candidate_leaf, 4: inclusive_leaf_extension, 5: potential_specular_glare}`. *(Also optionally track non-glare `{3, 4}` sensitivity separately, while primary binary comparison uses `inclusive_leaf_total` vs `conservative_leaf_total` since glare highlights on leaf surfaces belong visually to `leaf`.)*
  - Note on `6: internal_shadow_candidate` & `2: uncertain`: Neither `{2: uncertain}` nor `{6: internal_shadow_candidate}` lies inside `inclusive_leaf_total`; in standard binary leaf vs non-leaf evaluation against reference `leaf` (`+`) vs `non_leaf` (`-`), any pixel predicted outside `P_cons` / `P_inc` (including `uncertain` `2` and `internal_shadow_candidate` `6`) counts as a **negative prediction (`0`)**—never credited automatically as correct for either `leaf` or `non_leaf`! Additionally, breakdown diagnostics must report what fraction of manual `leaf` errors fell into `uncertain (2)` vs `internal_shadow_candidate (6)` vs `background (0)`.

### Evaluation Domain & Exclusion Rules
1. **Binary Evaluation Support (`Ω_eval`):** Evaluated strictly on rasterized `region_bounds` pixels marked either **`leaf` (positive `1`)** or **`non_leaf` (negative `0`)** by the human annotation.
2. **Strict Exclusions from `Ω_eval`:**
   - All `unannotated` pixels (`label == 0` in annotation raster) and all pixels outside `region_bounds`.
   - All manually marked **`ambiguous`** pixels (`reported separately` as `% ambiguous` area per region and per sample).
   - Any calibration-puck (`label == 1`) pixels if a sub-analysis evaluates leaf-vs-tray without calibration target (primary region-level binary evaluation against full annotated `non_leaf` retains `non_leaf` including calibration puck where annotated, AND a stratified sensitivity column reports results with `calibration_puck` excluded cleanly), plus any non-finite pixels (flagged explicitly; all `8` POC cubes have `0` non-finite voxels).

### Required Metrics (Reported Independently for Conservative & Inclusive Masks)
Over `Ω_eval` (`TP, FP, FN, TN` defined against `leaf = 1`, `non_leaf = 0`):
1. **Intersection over Union (IoU / Jaccard):** $\text{IoU} = \frac{TP}{TP + FP + FN}$.
2. **Precision:** $\frac{TP}{TP + FP}$.
3. **Recall:** $\frac{TP}{TP + FN}$.
4. **F1-Score (Dice):** $\frac{2 TP}{2 TP + FP + FN}$.
5. **Boundary F1-Score (`BF1` at tolerance `d = 1 px` & `d = 2 px`):** Fraction of predicted leaf boundary pixels (within the annotated region support) within Euclidean distance `d` of a reference `leaf` boundary pixel (Boundary Precision) and reference boundary pixels within distance `d` of a predicted boundary pixel (Boundary Recall), combined harmonically as $\frac{2 \cdot B_{\text{prec}} \cdot B_{\text{rec}}}{B_{\text{prec}} + B_{\text{rec}}}$. Boundaries are derived via `4`-connected morphological contour (`mask ^ binary_erosion(mask)`), masked strictly to regions with confident reference `leaf`/`non_leaf` transition edges (excluding outer image/crop box borders and `ambiguous` transition strips).

### Aggregation & Spatial Autocorrelation Caveats
- **No Pooled-Only Numbers:** Report **per-region** metrics, **per-sample (`n = 8`) macro-averaged** metrics (mean, median, IQR across regions per cube), and only secondarily pooled counts—so large flat interiors cannot mask thin margin/recovery errors.
- **Spatial Correlation Statistical Warning:** Neighboring pixels inside a hyperspectral window are **strongly spatially autocorrelated**, not independent random samples. Future evaluation reports must **NEVER** treat hundreds of thousands of pixels across the `31` windows as independent $N$-observation binomial draws for naive $p$-values or tight confidence intervals; statistical dispersion should be summarized across the **region (`n = 31`)** and **independent cube (`n = 8`)** levels instead.
- **Interpretation Limit:** All metrics strictly quantify **agreement with human visible-boundary annotations** on this purposive window set—**NOT** disease severity, lesion accuracy, or biological ground truth.

### Inter-Annotator Agreement vs. Mask-Evaluation Metrics (If Multiple Annotators Are Available)
1. **Distinction:** **Cohen's $\kappa$** is used strictly as an **inter-annotator reliability metric** between two human annotators over mutually annotated pixels `Ω_A ∩ Ω_B` across `{leaf, non_leaf, ambiguous}` (alongside pairwise `leaf` IoU)—it is **distinct** from the algorithm-versus-reference **segmentation accuracy metrics** (`IoU`, `Precision`, `Recall`, `F1`, `BF1`) computed against the consensus human ground truth. Both are purely descriptive statistics over spatially correlated pixels rather than independent hypothesis tests.
2. **Consensus Mask Construction:** Pixels where annotators agree (`leaf/leaf` or `non_leaf/non_leaf`) enter `Ω_eval`; pixels where either annotator labels `ambiguous` or annotators disagree (`leaf` vs `non_leaf`) are adjudicated by protocol review or escalated to **`ambiguous`** (excluded from primary binary `Ω_eval` and reported separately as inter-annotator boundary uncertainty).
