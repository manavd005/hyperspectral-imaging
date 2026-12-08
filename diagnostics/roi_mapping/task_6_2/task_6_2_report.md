# Task 6.2 — Independent Annotation Registration and Leaf-Level Spectral Extraction Readiness Report

**Audit Target:** `minor project data/` (`20210311VNIR/`, `20210311SWIR/`, `dataverse_files/`)
**Execution Scope:** Exhaustive independent fit-vs-validation landmark audit across all **192 expected image groups** (`96` VNIR + `96` SWIR) and all **495 leaf coordinate CSVs** (`236` VNIR + `259` SWIR) present on disk.
**Codebase Preservation:** Task 6.1 ENVI/HySpex loader, metadata parser, integrity framework, and group-aware splits preserved cleanly; zero modifications to original downloaded files.

---

## Executive Decision: **NO-GO** (Current Local Snapshot) / **CONDITIONAL GO** Only After Resolving Missing Dates & Provenance

**Supervised leaf-level or pixel-level disease ML on the currently downloaded local dataset (`minor project data/`) is `NO-GO`** for four converging scientific and geometric reasons:
1. **Experimental Validity (`-1 dpi` Baseline Only):** The only acquisition present locally (`2021-03-11`) is **`dpi = -1` (pre-inoculation baseline before day-0 inoculation)**. Treatment labels (`Infected` / `Non-infected`) and `Confidence level` (`1` / `2`) in `Data_description.csv` represent experimental group assignments and later symptom evaluation, not active infection on `2021-03-11`.
2. **Unresolved Crop Provenance (`PARTIALLY_VERIFIED`):** Zero coordinate-generation scripts or crop offsets exist in `dataverse_files/` or `.hdr` metadata. Independent disjoint landmark validation passes on only **`22/96` VNIR** and **`4/96` SWIR** groups, while **`34` VNIR** and **`65` SWIR** groups remain horizontally **`AMBIGUOUS`**, **`21` VNIR** and **`23` SWIR** fail held-out residual QC (`QC_FAILED`), and **`19` VNIR** + **`4` SWIR** lack sufficient cube/leaf evidence (`INSUFFICIENT_EVIDENCE`).
3. **Policy Block on Labelled Pixel Export:** Even across the `26` groups (`68` leaves: `59` VNIR + `9` SWIR) that pass strict disjoint landmark validation and worst-case interior contamination checks (`conditional_geometrically_ready`), **`0/495` leaves** are eligible for verified pixel-level ML export (`labelled_pixel_export_allowed = False`) while crop offsets remain `PARTIALLY_VERIFIED`.
4. **Uncalibrated Radiometry & SWIR Edge Contamination:** Cubes store **Raw DN (`uint16`)**, not Spectralon-calibrated reflectance, and **`45/259` SWIR leaves** exhibit **`HIGH` (>5%) background contamination risk** across `dc ∈ [-13, 0]` due to narrow `4–6 px` leaf widths (`0.75 mm/px`).

---

## 1. Verified Facts

- **Annotation Source Inspection (`minor project data/`):** Searching the entire downloaded tree (`MANIFEST.TXT`, `Data_description.csv`, `VNIR_data.csv`, `SWIR_data.csv`, and all `.hdr` files) confirms **no coordinate-generation scripts, preprocessing scripts, cropping logs, or flip/rotation parameters** exist locally (`Comment = ` is empty across all `.hdr` files).
- **Native Hyperspectral Cube Specifications (`src/data/envi_loader.py`):**
  - **VNIR:** `(1370, 1024, 216)`, `uint16` (`<u2`), BIL interleave, `header offset = 3,547,136` bytes, `411.36–993.17 nm`, `data ignore value = 4095`, `Pixelsize x/y = 0.28 mm`.
  - **SWIR:** `(420, 320, 256)`, `uint16` (`<u2`), BIL interleave, `header offset = 1,974,272` bytes, `964.18–2494.39 nm`, `data ignore value = 16383`, `Pixelsize x/y = 0.75 mm`.
- **Cropped Annotation Span:** Every valid VNIR leaf CSV spans `col1 ∈ [1..781]` (`781` of `1024` native columns), and every valid SWIR leaf CSV spans `col1 ∈ [1..307]` (`307` of `320` native columns).
- **File Integrity (`audit_wheat_septoria_integrity`, `192` groups):**
  - `172` clean groups (`77` VNIR + `95` SWIR); `20` problematic groups excluded:
  - Missing VNIR directories (`4`): `VNIR:18_G`, `21_G`, `22_G`, `23_G`.
  - Missing `.hdr` (`6`): `VNIR:17_G`, `20_G`, `24_G`, `26_G`, `32_G`, `SWIR:18_D` (with `17_G`, `20_G`, `26_G` all containing `0/1370` non-zero payload lines).
  - Missing `.hyspex` (`3`): `VNIR:24_G`, `32_G`, `SWIR:18_D`.
  - Zero-filled (`6`): `VNIR:15_G`, `17_G`, `19_G`, `20_G`, `25_G`, `26_G`; partial-zero (`5`): `VNIR:09_G`, `10_G`, `13_G`, `14_G`, `16_G`.
  - Null-byte CSVs (`13`), missing annotation CSVs (`10`), misplaced files (`7`: `SWIR/18_G/18_D.{hdr,hyspex,jpg}`, `VNIR/31_G/32_G.{hdr,hyspex,jpg,leaf1.csv}`).

---

## 2. Provisional Geometric Assumptions

Because upstream crop anchors are undocumented, the following remain **provisional conventions** rather than verified facts:
- **VNIR:** `cube_row = col0 - 1`, `cube_col = (col1 - 1) + dc`, unflipped orientation, provisional `dc ∈ [90, 125]` px (Audit 2/Final Audit empirical span ~95–120 px).
- **SWIR:** `cube_row = col0 - 1`, `cube_col = 320 - col1 + dc`, horizontally flipped orientation (consistent with `group.jpg = np.rot90(band, k=1)`), provisional `dc ∈ [-13, 0]` px.
- Neither sensor permits assuming a single universal fixed `dc` without documentation.

---

## 3. Independently Validated Findings (`evaluate_independent_group_registration`)

To prevent circular validation or NDVI optimization, each image was evaluated using **strictly disjoint fitting vs. validation landmarks** (`src/datasets/wheat_septoria_coordinates.py`):
- **Fitting Landmarks (`F`):** Broadband Otsu centerlines (`cube.mean(axis=2)` on leaf strips) across the primary sloped fitting leaf subset (`L_0`, plus `L_2` when `k = 3`), used exclusively to fit `dc_fit` and measure **fitting identifiability** (`fit_ambiguity_delta_px` = RMSE increase when `|dc - dc_fit| ≥ 10 px` VNIR or `≥ 5 px` SWIR).
- **Validation Landmarks (`V`):** **Vertical intensity-gradient boundary midpoints (`argmax dI/dy` top edge, `argmin dI/dy` bottom edge)** evaluated on the **completely disjoint held-out leaf (`L_1`)** without re-fitting.

### Per-Sensor Quantitative Breakdown (`registration_evidence.csv`)

| Metric | VNIR (`96` expected groups) | SWIR (`96` expected groups) |
| :--- | :--- | :--- |
| Valid native cubes | `79` (`77` clean own folders + `31_G`/`01_G`..; `17` missing/zero/partial-zero) | `95` (all except missing `18_D`) |
| `PARTIALLY_VERIFIED` (supported) | **`22`** (`11 HIGH_GEOMETRIC`, `11 MODERATE_GEOMETRIC`) | **`4`** (`4 MODERATE_GEOMETRIC`) |
| `AMBIGUOUS` (`LOW_AMBIGUOUS`) | **`34`** | **`65`** |
| `QC_FAILED` (`FAILED`) | **`21`** | **`23`** |
| `INSUFFICIENT_EVIDENCE` | **`19`** (`17` bad cubes + `2` with `<2` leaves) | **`4`** (`1` missing binary `18_D` + `3` with `<2` leaves) |
| Supported `dc_fit` range | `96..114` px | `-13..-5` px |
| Held-out `val_rmse` median | `0.3997` px (median `val_max_err = 1.0` px) | `0.4421` px (median `val_max_err = 1.0` px) |

### Key Geometric Takeaways
- **VNIR:** Only `22/96` groups possess both non-flat curvature/identifiability on fitting leaves AND clean agreement on the disjoint held-out gradient leaf (`val_rmse ≤ 1.25 px`, `max_err ≤ 4.5 px`, `dc_gap ≤ 12 px`). In `01_D` (`vnir_independent_registration_comparison.png`), the held-out validation leaf's sharp V-notch at `x ≈ 580` independently exposed a **`10 px` horizontal discrepancy** (`fit_dc = 100` vs `val_dc = 110`).
- **SWIR:** Coarse `0.75 mm/px` sampling collapses horizontal discrimination across the `13-px` valid interval `[-13, 0]`: **`65/96` SWIR groups are `AMBIGUOUS`** (e.g., `01_D` in `swir_independent_registration_comparison.png` has `val_rmse = 0.324 px` yet `fit_amb_delta = 0.0115 px` and `dc_gap = 8 px`), leaving only **`4/96` groups** geometrically localized.

### Leaf-Level Spectral Extraction Readiness (`extraction_readiness.csv`)

| Readiness Metric | VNIR (`236` leaves) | SWIR (`259` leaves) | Total (`495` leaves) |
| :--- | :--- | :--- | :--- |
| Valid cube + valid CSV + bounds + registration supported + LOW/MED contamination | `59` confident attribution | `9` confident attribution | **`68`** |
| Sufficient trimmed & eroded pixels (`≥500` VNIR / `≥100` SWIR) & conditionally geo-ready | **`59`** | **`9`** | **`68`** |
| **Contamination Risk (`LOW` / `MEDIUM` / `HIGH` / `UNKNOWN`)** | `210` / `4` / `0` / `22` | `171` / `40` / `45` / `3` | `381` / `44` / `45` / `25` |
| **Labelled Pixel Export Allowed (`VERIFIED` required)** | **`0`** | **`0`** | **`0`** |

- Rejected for supervised extraction: **`495/495` leaves** (`177/236` VNIR and `250/259` SWIR fail geometric registration / contamination / cube integrity checks directly; the remaining `59` VNIR and `9` SWIR pass conditional trimmed-interior geometry ONLY at `PARTIALLY_VERIFIED` level and remain policy-blocked for labelled pixel ML export).

---

## 4. Unresolved Questions & Next Requirements

1. **Missing Source Export Script / Crop Parameters:** What exact start columns (`dc`) and camera/rotation transforms produced the `781`-col VNIR and `307`-col SWIR leaf CSVs from raw `.hyspex` cubes?
2. **Missing Post-Inoculation Dates (`dpi 0..20`):** Only `2021-03-11` (`-1 dpi`) was extracted locally; post-inoculation dates must be acquired from `doi:10.57745/WVP0FJ` before any disease-detection modeling can begin.
3. **Corrupt VNIR `G`-Side Files (`09_G–26_G`):** Were partial/all-zero VNIR captures damaged during original HySpex acquisition or archive extraction?
4. **Radiometric White-Reference Calibration:** Downstream work requires Spectralon `SRS99` white/dark normalization to convert `Raw DN` into calibrated reflectance.

---

## Diagnostic Artifacts
- Summary metrics: [audit_summary.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/audit_summary.json)
- Per-image registration evidence (`192` rows): [registration_evidence.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/registration_evidence.csv)
- Per-leaf extraction readiness (`495` rows): [extraction_readiness.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/extraction_readiness.csv)
- Summary figure: [00_task_6_2_summary.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/00_task_6_2_summary.png)
- VNIR visual comparison: [vnir_independent_registration_comparison.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/vnir_independent_registration_comparison.png)
- SWIR visual comparison: [swir_independent_registration_comparison.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/swir_independent_registration_comparison.png)
- Audit scripts: [run_task_6_2_audit.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/run_task_6_2_audit.py), [plot_task_6_2_summary.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/task_6_2/plot_task_6_2_summary.py)
