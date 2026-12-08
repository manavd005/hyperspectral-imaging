# Task 6.4 — Multi-Date SWIR Annotation Consistency and Calibration Readiness Audit

**Audit Scope:** Four locally available Wheat Septoria SWIR acquisitions (`2021-03-11 / -1 dpi`, `2021-03-20 / 8 dpi`, `2021-03-24 / 12 dpi`, `2021-03-30 / 18 dpi`) alongside baseline VNIR (`2021-03-11VNIR/`) and repository metadata (`dataverse_files/Data annotation/`).  
**Non-Invasive Policy:** Zero modifications to original dataset files, zero ML/HybridSN training, zero labelled pixel exports, and no additional downloads.

> [!CAUTION]
> **Overall Multi-Date Supervised ML Recommendation: `NO-GO`**  
> Critical scientific prerequisites remain unresolved across four independent axes: **(1) physical leaf correspondence** across dates (`0/276` independently verified), **(2) geometric SWIR crop registration** (`12/264` supported at `PARTIALLY_VERIFIED` only, `0/264 VERIFIED`), **(3) radiometric reflectance calibration** (`Partially available`; Spectralon SRS99 reflectance curves, ROI bounds, and calibration scripts absent, with ~`2%` inter-date Raw DN drift), and **(4) missing date-specific symptom/severity labels** alongside missing post-inoculation VNIR dates.

---

## 1. Separation of Epistemic Categories

### A. Verified Facts (Directly Observed on Disk)
- **File Integrity & Native Dimensions:** `261/264` SWIR pot-side groups (`93/96` at `-1 dpi`, `72/72` at `8 dpi`, `60/60` at `12 dpi`, `36/36` at `18 dpi`) have intact `(420, 320, 256)` `uint16` BIL cubes with identical wavelength calibration (`964.18–2494.39 nm`), `header offset = 1,974,272 B`, `data ignore value = 16383`, and valid non-overlapping `(col0, col1)` leaf CSVs (`0` null-byte, `0` duplicate-coordinate, `0` out-of-bounds CSVs in SWIR).
- **Exact Baseline Failures (`20210311SWIR` only):** `18_D` lacks its `.hdr` and `.hyspex` files because they are misplaced inside `18_G/`; `13_D` has `1` leaf CSV (`[1]`) vs `SWIR_data.csv = 2`; `25_G` has `2` leaf CSVs (`[1, 3]`) vs `SWIR_data.csv = 3`.
- **Cross-Table Side-Swap Error at `-1 dpi` & `4/7 dpi`:** `SWIR_data.csv` and `VNIR_data.csv` disagree in `12` cells across the full 18-date schedule, including `G`/`D` swaps on **Pot 13** and **Pot 25** at `-1 dpi`. Disk files in `20210311SWIR/` match `VNIR_data.csv` (`13_G = 2`, `13_D = 1`; `25_G = 2`, `25_D = 3`), confirming an error in `SWIR_data.csv`.
- **Leaf Tray Re-Mounting Shifts & Order Swaps:** Across `94` leaves observed at all four dates, vertical centroid `col0` shifts by median **`35.3 px` (`26.4 mm`, max `100.9 px`)**. Across all `264` SWIR scans, **`17` scans** have non-monotonic `(L1, L2, L3)` top-to-bottom row ordering (e.g. `POT21_G` swaps `L1/L2` row rank between `12 dpi` and `18 dpi`), and pot-side leaf counts fluctuate (`POT33_G` has `[1, 2, 3]` at `-1/12/18 dpi` and `[1, 3]` at `8 dpi`, omitting `L2`).

### B. Metadata-Based Matches (`POT{pot:02d}_{side}_L{leaf}`)
- **Key Continuity:** Out of `276` distinct `leaf_id` keys (`96` pot-sides, `48` pots), **`193`** satisfy multi-date metadata-level key matching (`>= 2` dates, `0` metadata conflicts), **`190`** qualify as plausible pot-side biological tracking (`clean` groups/CSVs), **`8`** are `conflicting_or_ambiguous` (`Pot 13` and `Pot 25` side-swap count discrepancies), **`3`** are `metadata_match_only` (`POT18_D_L1..L3` failing baseline binary integrity), and **`75`** appear at a single date only (`72` baseline-only on Pots `01..12` + dropped `D`-side leaves, `3` at `8 dpi` only).
- **Static Attributes:** `Data_description.csv` (`279` rows, `0` duplicate keys) assigns invariant `Genotype` (`EPO_67` / `EPO_68`) and `Treatment` (`Infected` / `Non-infected`) per pot-side without cross-date conflicts.

### C. Provisional Assumptions (Not Independently Proven)
- **SWIR Geometry:** `cube_row = col0 - 1`, `cube_col = 320 - col1 + dc`, `dc ∈ [-13, 0]`, `307`-column crop (`col1 ∈ [1..307]`) inside `320` native columns. Retained strictly at `PARTIALLY_VERIFIED` — **never promoted to `VERIFIED`**.
- **Putative Spectralon Panel:** The uniform high-DN strip (`rows 0..~20–61`, `~11,042–11,320 DN` at `~1650 nm`) empirically present in all `261` clean SWIR cubes matches the *Data in Brief* description of an in-scene `SRS99` reference target, but exact panel coordinates and panel reflectance curve $R_{\text{panel}}(\lambda)$ are undocumented locally.

### D. Unresolved Scientific Questions
1. Did `L1, L2, L3` carry physical leaf tags across imaging days, or were leaves arbitrarily indexed per scan?
2. What exact horizontal crop origin (`dc ∈ [-13, 0]`) generated the `307`-column leaf CSVs across dates?
3. What Spectralon `SRS99` reflectance curve $R_{\text{panel}}(\lambda)$ and HySpex dark/radiometric equation convert these `uint16` Raw DN cubes to physical reflectance?
4. On which exact `dpi` did visual symptoms (`Confidence level` `1`/`2` in `Data_description.csv`) appear on each `Infected` leaf?

---

## 2. Multi-Date Biological Identity & Longitudinal Coverage

![Temporal Coverage and Sequences](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/01_temporal_coverage_and_sequences.png)

### Date-by-Date Composition ([temporal_coverage.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/temporal_coverage.csv))

| Sensor | Folder | Date | `dpi` | Expected / Disk / Clean / Rejected Groups | Expected / Avail / Valid Leaf CSVs | Genotypes (`EPO_67`/`68`) | Treatments (`Inf`/`Non-inf`) | Confidence (`1`/`2`) | Rejected Group IDs |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SWIR** | `20210311SWIR` | `2021-03-11` | `-1` | `96 / 96 / 93 / 3` | `259 / 259 / 259` | `48 / 48` | `48 / 48` | `226 / 33` | `13_D; 18_D; 25_G` |
| **SWIR** | `20210320SWIR` | `2021-03-20` | `8` | `72 / 72 / 72 / 0` | `203 / 203 / 203` | `36 / 36` | `36 / 36` | `170 / 33` | *(none)* |
| **SWIR** | `20210324SWIR` | `2021-03-24` | `12` | `60 / 60 / 60 / 0` | `172 / 172 / 172` | `30 / 30` | `30 / 30` | `142 / 30` | *(none)* |
| **SWIR** | `20210330SWIR` | `2021-03-30` | `18` | `36 / 36 / 36 / 0` | `102 / 102 / 102` | `18 / 18` | `18 / 18` | `83 / 19` | *(none)* |
| *VNIR (ref)* | `20210311VNIR` | `2021-03-11` | `-1` | `96 / 92 / 82 / 14` | `259 / 236 / 223` | `45 / 47` | `47 / 45` | `208 / 28` | `09_G..26_G; 32_G` |

### Longitudinal Sequence Breakdown ([temporal_identity_matrix.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/temporal_identity_matrix.csv))
- **Complete 4-date sequences (`[-1, 8, 12, 18]`):** **`94`** `leaf_id`s across **`36`** `G`-side pot-sides (`POT13_G`–`POT48_G`; **`36`** pots).
- **Partial multi-date sequences (`2–3` dates):** **`107`** `leaf_id`s across **`36`** `D`-side pot-sides + sparse `G` leaves:
  - `[-1, 8, 12]`: `63` leaves (Pots `25_D..48_D` plus `G` drops before `18 dpi`), `[-1, 8]`: `29` leaves (Pots `13_D..24_D`), `[8, 12]`: `7` leaves, `[8, 12, 18]`: `7` leaves, `[-1, 12, 18]`: `1` leaf (`POT33_G_L2`).
- **Single-date only (`[-1]` or `[8]`):** **`75`** `leaf_id`s (`72` on `[-1]` primarily Pots `01..12` sampled before `8 dpi`, `3` on `[8]`).
- **Distinction of Identity Tiers (276 leaves):**
  1. **Metadata-level identity match:** **`193`** leaves
  2. **Plausible pot-side biological tracking:** **`190`** leaves (3 excluded due to baseline `18_D` integrity failure)
  3. **Independently verified physical leaf correspondence:** **`0`** leaves (`physical_leaf_correspondence_verified = False` for all records).

---

## 3. Coordinate Consistency Across Dates ([coordinate_consistency.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/coordinate_consistency.csv))

![Coordinate Consistency and Shifts](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/02_coordinate_consistency_and_shifts.png)

All valid CSVs across all four SWIR dates share `col1 ∈ [1, 307]` (`307` cropped cols of `320`), `0` duplicate coordinates, and `0` out-of-bounds coordinates. Independent disjoint fit-vs-validation landmark testing (`evaluate_independent_group_registration`, `dc ∈ [-13, 0]`, `labelled_pixel_export_allowed = False`) shows persistent coarse-resolution ambiguity (`0.75 mm/px`) and a sharp `18 dpi` rise in `QC_FAILED`:

| Date (`dpi`) | Groups Total | Integrity Rejected | `PARTIALLY_VERIFIED` | `AMBIGUOUS` | `QC_FAILED` | `INSUFFICIENT_EVIDENCE` | Supported `dc_fit` Range | Leaves Cond. Geo-Ready | Contamination Risk (`LOW`/`MED`/`HIGH`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2021-03-11` (`-1`) | `96` | `3` | `4` (`val_rmse 0.384 px`) | `64` (`66.7%`) | `23` (`24.0%`) | `2` | `-13..-5` | `9 / 253` | `168 / 40 / 45` |
| `2021-03-20` (`8`) | `72` | `0` | `4` (`val_rmse 0.328 px`) | `51` (`70.8%`) | `16` (`22.2%`) | `1` | `-9..0` | `9 / 203` | `173 / 12 / 18` |
| `2021-03-24` (`12`) | `60` | `0` | `4` (`val_rmse 0.337 px`) | `42` (`70.0%`) | `13` (`21.7%`) | `1` | `-13..-4` | `11 / 172` | `155 / 11 / 6` |
| `2021-03-30` (`18`) | `36` | `0` | **`0`** | `21` (`58.3%`) | **`14` (`38.9%`)** | `1` | *(none)* | **`0 / 102`** | `67 / 23 / 12` |
| **All 4 Dates** | **`264`** | **`3`** | **`12` (`4.5%`)** | **`178` (`67.4%`)** | **`66` (`25.0%`)** | **`5`** | `-13..0` | **`29 / 730`** | `563 / 86 / 81` |

No pot-side group repeats consistently as `PARTIALLY_VERIFIED` across all dates (`45_D` shifts `dc_fit = 0` at `8 dpi` vs `-4` at `12 dpi`, confirming the baseline offset cannot be assumed globally). **`0/264` are promoted to `VERIFIED`.**

---

## 4. Radiometric Calibration Readiness & Spectral QC ([calibration_inventory.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/calibration_inventory.csv), [spectral_qc_summary.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/spectral_qc_summary.csv))

![Spectral QC and Calibration Drift](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/03_spectral_qc_and_calibration_drift.png)

- **Calibration Readiness Verdict:** **`Partially available`** — **`can_convert_dn_to_reflectance = False`** (requires additional source data or documentation).
  - **Available & Documented:** Constant exposure metadata across all `263` `.hdr` files (`Integration time = 12000`, `Frameperiod = 17400`, `NumberOfAvg = 5`, `Number of background = 200`, `CalibAvailable = 1`, `data ignore value = 16383`, FPA temp states `0\203`..`0\206`, embedded config `SWIR_320me_SN3518_30cm_1x_2016-10-14T145358.set`).
  - **Partially Available:** Uniform high-DN white strip (`rows 0..~20–61`) detected in all `261` clean SWIR cubes; `CalibAvailable=1` + `Number of background=200` + `mct320x256.ccf` in binary headers, without documented ROI or subtraction protocol.
  - **Not Found Locally:** Zero external calibration certificates/curves $R_{\text{panel}}(\lambda)$ for the `SRS99` Spectralon panel, zero standalone dark frames, and zero radiometric calibration scripts (`.py`/`.R`/`.m`/`.txt`).
- **Acquisition-Level SWIR Spectral QC Across Dates (Raw DN Only):**
  - `16383` (`data ignore value`) occurs at **`0.0` fraction** across all `261` clean cubes, while `65535` (bad/saturated detector flags) occurs uniformly at **`~0.00011`–`0.000134` median fraction** (`max 0.000602`). Zero values are minimal (`median 0.000051`–`0.000627`).
  - **Non-Biological Illumination/Sensor Drift Demonstrated:** The stationary top white-reference strip (`~1650 nm` median Raw DN) drifts **`11,042.0` (`-1 dpi`) → `11,301.5` (`8 dpi`, `+2.35%`) → `11,320.0` (`12 dpi`, `+2.52%`) → `11,135.0` (`18 dpi`, `+0.84%`)**, with increased IQR on `18 dpi` (`330.0` vs `114.0` baseline). Consequently, cross-date Raw DN shifts cannot be interpreted as biological disease progression.

---

## 5. Experimental Label & Design Support Audit

| Concept | Supported? | Metadata Source & Scientific Limitation |
| :--- | :---: | :--- |
| **Inoculation / Treatment Assignment** | **Yes** | `Data_description.csv` + `VNIR_data.csv` + `SWIR_data.csv` (`Infected` = *Z. tritici* P1a vs `Non-infected` = water/Tween 20). Applies equally at `-1 dpi` pre-inoculation. |
| **Observed Disease Symptoms** | **Partial / Undated** | Only a static per-leaf `Confidence level` (`1` = high, `2` = low) exists (`Infected`: `125` conf-1 / `14` conf-2; `Non-infected`: `121` conf-1 / `19` conf-2), lacking acquisition date and differing within `15_G`, `16_G`, `44_D`. |
| **Disease Severity** | **No** | Zero lesion percentage, ordinal score, or pycnidia counts exist locally. |
| **Leaf-Level Annotations** | **Partial** | Whole-leaf `_leaf*.csv` outlines exist, gated by `PARTIALLY_VERIFIED` crop offsets and unproven cross-date physical leaf identity. |
| **Pixel-Level Disease Masks** | **No** | Zero pixel-level disease/lesion masks exist; leaf outlines combine symptomatic and healthy tissue. |

---

## 6. Dataset Readiness Matrix (Categories A–G)

| Code | Category | Readiness Status | Core Evidence & Blocking Reasons |
| :---: | :--- | :--- | :--- |
| **A** | Temporal biological identity tracking | **`CONDITIONALLY READY`** | `36` `G`-side pot-sides (`Pots 13..48`) span all 4 dates with `0` genotype/treatment conflicts; pot-side level is usable if ML splits group by pot/plant, NOT by `L1/L2/L3`. `D`-side drops by `18 dpi`; `Pots 01..12` stop after `7 dpi`. |
| **B** | Leaf-level annotation correspondence | **`NOT READY`** | `0/276` leaves have verified physical leaf tracking; `35.3 px` median tray shift (max `100.9 px`), `17` non-monotonic scans, `POT21_G` swap, `POT33_G_L2` skip/reappear, and `-1 dpi` `SWIR_data` count mismatches. |
| **C** | Geometric coordinate registration | **`NOT READY`** | Only `12/264` groups (`4.5%`) pass independent validation at `PARTIALLY_VERIFIED` (`0` at `18 dpi`); `178` `AMBIGUOUS` (`67.4%`), `66` `QC_FAILED` (`25.0%`), crop offset `dc ∈ [-13, 0]` undocumented. |
| **D** | Radiometric calibration | **`NOT READY`** | `Partially available`: exposure metadata and top bright strip present, but Spectralon `SRS99` reflectance curve, panel ROI bounds, and calibration scripts/dark specs absent (`can_convert_dn_to_reflectance = False`). |
| **E** | Exploratory temporal spectral analysis | **`CONDITIONALLY READY`** | `261/264` SWIR cubes intact with uniform bands/headers; valid strictly for non-diagnostic acquisition-level QC & target drift analysis (never Raw DN disease claims). |
| **F** | Supervised leaf-level ML | **`NOT READY`** | Blocked by unresolved crop provenance (`labelled_pixel_export_allowed = False`), uncalibrated Raw DN with `~2%` inter-date drift, undated symptom confidence labels, and missing post-inoculation VNIR. |
| **G** | Pixel-level disease classification | **`NOT READY`** | Zero pixel-level disease lesion masks exist; leaf masks combine asymptomatic and symptomatic regions under pot-side inoculation labels. |

---

## 7. Generated Artifacts
- Master summary JSON: [audit_summary.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/audit_summary.json)
- Temporal biological identity matrix (`276` rows): [temporal_identity_matrix.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/temporal_identity_matrix.csv)
- Date-by-date coverage table (`5` rows): [temporal_coverage.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/temporal_coverage.csv)
- Coordinate consistency table (`264` rows): [coordinate_consistency.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/coordinate_consistency.csv)
- Calibration inventory (`5` rows): [calibration_inventory.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/calibration_inventory.csv)
- SWIR spectral QC summary (`4` dates): [spectral_qc_summary.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/spectral_qc_summary.csv)
- Audit runner: [run_multidate_audit.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/multidate/run_multidate_audit.py)
- Reusable module & tests: [wheat_septoria_multidate.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/src/datasets/wheat_septoria_multidate.py), [test_wheat_septoria_multidate.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/tests/test_wheat_septoria_multidate.py)
