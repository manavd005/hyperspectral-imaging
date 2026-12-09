# Task 7E — Grapevine Leaf-Level Spectral Analysis and Candidate Mask Validation Report

**Project:** HyperCrop Health Intelligence  
**Dataset:** Grapevine Hyperspectral Leaf Dataset (`doi:10.57745/WW7TY7`) — 8 Verified Technical POC Reflectance Cubes  
**Analysis Date (UTC):** `2026-12-08T19:50:54Z`  
**Implementation Module:** [`src/datasets/grapevine_leaf_analysis.py`](../../src/datasets/grapevine_leaf_analysis.py)  
**CLI Runner:** [`scripts/analyze_grapevine_leaf_spectra.py`](../../scripts/analyze_grapevine_leaf_spectra.py)  
**Tests:** [`tests/test_grapevine_leaf_analysis.py`](../../tests/test_grapevine_leaf_analysis.py)  
**Stage Decision:** **`CONDITIONAL GO`** (Descriptive Leaf-Level Spectral Feature Exploration Ready; Supervised Disease ML Remains **`NO-GO`** on 8-Cube POC)

---

## 1. Scope & Non-Interference Guarantee

This stage performs strictly **descriptive, label-independent exploratory leaf masking and spectral/vegetation-index summarization** over the 8 authenticated Specim IQ reflectance cubes (`(512, 512, 204)`, `float32` BIL, `397.32–1003.58 nm`).

- **No source modification:** Every cube was loaded read-only via [`verify_and_load_grapevine_reflectance_cube()`](../../src/datasets/grapevine.py) (`use_memmap=False` snapshot isolation, mandatory MD5 checksum verification), retaining all 204 bands and unclipped `R > 1.0` reflectance values.
- **No transformations applied:** No smoothing, normalization, continuum removal, or bad-band dropping was applied prior to computing summary statistics; low-SNR detector edge bands (`< 406.0 nm`, `>= 985.0 nm`, `11/204` bands) were retained and explicitly flagged.
- **No biological ground-truth leakage:** Leaf masking and glare flagging use solely spectral geometry and physical scene properties; metadata symptom/variety/plot labels (`Fdga1`, `Okga1`, `Noga1`, `Fdfe1`, `Okfe1`, `Nofe1`, `Fdga11`, `Okga6`) were never used in segmentation.
- **No supervised ML / Wheat Septoria changes:** No machine-learning models or significance tests were run; Wheat Septoria (`doi:10.57745/WVP0FJ`) workflows and `reports/grapevine_task_7d/` remain untouched.

---

## 2. Candidate 5-Class Mask Methodology & Visual QC Revision

### 2.1 Explicit Mutually-Exclusive Partition (`{0, 1, 2, 3, 4}`)

Implemented in [`build_grapevine_candidate_leaf_mask()`](../../src/datasets/grapevine_leaf_analysis.py) with `GrapevineMaskConfig`:

| Label | Class Name | Operational Definition (Exact Specim IQ Bands via `extract_band_by_wavelength`) |
| :---: | :--- | :--- |
| `0` | `background` | Non-puck, non-leaf finite pixels with `NDVI < 0.42`, `NIR (798.77 nm) < 0.27`, and `VIS_mean < 0.35`. |
| `1` | `calibration_puck` | Position-independent bright neutral target (`VIS_mean >= 0.50` and `NDVI < 0.20`, morphological closing radius `1`, `min_component >= 100 px`), dilated radius `2 px` (`NDVI < 0.35`) plus dark holder rim (`VIS_mean < 0.08` within `4 px` dilation & `NDVI < 0.45`). |
| `2` | `uncertain` | Remaining pixels outside `{0, 1, 3, 4}`: transitional leaf boundaries (`NDVI in [0.42, 0.45)`), chlorotic/reddish leaf margins with high NIR (`>= 0.27`) but `NDVI < 0.45`, dark cast tray shadows (`NDVI >= 0.42` with `NIR < 0.18`), detached small specks (`< 100 px`), or non-finite values. |
| `3` | `candidate_leaf` | `candidate_leaf_total & (~potential_specular_glare)`, where `candidate_leaf_total` requires finite bands, non-puck, `NDVI >= 0.45`, `NIR >= 0.18`, plus morphological opening (`radius=1`), closing (`radius=1`), and `min_component_size >= 100 px`. |
| `4` | `potential_specular_glare` | Pixels inside `candidate_leaf_total` exhibiting either `>= 3` interior calibrated bands (`410.0 <= lambda < 985.0 nm`) with `R > 1.0`, or broadband highlight (`VIS_mean >= 0.35` and `NIR >= 0.90`). Isolating interior bands prevents false glare flags from detector edge-band noise (`>= 985 nm`). |

Selected Specim IQ nearest bands within `tolerance_nm = 20.0`: Blue `449.35 nm` (`b18`), Green `548.55 nm` (`b52`), Red `663.81 nm` (`b91`), Red-Edge `705.57 nm` (`b105`), NIR `798.77 nm` (`b136`), PRI `530.96 nm` (`b46`) & `569.12 nm` (`b59`).

### 2.2 Documented v1 -> v2 Mask Revision After Visual Inspection

- **v1 Defect Observed:** Initial config used `background_nir_max = 0.16` derived from top-row tray sampling (`rows 0:16`, max NIR `0.151`). Visual inspection of the v1 6-panel diagnostics and `00_eight_sample_mask_comparison.png` revealed that the halogen lamp gradient lifts pure lower-tray NIR into `0.16–0.2663` (`bot_max` across the 8 cubes: `0.2362` on `Noga1` to `0.2663` on `Fdga11`) while tray `NDVI` stays `< 0.42` and `VIS_mean < 0.35`. This caused `38.08%–46.44%` of each cube (bottom tray) to fall into `uncertain` instead of `background`.
- **v2 Fix Applied & Validated:** `background_nir_max` was raised to `0.27` in `GrapevineMaskConfig` while retaining `leaf_ndvi_min = 0.45` and `leaf_nir_min = 0.18`. Re-inspection of [`00_eight_sample_mask_comparison.png`](figures/00_eight_sample_mask_comparison.png) and the per-sample 6-panel overlays ([`Fdga11`](figures/per_sample_panels/Fdga11_2020-09-10_075_6panel.png), [`Noga1`](figures/per_sample_panels/Noga1_2020-09-10_018_6panel.png), [`Fdga1`](figures/per_sample_panels/Fdga1_2020-09-10_003_6panel.png)) confirms:
  - Bottom-tray gradient is cleanly absorbed into `background` (`70.44%–86.32%`).
  - Reddish/chlorotic leaf margins on `Noga1` (`NDVI 0.35–0.45`, high `NIR ~ 0.55 >= 0.27`) and curled-leaf cast shadows on tray remain conservatively isolated in `uncertain` (`1.04%–2.95%`).
  - `calibration_puck` (`0.91%–1.05%`) tracks the Spectralon puck + dark housing cleanly, even where the `Fdga11` petiole abuts the puck rim.
  - `candidate_leaf_total` achieves **`1` connected component (`100.0%` largest component fraction)** on **all `8/8` cubes**.

---

## 3. Pixel Counts & 5-Class Spatial Summary (All 8 Cubes, `262,144` px each)

Source: [`candidate_mask_summary.csv`](candidate_mask_summary.csv)

| `image_id` | Directory | Variety / Location / Symptom | `candidate_leaf_total` (px / %) | `candidate_leaf` Non-Glare (px / %) | `potential_specular_glare` (px / % leaf) | `calibration_puck` (px / %) | `background` (px / %) | `uncertain` (px / %) | Leaf Conn. Comp. |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | `2020-09-10_003` | Gamay / Couffouleux / *flavescence dorée* | 69,052 (26.34%) | 66,395 (25.33%) | 2,657 (3.85%) | 2,528 (0.96%) | 184,644 (70.44%) | 5,920 (2.26%) | 1 (100.0%) |
| `Okga1` | `2020-09-10_013` | Gamay / Couffouleux / *healthy* | 59,948 (22.87%) | 59,336 (22.63%) | 612 (1.02%) | 2,534 (0.97%) | 196,746 (75.05%) | 2,916 (1.11%) | 1 (100.0%) |
| `Noga1` | `2020-09-10_018` | Gamay / Couffouleux / *water stress* | 66,966 (25.55%) | 66,842 (25.50%) | 124 (0.19%) | 2,696 (1.03%) | 184,737 (70.47%) | 7,745 (2.95%) | 1 (100.0%) |
| `Fdfe1` | `2020-09-10_028` | Fer / Couffouleux / *flavescence dorée* | 31,482 (12.01%) | 31,478 (12.01%) | 4 (0.01%) | 2,700 (1.03%) | 223,154 (85.13%) | 4,808 (1.83%) | 1 (100.0%) |
| `Okfe1` | `2020-09-10_038` | Fer / Couffouleux / *healthy* | 33,593 (12.81%) | 33,539 (12.79%) | 54 (0.16%) | 2,652 (1.01%) | 222,942 (85.05%) | 2,957 (1.13%) | 1 (100.0%) |
| `Nofe1` | `2020-09-10_043` | Fer / Couffouleux / *water stress* | 30,374 (11.59%) | 30,374 (11.59%) | 0 (0.00%) | 2,762 (1.05%) | 226,291 (86.32%) | 2,717 (1.04%) | 1 (100.0%) |
| `Fdga11` | `2020-09-10_075` | Gamay / Rabastens / *flavescence dorée* | 32,296 (12.32%) | 27,426 (10.46%) | 4,870 (15.08%) | 2,374 (0.91%) | 220,362 (84.06%) | 7,112 (2.71%) | 1 (100.0%) |
| `Okga6` | `2020-09-10_084` | Gamay / Rabastens / *healthy* | 35,203 (13.43%) | 34,376 (13.11%) | 827 (2.35%) | 2,398 (0.91%) | 221,767 (84.60%) | 2,776 (1.06%) | 1 (100.0%) |

---

## 4. Specular Glare Assessment

Source: [`glare_assessment.csv`](glare_assessment.csv), Figure [`04_leaf_glare_vs_noglare_grid.png`](figures/04_leaf_glare_vs_noglare_grid.png)

| `image_id` | Glare Pixels (`%` of Leaf) | Glare Mean VIS (`450–680 nm`) | Glare Mean Interior (`406–985 nm`) | Glare Peak-Band Mean | Leaf NIR Mean (`all`) | Leaf NIR Mean (`excl. glare`) | NIR Shift (`all - excl`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga11` | 4,870 (`15.08%`) | 0.1542 | 0.5395 | 1.0700 | 0.7564 | 0.7168 | `+0.0396` |
| `Fdga1` | 2,657 (`3.85%`) | 0.1322 | 0.5398 | 1.0615 | 0.7483 | 0.7383 | `+0.0100` |
| `Okga6` | 827 (`2.35%`) | 0.1751 | 0.5302 | 1.0402 | 0.7746 | 0.7700 | `+0.0046` |
| `Okga1` | 612 (`1.02%`) | 0.1529 | 0.5215 | 1.0419 | 0.6585 | 0.6553 | `+0.0032` |
| `Noga1` | 124 (`0.19%`) | 0.1984 | 0.5616 | 1.0203 | 0.6281 | 0.6275 | `+0.0006` |
| `Okfe1` | 54 (`0.16%`) | 0.1396 | 0.5201 | 1.0352 | 0.7502 | 0.7498 | `+0.0004` |
| `Fdfe1` | 4 (`0.01%`) | 0.1534 | 0.5363 | 1.0095 | 0.6937 | 0.6937 | `+0.0000` |
| `Nofe1` | 0 (`0.00%`) | — | — | — | 0.6463 | 0.6463 | `0.0000` |

**Interpretation:**
- On **4 of 8 cubes** (`Nofe1`, `Fdfe1`, `Okfe1`, `Noga1`), potential specular glare affects `< 0.2%` of leaf pixels (`<= 0.0006` NIR mean shift).
- On **`Fdga11`** (severely curled Gamay leaf), BRDF specular ridges account for `15.08%` (`4,870` px) of leaf area, elevating candidate-leaf mean NIR by `+0.0396` (`0.7564` vs `0.7168`; at `798.77 nm`: `0.7371` vs `0.6970`), and on **`Fdga1`** by `+0.0100`.
- Notice that `R > 1.0` pixels are **physically valid BRDF specular geometry** relative to the `40%` Spectralon (`SRS-40-010`) diffuse calibration panel, not sensor clipping, and are retained unclipped in `candidate_leaf_all` with an explicit parallel `candidate_leaf_excluding_glare_exploratory` sensitivity mask.

---

## 5. Descriptive Spectral Statistics (`candidate_leaf_all` vs `full_scene` & `excl_glare`)

Source: [`per_sample_leaf_spectral_statistics.csv`](per_sample_leaf_spectral_statistics.csv) (`6,324` rows covering all `204` bands across subsets; `11/204` edge bands flagged per subset per cube: `b0–b3` at `397.32–405.97 nm` [`blue_edge_lt_406nm`] and `b197–b203` at `985.05–1003.58 nm` [`nir_edge_ge_985nm`]). Figures: [`01_leaf_mean_spectra_all_samples.png`](figures/01_leaf_mean_spectra_all_samples.png), [`02_leaf_median_spectra_all_samples.png`](figures/02_leaf_median_spectra_all_samples.png), [`03_leaf_mean_iqr_grid.png`](figures/03_leaf_mean_iqr_grid.png), [`05_full_scene_vs_leaf_mean_grid.png`](figures/05_full_scene_vs_leaf_mean_grid.png).

### Key Interior Calibrated Wavelength Means (`candidate_leaf_all`, unclipped)

| `image_id` | Symptom | Green `548.55 nm` (`b52`) | Red `663.81 nm` (`b91`) | Red-Edge `705.57 nm` (`b105`) | NIR `798.77 nm` (`b136`, Leaf) | NIR `798.77 nm` (`Excl. Glare`) | NIR `798.77 nm` (`Full Scene`) | Edge `397.32 nm` (`b0` ⚠️) | Edge `1003.58 nm` (`b203` ⚠️) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | *flavescence dorée* | 0.0723 | 0.1040 | 0.4776 | 0.7411 | 0.7309 | 0.3221 | 0.1624 | 0.6741 |
| `Okga1` | *healthy* | 0.1615 | 0.0643 | 0.2400 | 0.6512 | 0.6480 | 0.2831 | 0.1395 | 0.5917 |
| `Noga1` | *water stress* | 0.0701 | 0.1163 | 0.3647 | 0.5831 | 0.5824 | 0.2807 | 0.1383 | 0.5965 |
| `Fdfe1` | *flavescence dorée* | 0.0642 | 0.0707 | 0.3675 | 0.6933 | 0.6933 | 0.2331 | 0.1362 | 0.5948 |
| `Okfe1` | *healthy* | 0.1745 | 0.0672 | 0.2585 | 0.7455 | 0.7451 | 0.2449 | 0.1428 | 0.6390 |
| `Nofe1` | *water stress* | 0.0620 | 0.0880 | 0.3981 | 0.6404 | 0.6404 | 0.2267 | 0.1286 | 0.5590 |
| `Fdga11` | *flavescence dorée* | 0.0827 | 0.1027 | 0.4401 | 0.7371 | 0.6970 | 0.2389 | 0.1393 | 0.6919 |
| `Okga6` | *healthy* | 0.2123 | 0.0861 | 0.3016 | 0.7662 | 0.7615 | 0.2507 | 0.1481 | 0.6917 |

- **Full-scene vs. Leaf-level contrast:** Full-scene NIR (`798.77 nm`) ranges from `0.2267–0.3221`, severely damped by `70.4%–86.3%` tray background pixels compared to genuine leaf NIR (`0.5831–0.7662`).
- **Detector edge artifact (`>= 985 nm` & `< 406 nm`):** All 8 spectra display an artificial sharp uptick around `988–1000 nm` followed by an abrupt drop at `1003.58 nm` (`0.559–0.692`), confirming why edge bands are kept flagged (`is_flagged_edge_band=True`) and excluded from multi-band glare checks.

---

## 6. Per-Sample Vegetation Index Summary (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`; `NDWI` Unavailable)

Source: [`per_sample_leaf_index_statistics.csv`](per_sample_leaf_index_statistics.csv) (`100.0%` finite valid pixels inside masks; `NDWI` remains `Unavailable` on all subsets because Specim IQ ends at `1003.58 nm`, lacking SWIR `~1240 nm`).

### Mean ± Std (Median) on `candidate_leaf_all` [`excl_glare` where shifted `> 0.001`]

| `image_id` | Symptom (Variety) | Dualex Chl / NBI | `NDVI` | `NDRE` | `GNDVI` | `SAVI` | `PRI` | `NDWI` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | FD (Gamay) | 13.06 / 3.50 | 0.756 ± 0.063 (0.768) | 0.219 ± 0.054 (0.211) | 0.827 ± 0.064 (0.842) | 0.703 ± 0.084 (0.720) `[0.700 excl]` | -0.001 ± 0.027 (+0.004) | Unavailable |
| `Okga1` | Healthy (Gamay) | 32.48 / 10.55 | 0.824 ± 0.052 (0.830) | 0.469 ± 0.057 (0.467) | 0.609 ± 0.051 (0.609) | 0.709 ± 0.103 (0.744) `[0.708 excl]` | +0.010 ± 0.019 (+0.009) | Unavailable |
| `Noga1` | Water Stress (Gamay) | 18.60 / 5.27 | 0.676 ± 0.102 (0.687) | 0.245 ± 0.063 (0.250) | 0.790 ± 0.084 (0.808) | 0.574 ± 0.103 (0.578) | -0.043 ± 0.046 (-0.040) | Unavailable |
| `Fdfe1` | FD (Fer) | 19.32 / 5.11 | 0.815 ± 0.060 (0.829) | 0.309 ± 0.059 (0.317) | 0.835 ± 0.053 (0.845) | 0.724 ± 0.109 (0.755) | -0.019 ± 0.038 (-0.013) | Unavailable |
| `Okfe1` | Healthy (Fer) | 34.28 / 10.23 | 0.832 ± 0.048 (0.839) | 0.482 ± 0.047 (0.492) | 0.618 ± 0.037 (0.625) | 0.768 ± 0.082 (0.788) | +0.015 ± 0.015 (+0.018) | Unavailable |
| `Nofe1` | Water Stress (Fer) | 15.84 / 4.06 | 0.764 ± 0.087 (0.794) | 0.237 ± 0.055 (0.249) | 0.825 ± 0.045 (0.832) | 0.671 ± 0.085 (0.693) | -0.071 ± 0.038 (-0.067) | Unavailable |
| `Fdga11` | FD (Gamay, Rabastens) | 14.13 / 3.83 | 0.763 ± 0.079 (0.776) `[0.769 excl]` | 0.262 ± 0.055 (0.253) `[0.266 excl]` | 0.813 ± 0.086 (0.832) `[0.825 excl]` | 0.696 ± 0.106 (0.732) `[0.687 excl]` | -0.031 ± 0.054 (-0.018) | Unavailable |
| `Okga6` | Healthy (Gamay, Rabastens) | 32.44 / 8.90 | 0.799 ± 0.056 (0.803) | 0.436 ± 0.047 (0.442) | 0.568 ± 0.040 (0.569) | 0.748 ± 0.076 (0.769) | +0.013 ± 0.019 (+0.015) | Unavailable |

**Descriptive Pattern Notes (Strictly Non-Causal):**
- **Glare sensitivity of indices:** Normalized-difference indices (`NDVI`, `NDRE`, `GNDVI`, `PRI`) are largely ratio-compensated against specular gain (`<= 0.012` mean shift even on `Fdga11`), whereas `SAVI` drops (`0.6964 -> 0.6871` on `Fdga11`) when specular pixels are removed due to its fixed `+ 0.5` denominator offset.
- **Red-edge & pigment observations within these 8 cubes:** The `3` `healthy` leaves (`Okga1`, `Okfe1`, `Okga6`, Dualex Chl `32.4–34.3`) show lower `705.57 nm` reflectance (`0.240–0.302`), higher `NDRE` (`0.436–0.482`), higher green `548.55 nm` reflectance (`0.162–0.212`, yielding lower `GNDVI 0.568–0.618`), and positive `PRI` (`+0.010 to +0.015`), compared to both `flavescence dorée` (`Fdga1`, `Fdfe1`, `Fdga11`) and `water stress` (`Noga1`, `Nofe1`) leaves, which overlap closely with one another (`NDRE 0.219–0.309`, negative `PRI -0.001 to -0.071`, `GNDVI 0.790–0.835`, elevated `~635 nm` visible shoulder). Note how closely **water stress mimics flavescence dorée** in single-leaf broad visible/red-edge shifts across these 8 cubes.

---

## 7. Scientific Limitations & Guardrails

1. **Extreme Small-Sample Confounding (`n = 8` total):** Each `(plot_location, variety, symptom)` cell has `n = 1` leaf (`Rabastens` contains only `Fdga11` and `Okga6`; `Couffouleux` contains `Fdga1`, `Okga1`, `Noga1`, `Fdfe1`, `Okfe1`, `Nofe1`). Location, cultivar, leaf age, petiole/vein orientation, specular glare, and stress condition are fully confounded.
2. **Abiotic vs. Biotic Confounding:** In these 8 cubes, `water stress` (`Noga1`, `Nofe1`) exhibits spectral/red-edge/PRI shifts overlapping strongly with `flavescence dorée` (`Fdga1`, `Fdfe1`, `Fdga11`). Nothing in these observations isolates a specific disease signature.
3. **Unknown Plant-Level Pseudoreplication:** `vine_plant_id` is absent from `description-2.tab`, precluding plant-level leakage controls if additional cubes were ever aggregated without auxiliary field logs.
4. **Leaf-Level Labels Only:** `description-2.tab` records whole-leaf symptom category and scalar Dualex spot means—not pixel-level lesion masks, severity scores, or PCR confirmation.
5. **No Radiometric Calibration Beyond Publisher SRS-40-010 & Unclipped Edge Artifacts:** Detector noise `< 406 nm` and `>= 985 nm` stays elevated, and `NDWI` cannot be measured (`max 1003.58 nm`).

---

## 8. Final Verification Decision

- **Overall Task 7E Decision:** **`CONDITIONAL GO`**
  1. The label-independent 5-class candidate leaf mask cleanly isolates `100.0%` single-component leaves across all `8/8` cubes, separates the `40%` Spectralon calibration puck (`0.91%–1.05%`), keeps cast shadows/transitional borders in `uncertain` (`1.04%–2.95%`), eliminates the `~2.1×–3.1×` tray background NIR dilution seen in full-scene averages, and quantifies BRDF specular glare (`0.00%–15.08%`).
  2. Outputs in `reports/grapevine_task_7e/` are reproducible, non-destructive, and ready to support descriptive spectral/feature exploration (for example, exploratory derivative/PCA or glare-sensitivity feature checks on the 8-cube POC if explicitly authorized).
  3. **Supervised Disease ML Remains `NO-GO`** on the 8-cube subset (small sample size, missing `vine_plant_id`, confounded stress/location/variety factors, and no pixel-level disease labels).
