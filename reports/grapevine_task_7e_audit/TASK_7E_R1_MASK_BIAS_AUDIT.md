# TASK 7E-R1 — Candidate Leaf Mask Bias and Robustness Audit Report

**Project:** HyperCrop Health Intelligence  
**Target Audited:** Task 7E Candidate Leaf Mask ([`src/datasets/grapevine_leaf_analysis.py`](../../src/datasets/grapevine_leaf_analysis.py), [`scripts/analyze_grapevine_leaf_spectra.py`](../../scripts/analyze_grapevine_leaf_spectra.py), and [`reports/grapevine_task_7e/`](../grapevine_task_7e/TASK_7E_LEAF_SPECTRAL_REPORT.md))  
**Dataset:** 8 Verified Grapevine POC Cubes (`doi:10.57745/WW7TY7`)  
**Audit Date (UTC):** `2026-12-08`  
**Audit Decision:** **`CONDITIONAL ACCEPTANCE — ADDITIONAL VALIDATION REQUIRED`**

---

## Executive Summary

An independent, non-destructive verification audit of the Task 7E 5-class mask (`v2` configuration with `leaf_ndvi_min = 0.45`, `leaf_nir_min = 0.18`, `background_nir_max = 0.27`) confirms strong technical spatial integrity (`1` single connected leaf component / `100.0%` largest-component capture on all `8/8` cubes, clean puck/housing isolation `0.91%–1.05%`, zero bottom-tray gradient contamination `70.44%–86.32%` background, and physically defensible multi-band specular glare separation).

However, **quantified spatial-spectral evidence demonstrates real symptom/discolouration-dependent exclusion inside `uncertain` (`label == 2`)**:
- In both **`Noga1` (`water stress`)** and **`Nofe1` (`water stress`)**, **`39.74%` (`3,078` px)** and **`39.90%` (`1,084` px)** of all `uncertain` pixels exhibit high leaf-level NIR (`>= 0.27`, median `0.593–0.602`) paired with strong red-orange reflectance (`Red/Green` median ratio `2.86–3.06`, `Red 663.8 nm` median `0.261–0.268`), including **`1,893` enclosed interior holes in `Noga1`** and **`324` enclosed interior holes in `Nofe1`** (`Red/Green = 4.10`, median NIR `0.632`) inside the leaf silhouette.
- **`Fdga1`** and **`Fdga11`** (*flavescence dorée*) exclude **`371` (`6.27%`)** and **`332` (`4.67%`)** high-NIR (`median 0.702 / 0.601`), high-red (`Red/Green = 3.66 / 2.38`) marginal/hole pixels, whereas healthy **`Okfe1`** excludes only **`13` (`0.44%`)** and **`Fdfe1`** excludes **`43` (`0.89%`)** (while healthy **`Okga1`** excludes **`596` dark self-shadow fold pixels** inside the leaf due to `NIR = 0.157 < 0.18` despite high `NDVI = 0.888`).
- Naively lowering `leaf_ndvi_min` to `0.35` with `leaf_nir_min = 0.18` recovers those red leaf spots (`Noga1 +2,468 px / +3.69%`, `Nofe1 +1,218 px / +4.01%`) **but causes cast-shadow / elevated-NIR tray boundary bleed** on **`Fdga11`** (`+1,563 px / +4.84%`, shifting NIR down `-0.0214` and NDVI `-0.0172`) and **`Okga6`** (`+1,186 px / +3.37%`, introducing a 2nd disconnected component).

Therefore, the current mask is **not rejected** for coarse whole-leaf exploratory descriptive statistics already reported in Task 7E, **nor unconditionally accepted** for stress/discolouration or lesion-level quantification without explicit NIR-guarded red-leaf recovery validation and expanded regression tests.

---

## 1. Implementation Trace: Exact Precedence, Overlapping Conditions & Morphology

In [`build_grapevine_candidate_leaf_mask()`](../../src/datasets/grapevine_leaf_analysis.py), pixels are assigned strictly in sequential precedence order:

1. **Feature Extraction:** Selects nearest bands within `tolerance_nm = 20.0` (`Blue 449.35`, `Green 548.55`, `Red 663.81`, `NIR 798.77 nm`), computes `ndvi_map = (NIR - Red) / (NIR + Red)` and `vis_mean = (Blue + Green + Red) / 3.0`, and defines `finite_core = isfinite(vis_mean) & isfinite(NIR) & isfinite(NDVI)`.
2. **Precedence 1 — `calibration_puck` (`label 1`):**
   - `puck_seed = finite_core & (vis_mean >= 0.50) & (NDVI < 0.20)`.
   - `refine_mask_morphology(apply_opening=False, apply_closing=True, closing_radius=1, min_component_size=100)`.
   - Expanded by `binary_dilation(iterations=2) & finite_core & (NDVI < 0.35)` plus dark holder ring `binary_dilation(iterations=4) & finite_core & (vis_mean < 0.08) & (NDVI < 0.45)`.
   - **Invariant:** Locked first; leaf morphology in Step 3 is explicitly masked by `& (~calibration_puck)`. Overlaps near petioles touching the puck rim (e.g., `Fdga11`) strictly resolve to `calibration_puck`.
3. **Precedence 2 — `candidate_leaf_total` (`labels {3, 4}`):**
   - `leaf_spectral = finite_core & (~calibration_puck) & (NDVI >= leaf_ndvi_min [0.45]) & (NIR >= leaf_nir_min [0.18])`.
   - Refined by [`refine_mask_morphology()`](../../src/vegetation/masking.py): `opening(disk(1))` (cross-shaped radius-1 structuring element, trims 1-px serration tips & single-pixel bridges), `closing(disk(1))` (fills 1-px interior pinholes if spectrally surrounded), `remove_small_objects(min_size=100)`, then `& (~calibration_puck)`.
4. **Precedence 3 — `potential_specular_glare` (`label 4`) vs `candidate_leaf` (`label 3`):**
   - Evaluated strictly inside `candidate_leaf_total`. True if **either** `>= 3` interior bands in `[410.0, 985.0) nm` exceed `1.0`, **or** `vis_mean >= 0.35 & NIR >= 0.90`.
5. **Precedence 4 — `background` (`label 0`) vs `uncertain` (`label 2`, Complement Fallback):**
   - Evaluated on `remaining = ~(calibration_puck | candidate_leaf_total)`:
     `background = remaining & finite_core & (NDVI < 0.42) & (NIR < 0.27) & (vis_mean < 0.35)`.
   - **Critical Overlap Note:** Any pixel failing `candidate_leaf_total` (including `1`-px leaf teeth stripped by `opening(1)`, tiny fragments `< 100` px, low-NDVI `>= 0.42` cast shadows, OR high-NIR `>= 0.27` red leaf tissue) drops into `uncertain = remaining & (~background)`. Conversely, in sensitivity tests where `leaf_ndvi_min` is lowered below `background_ndvi_max` (`0.42`), Precedence 2 captures `NDVI in [0.35, 0.42)` & `NIR >= 0.18` *before* `background` is evaluated.

Parity check verified `100%` bit-for-bit equality (`np.array_equal`) between saved [`reports/grapevine_task_7e/masks/*.npz`](../grapevine_task_7e/masks/) and [`build_grapevine_candidate_leaf_mask()`](../../src/datasets/grapevine_leaf_analysis.py) across all 8 cubes.

---

## 2. Uncertain-Pixel & Symptom-Dependent Exclusion Audit

Supporting CSVs: [`uncertain_region_audit.csv`](uncertain_region_audit.csv), [`uncertain_spectral_comparison.csv`](uncertain_spectral_comparison.csv).

### 2.1 Topological & Spectral Decomposition of `uncertain` Pixels Across All 8 Cubes

Using 8-connected adjacency and `scipy.ndimage.binary_fill_holes(candidate_leaf_total)` to separate **enclosed interior leaf holes** from **adjacent exterior margins/cast shadows** and **detached fragments**:

| `image_id` | Symptom (Variety) | `uncertain` Total (`%` img) | Enclosed Interior Holes (`%` unc) | Adj. Exterior Margin/Shadow (`%` unc) | Detached (`%` unc) | High-NIR Leaf-Like (`NIR >= 0.27`, `%` unc) | Low-NIR Cast/Self Shadow (`NIR < 0.18, NDVI >= 0.42`, `%` unc) | Mod. NIR / Morph / Edge |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | FD (Gamay) | 5,920 (2.26%) | 22 (0.37%) | 5,898 (99.63%) | 0 | **371 (6.27%)** | 5,386 (90.98%) | 163 |
| `Okga1` | Healthy (Gamay) | 2,916 (1.11%) | **596 (20.44%)** | 2,318 (79.49%) | 2 | 62 (2.13%) | 2,674 (91.70%) | 180 |
| `Noga1` | Water stress (Gamay) | 7,745 (2.95%) | **1,893 (24.44%)** | 5,852 (75.56%) | 0 | **3,078 (39.74%)** | 4,375 (56.49%) | 292 |
| `Fdfe1` | FD (Fer) | 4,808 (1.83%) | 10 (0.21%) | 4,798 (99.79%) | 0 | 43 (0.89%) | 4,660 (96.92%) | 105 |
| `Okfe1` | Healthy (Fer) | 2,957 (1.13%) | 4 (0.14%) | 2,931 (99.12%) | 22 | 13 (0.44%) | 2,799 (94.66%) | 145 |
| `Nofe1` | Water stress (Fer) | 2,717 (1.04%) | **324 (11.92%)** | 2,393 (88.08%) | 0 | **1,084 (39.90%)** | 1,555 (57.23%) | 78 |
| `Fdga11` | FD (Gamay) | 7,112 (2.71%) | 150 (2.11%) | 6,936 (97.53%) | 26 | **332 (4.67%)** | 6,601 (92.81%) | 179 |
| `Okga6` | Healthy (Gamay) | 2,776 (1.06%) | 162 (5.84%) | 2,600 (93.66%) | 14 | 280 (10.09%) | 2,381 (85.77%) | 115 |

### 2.2 Spectral Signatures of Excluded Subsets vs. Candidate Leaf (`uncertain_spectral_comparison.csv`)

| `image_id` | Subset | Count | Median `Green 549` | Median `Red 635` | Median `Red 664` | `Red/Green` Ratio | Median `NIR 799` | Median `NDVI` | Physical / Spatial Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Noga1` | `candidate_leaf_total` | 66,966 | 0.0664 | 0.1315 | 0.1125 | 1.69 | 0.5759 | 0.6875 | Whole leaf baseline |
| `Noga1` | `unc_high_nir_ge27` | 3,078 | 0.0925 | **0.2503** | **0.2683** | **2.86** | **0.5935** | 0.3783 | **Genuine bright-red internal blotches & leaf lobes** |
| `Noga1` | `unc_interior_holes` | 1,893 | 0.0877 | 0.1633 | 0.1888 | 1.81 | 0.4429 | 0.4377 | Enclosed red patches (`~85%`) + minor dark fold (`~15%`) |
| `Noga1` | `unc_low_nir_shadow` | 4,375 | 0.0074 | 0.0118 | 0.0114 | 1.39 | **0.0502** | 0.6284 | Genuine dark cast tray shadow (right/top edges) |
| `Nofe1` | `candidate_leaf_total` | 30,374 | 0.0607 | 0.1290 | 0.0768 | 1.29 | 0.6487 | 0.7940 | Whole leaf baseline |
| `Nofe1` | `unc_high_nir_ge27` | 1,084 | 0.0813 | **0.2817** | **0.2614** | **3.06** | **0.6021** | 0.3960 | **Genuine red blotches & left-margin lobes** |
| `Nofe1` | `unc_interior_holes` | 324 | 0.0688 | **0.2996** | **0.2713** | **4.10** | **0.6325** | 0.4045 | **Pure enclosed bright-red leaf tissue (`100%` genuine leaf)** |
| `Fdga1` | `unc_high_nir_ge27` | 371 | 0.0824 | **0.2607** | **0.3216** | **3.66** | **0.7022** | 0.3729 | **Bright-red serration tips (upper-left lobes) + 22 interior px** |
| `Fdga11` | `unc_high_nir_ge27` | 332 | 0.0975 | **0.2165** | **0.2728** | **2.38** | **0.6007** | 0.3869 | **Red leaf blotches/tears (`150` enclosed holes + margins)** |
| `Okga1` | `unc_interior_holes` | 596 | 0.0270 | 0.0118 | 0.0090 | 0.33 | **0.1565** | **0.8883** | **Deeply self-shadowed lower-right healthy green leaf fold (`NIR < 0.18`)** |
| `Okga6` | `unc_high_nir_ge27` | 280 | 0.1642 | 0.2065 | 0.2177 | 1.29 | 0.4494 | 0.3559 | Petiole-base necrotic/red spots (`162` enclosed) + puck halo |
| `Fdfe1` | `unc_low_nir_shadow` | 4,660 | 0.0071 | 0.0094 | 0.0084 | 1.11 | **0.0500** | 0.6893 | Dark cast shadow on tray right of curled `Fer` blade (`96.9%` of unc) |

**Key Audit Finding:** Excluded `uncertain` pixels divide sharply into two physically distinct populations:
1. **Cast shadows on tray (`56.5%–96.9%` of `uncertain`, `NIR median 0.050–0.066`):** Correctly excluded from leaf spectra (`< 1/10th` leaf NIR).
2. **Genuine discoloured/red leaf tissue (`NIR >= 0.27`, `median 0.45–0.70`):** Strongly enriched in **`Noga1` (`39.74%` of unc = `3,078` px)**, **`Nofe1` (`39.90%` = `1,084` px)**, and red lobes of **`Fdga1` (`371` px)** and **`Fdga11` (`332` px)**, vs. `< 1%` in **`Fdfe1` (`43` px)** and **`Okfe1` (`13` px)**. Notice `Nofe1`/`Noga1` (**water stress**) show the *highest* symptom-like exclusion fraction here because red anthocyanin/pigment blotches elevate `635–664 nm` reflectance strongly enough to depress pixel `NDVI` into `0.25–0.44` while cellular NIR scattering remains intact (`0.58–0.70`). Meanwhile, healthy `Okga1`'s `596` interior pixels show the opposite mechanism: pure illumination self-shadow (`NDVI = 0.888`, `NIR = 0.157 < 0.18`).

---

## 3. Offline Threshold Sensitivity Analysis

Supporting CSVs: [`threshold_sensitivity_summary.csv`](threshold_sensitivity_summary.csv), [`threshold_sensitivity_indices.csv`](threshold_sensitivity_indices.csv), Figure [`02_threshold_sensitivity_summary.png`](figures/02_threshold_sensitivity_summary.png).

### 3.1 `leaf_ndvi_min` Sweep (`0.35`, `0.40`, `0.45 [Current]`, `0.50`; fixed `leaf_nir_min = 0.18`, `background_nir_max = 0.27`)

| `image_id` | `0.35` Pixels (`Delta %` / `CC`) | `0.40` Pixels (`Delta %` / `CC`) | `0.45` Current (`%` img / `CC`) | `0.50` Pixels (`Delta %` / `CC`) | Max Interior Mean Spec Shift (`0.35` / `0.40` / `0.50`) | Delta Mean `NDVI` (`0.35` / `0.40` / `0.50`) | Delta Mean `SAVI` (`0.35` / `0.40` / `0.50`) | Delta Mean `PRI` (`0.35` / `0.40` / `0.50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | 69,924 (`+1.26%` / 1) | 69,381 (`+0.48%` / 1) | 69,052 (26.34% / 1) | 68,540 (`-0.74%` / 1) | 0.0061 / 0.0021 / 0.0024 | -0.0045 / -0.0016 / +0.0020 | -0.0057 / -0.0020 / +0.0024 | +0.0001 / -0.0000 / +0.0001 |
| `Okga1` | 60,454 (`+0.84%` / 1) | 60,200 (`+0.42%` / 1) | 59,948 (22.87% / 1) | 59,718 (`-0.38%` / 1) | 0.0037 / 0.0018 / 0.0014 | -0.0036 / -0.0017 / +0.0013 | -0.0040 / -0.0019 / +0.0016 | -0.0001 / -0.0000 / +0.0000 |
| `Noga1` | 69,434 (`+3.69%` / 1) | 68,474 (`+2.25%` / 1) | 66,966 (25.55% / 1) | 63,523 (`-5.14%` / **2**) | 0.0042 / 0.0025 / 0.0050 | **-0.0095** / -0.0055 / **+0.0107** | -0.0079 / -0.0044 / +0.0081 | -0.0005 / -0.0005 / +0.0015 |
| `Fdfe1` | 31,848 (`+1.16%` / 1) | 31,659 (`+0.56%` / 1) | 31,482 (12.01% / 1) | 31,301 (`-0.57%` / 1) | 0.0053 / 0.0025 / 0.0021 | -0.0048 / -0.0022 / +0.0019 | -0.0056 / -0.0026 / +0.0023 | +0.0002 / +0.0001 / -0.0001 |
| `Okfe1` | 34,039 (`+1.33%` / 1) | 33,786 (`+0.57%` / 1) | 33,593 (12.81% / 1) | 33,410 (`-0.54%` / 1) | 0.0071 / 0.0031 / 0.0028 | -0.0057 / -0.0023 / +0.0020 | -0.0071 / -0.0030 / +0.0027 | -0.0002 / -0.0001 / +0.0001 |
| `Nofe1` | 31,592 (`+4.01%` / 1) | 30,984 (`+2.01%` / 1) | 30,374 (11.59% / 1) | 29,715 (`-2.17%` / 1) | 0.0054 / 0.0029 / 0.0032 | **-0.0141** / -0.0067 / +0.0064 | **-0.0126** / -0.0059 / +0.0053 | -0.0005 / -0.0004 / +0.0008 |
| `Fdga11` | 33,859 (`+4.84%` / 1) | 32,782 (`+1.50%` / 1) | 32,296 (12.32% / 1) | 32,001 (`-0.91%` / 1) | **0.0220** / 0.0064 / 0.0028 | **-0.0172** / -0.0050 / +0.0026 | **-0.0210** / -0.0062 / +0.0030 | +0.0012 / +0.0001 / +0.0002 |
| `Okga6` | 36,389 (`+3.37%` / **2**) | 35,477 (`+0.78%` / 1) | 35,203 (13.43% / 1) | 34,999 (`-0.58%` / 1) | **0.0178** / 0.0038 / 0.0027 | **-0.0135** / -0.0029 / +0.0019 | **-0.0168** / -0.0037 / +0.0025 | -0.0004 / -0.0002 / +0.0002 |

- **Robustness of `NDRE`, `GNDVI`, `PRI`, and Medians:** Across **`0.40` vs `0.45`**, median `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI` change by **`<= 0.0040`** across all 8 cubes (`max interior mean spectrum shift <= 0.0064`), and across **`0.35` vs `0.45`**, `PRI` mean/median changes remain `<= 0.0028`, while `NDRE` mean changes remain `<= 0.0056`.
- **Two Failure Regimes Exposed at the Extremes:**
  - Raising to `0.50` fragments `Noga1` (`2` components, `-3,443 px / -5.14%` area lost, mean NDVI artificially inflated by `+0.0107`) — worsening symptom censoring!
  - Lowering to `0.35` (at `NIR >= 0.18`) recovers red leaf blotches in `Noga1`/`Nofe1` **but** triggers `0.018–0.022` interior spectral drop and `2` disconnected components (`Okga6`, `98.91%`) because **elevated-NIR right-side tray/cast-shadow edges** (`0.18 <= NIR < 0.27`, `NDVI ~ 0.35–0.41`) cross into `candidate_leaf_total` on `Fdga11` and `Okga6`!

### 3.2 `leaf_nir_min` (`0.12`, `0.18`, `0.25`, `0.28`) & `background_nir_max` (`0.16`, `0.24`, `0.27`, `0.32`) Sensitivity

- **`leaf_nir_min` Sweep (`at leaf_ndvi_min = 0.45`):**
  - Raising `leaf_nir_min` to **`0.25` or `0.28`** hurts coverage on dark/folded leaf tissue: splits **`Okga1`** (`2` components, `-2,811 px / -4.69%` at `0.28`, `+0.0212` interior shift) and **`Fdga11`** (`2` components, `-1,210 px / -3.75%`), and removes `-2,847 px (-4.25%)` in `Noga1` and `-1,163 px (-3.69%)` in dark `Fdfe1`.
  - Lowering `leaf_nir_min` to **`0.12`** pulls `+1,266 px (+2.11%)` on `Okga1` (recovering its self-shadowed fold + some edge cast shadows across cubes, shifting NIR mean down by up to `-0.0104`).
  - **Combined High-NIR Recovery Test (`ndvi_0.35_nir_0.28`):** Raising `leaf_nir_min` to `0.28` alongside `ndvi=0.35` eliminates the `Fdga11`/`Okga6` tray bleed, *net recovering `+649 px` in `Nofe1`*, **but** sacrifices darker shaded edges (`-2,783 px` in `Okga1`, `-1,126 px` in `Fdfe1`), demonstrating why a *uniform* `leaf_nir_min = 0.28` cannot substitute for an OR-union recovery branch (`(NDVI >= 0.45 & NIR >= 0.18) | (NDVI >= 0.30 & NIR >= 0.28 & enclosed/leaf-attached)` — **explicitly deferred, not implemented here**).
- **`background_nir_max` Sweep (`0.16`, `0.24`, `0.27`, `0.32` at `leaf_ndvi_min = 0.45`):**
  - Because `candidate_leaf_total` (Precedence 2) runs *before* `background` (Precedence 4), `background_nir_max` has **`0 px` (`0.000%`) effect on `candidate_leaf_total`, spectral means, or vegetation indices** across the entire `[0.16, 0.32]` range! It solely governs the clean allocation between `background` and `uncertain` (`bg=0.16` dumped `99,819–121,734 px` of lower tray into `uncertain`; `0.24 -> 0.27 -> 0.32` monotonically reduces residual lower-tray `uncertain` by only `32–323 px` across cubes).

---

## 4. Spatial & Spectral Visual Overlays Review

Inspected figures (consistent `[0.0, 0.92]` reflectance scale across all spectral contrast panels):
- [`01a_audit_overlays_group1_Fdga1_Okga1_Noga1_Fdfe1.png`](figures/01a_audit_overlays_group1_Fdga1_Okga1_Noga1_Fdfe1.png)
- [`01b_audit_overlays_group2_Okfe1_Nofe1_Fdga11_Okga6.png`](figures/01b_audit_overlays_group2_Okfe1_Nofe1_Fdga11_Okga6.png)

**Visual Findings on Highlighted Samples (`Fdga1`, `Fdfe1`, `Fdga11`, `Noga1`, `Nofe1`) and Healthy Controls:**
1. **`Noga1` & `Nofe1` (Water Stress):** Col 2 & Col 3 confirm red interior holes (`1,893` / `324` px) and red outer margin lobes match real visible red leaf patches in Col 1; lowering `NDVI` to `0.40` (cyan) and `0.35` (yellow) cleanly fills those red patches, and Col 4 confirms their interior-hole / `NIR >= 0.27` spectra display classic leaf red-edge (`705.6 nm = 0.262–0.505`) + NIR plateau (`0.443–0.632`), NOT tray background (`~0.05–0.15`).
2. **`Fdga1` (FD):** Reclassification under `0.40`/`0.35` recovers red teeth (`+329`/`+872` px) on the upper-left and bottom lobes with only minimal edge addition (`max interior delta = 0.0061`).
3. **`Fdfe1` (FD):** Already clean (`10` interior hole px, `43` high-NIR uncertain px); the prominent gold crescent on its right edge is genuine tray cast shadow (`NIR median 0.0500`). Neither `0.40` nor `0.35` bleeds significantly into that shadow (`+177`/`+366` px tightly along leaf rim).
4. **`Fdga11` (FD) & `Okga6` (Healthy):** Col 3 visually exposes **bright yellow (`NDVI 0.35`) right-margin bleed** onto the dark tray / cast shadow (`+1,077 px` beyond `0.40` on `Fdga11`, `+912 px` beyond `0.40` on `Okga6`), confirming empirically that lowering `leaf_ndvi_min` to `0.35` while keeping `leaf_nir_min = 0.18` introduces non-leaf pixels wherever halogen tray illumination is elevated!

---

## 5. Specular Glare Classification Audit

Supporting CSV: [`glare_audit_detailed.csv`](glare_audit_detailed.csv), Figure [`03_glare_audit_summary.png`](figures/03_glare_audit_summary.png).

| `image_id` | Glare Total (`%` leaf) | `multi_only` (`>=3` bands `>1.0`) | `broadband_only` (`VIS>=0.35 & NIR>=0.90`) | `both` | Non-Glare `NIR >= 0.90` Retained | Non-Glare `1–2` Bands `>1.0` Retained | Mean / Median `NIR 799` Shift (`all - excl`) | Max Interior Mean / Median Spec Shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | 2,657 (3.85%) | 2,657 | 0 | 0 | **5,615** | 593 | +0.0102 / +0.0061 | 0.0106 / 0.0100 |
| `Okga1` | 612 (1.02%) | 612 | 0 | 0 | **1,588** | 346 | +0.0033 / +0.0027 | 0.0034 / 0.0078 |
| `Noga1` | 124 (0.19%) | 113 | **5** (`1` w/ `>=1` >1.0) | 6 | **1,230** | 92 | +0.0007 / 0.0000 | 0.0007 / 0.0031 |
| `Fdfe1` | 4 (0.01%) | 4 | 0 | 0 | **2,001** | 7 | +0.0000 / 0.0000 | 0.0000 / 0.0011 |
| `Okfe1` | 54 (0.16%) | 54 | 0 | 0 | 152 | 14 | +0.0004 / 0.0000 | 0.0004 / 0.0010 |
| `Nofe1` | 0 (0.00%) | 0 | 0 | 0 | 14 | 0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| `Fdga11` | 4,870 (15.08%) | 4,870 | 0 | 0 | **2,987** | 1,098 | **+0.0401 / +0.0379** | **0.0414 / 0.0440** |
| `Okga6` | 827 (2.35%) | 827 | 0 | 0 | **4,609** | 576 | +0.0047 / +0.0038 | 0.0048 / 0.0092 |

- **Rule Behaviour Verdict:** Across all 8 cubes, **`9,143 / 9,148` (`99.95%`)** of flagged glare pixels are triggered by physically unambiguous **`>= 3` interior calibrated bands exceeding `1.0`** (`multi_band_glare`), and only **`5` pixels total** (`Noga1` only) fire `broadband_only` without `>= 3` bands `> 1.0`. Simultaneously, **`14–5,615` legitimate high-reflectance non-glare leaf pixels (`NIR >= 0.90`) per cube** are cleanly retained in `candidate_leaf`. Thus, the current glare detector **does NOT strip legitimate bright diffuse leaf tissue** and keeps `R > 1.0` unclipped in `candidate_leaf_all` with a transparent `excl_glare` comparison.

---

## 6. Unit Test & Implementation Coverage Audit

Audited [`tests/test_grapevine_leaf_analysis.py`](../../tests/test_grapevine_leaf_analysis.py) (`3` test functions, synthetic `48x48x204` + `512x512x204` fixtures):

| Edge / Robustness Case | Coverage Status | Specific Gap Found |
| :--- | :---: | :--- |
| Chlorotic leaf margins (`NIR >= 0.40`, `NDVI 0.35–0.44`) | **Uncovered (Gap)** | Only a single *low-NIR* transition pixel `(30,20)` (`NIR=0.150, NDVI=0.435`) is tested. |
| Red / discoloured internal leaf holes (`Red 0.25–0.32`, `NIR 0.55–0.70`, `NDVI < 0.45`) | **Uncovered (Gap)** | No synthetic red blotch inside leaf interior; behaviour of interior dropout is untested. |
| Low-NDVI genuine leaf tissue (`0.25 <= NDVI < 0.45`, high NIR) | **Uncovered (Gap)** | Missing regression boundary test. |
| Leaf shadows | **Partial** | Covers tray cast shadow (`NIR=0.09, NDVI=0.64`), misses internal leaf self-shadow fold (`NDVI=0.88, NIR=0.157`). |
| Elevated-NIR tray gradient (`NIR 0.23, NDVI 0.24`) | **Covered** | Asserts `background`; misses elevated-NIR cast-shadow tray edge near `NDVI 0.35–0.41`. |
| Calibration puck boundaries | **Partial** | Tests bottom-right puck separation, misses leaf petiole abutting puck `4 px` holder ring (`Fdga11`). |
| Small detached leaf fragments (`< min_leaf_component_pixels`) | **Covered** | Asserts `[40:42, 6:8]` classified to `uncertain`. |
| Glare & high-reflectance pixels | **Partial** | Tests `multi_band_glare` (`>1.0`) & single edge-band `>=990 nm` rejection; misses `broadband_glare` (`VIS>=0.35 & NIR>=0.90`) vs high-NIR diffuse tissue (`NIR=0.95, VIS=0.15`) and narrow-band fallback path. |

*(No production code or test files were altered during Task 7E-R1.)*

---

## 7. Explicit Answers to Scientific Interpretation Questions

1. **Can the current candidate mask be considered suitable for descriptive leaf-level analysis?**  
   **Conditionally yes — for coarse whole-leaf green-dominated exploratory summaries only.** It captures `100.0%` of each leaf blade as `1` connected component, cleanly removes the calibration puck (`0.91%–1.05%`) and `70%–86%` dark tray background, and prevents cast-shadow dilution (`NIR ~ 0.05–0.07`). However, it is **NOT** suitable as an unbiased mask for symptom-severity or red/chlorotic pixel quantification because red discoloured internal patches are systematically routed into `uncertain`.

2. **Is there evidence that symptomatic-looking leaf regions are preferentially excluded?**  
   **Yes — clearly verified, especially for red/anthocyanin-enriched blotches.** In `Noga1` (`water stress`) and `Nofe1` (`water stress`), `39.74%` (`3,078` px) and `39.90%` (`1,084` px) of `uncertain` pixels are high-NIR (`>= 0.27`), high-red (`Red/Green = 2.86–3.06`) genuine leaf tissue (`1,893` and `324` enclosed interior holes), compared to only `0.44%` (`13` px) in healthy `Okfe1` and `2.13%` (`62` px) in `Okga1`. `Fdga1` (`371` px, `Red/Green = 3.66`) and `Fdga11` (`332` px, `150` interior holes) also show preferential exclusion along red margins/blotches. (Note: physically this stems from red-pigment `NDVI` depression below `0.45`, affecting abiotic `water stress` even more strongly than `Fdfe1` in these 8 cubes.)

3. **How sensitive are the reported spectral and index statistics to the `NDVI` threshold?**  
   - **Between `0.40` and `0.45`:** **Low sensitivity** (`max interior mean spectrum shift <= 0.0064`; median `NDVI/NDRE/GNDVI/SAVI/PRI` shifts `<= 0.0040` across all 8 cubes; area shifts `+0.42% to +2.25%`).
   - **Down to `0.35` (with fixed `NIR >= 0.18`):** **Moderate, artifact-driven sensitivity on high-gradient cubes** (`Fdga11` `-0.0220` mean spectrum shift / `-0.0210` SAVI; `Okga6` `-0.0178` / `2` components) due to right-side tray cast-shadow bleed, plus `-0.0095 to -0.0141` NDVI mean shift on `Noga1`/`Nofe1` from genuinely recovering low-NDVI red leaf tissue.
   - **Up to `0.50`:** **Destructive** on stressed `Noga1` (`-5.14%` area, `2` components, `+0.0107` NDVI bias).

4. **Is the current glare exclusion defensible?**  
   **Yes.** `99.95%` (`9,143 / 9,148`) of flagged glare pixels reflect multi-band interior `R > 1.0` specular geometry (`>= 3` bands in `[410, 985) nm`), removing only `0%–3.85%` of leaf pixels on `7/8` cubes (`15.08%` on curled `Fdga11`) while preserving `1,230–5,615` high-NIR (`>= 0.90`) non-glare leaf pixels on affected cubes and keeping `R > 1.0` unclipped in `candidate_leaf_all`.

5. **What uncertainty remains because no manually annotated pixel-level leaf mask exists?**  
   Without human-annotated polygon ground truth on leaf blades vs. petioles vs. cast-shadow penumbra, exact boundary recall/precision (false-negative fraction on dark leaf serrations/self-shadows vs. false-positive sub-pixel tray edge bleed along translucent margins) remains unquantified (`±1%–4%` boundary/hole uncertainty on stressed curled leaves like `Noga1`, `Nofe1`, `Fdga11`). Manual polygon annotation or multi-threshold NIR-guarded recovery validation on a representative subset is required before any lesion-proportion or classifier feature work.

---

## 8. Final Audit Decision & Safety Verification

- **Final Decision:** **`CONDITIONAL ACCEPTANCE — ADDITIONAL VALIDATION REQUIRED`**
  - The current mask cleanly supports **Task 7E's documented coarse exploratory whole-leaf descriptive overview** with its stated non-ground-truth caveats.
  - Before any **Task 7F feature engineering, discoloured-area estimation, or stress/symptom comparison**, an explicitly reviewed follow-up (e.g., testing an OR-union high-NIR leaf recovery rule `(NDVI >= 0.45 & NIR >= 0.18) | (NIR >= 0.30 & NDVI >= 0.25 & leaf-connected/interior)` paired with synthetic red-blotch/self-shadow unit tests and visual/manual boundary validation) should be conducted.

### Safety Confirmation
- Original `.dat` and `.hdr` files untouched; `16/16` official MD5 checksums intact.
- Original Task 7E outputs (`reports/grapevine_task_7e/`), `src/`, `scripts/`, and `tests/` unmodified.
- No commits, pushes, ML models, or significance tests performed.
