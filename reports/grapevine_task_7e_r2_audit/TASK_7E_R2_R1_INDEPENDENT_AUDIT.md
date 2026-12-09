# TASK 7E-R2-R1 — Independent Audit of the Inclusive Grapevine Candidate Leaf Mask

**Project:** HyperCrop Health Intelligence  
**Audited Implementation:** [`src/datasets/grapevine_inclusive_leaf_analysis.py`](../../src/datasets/grapevine_inclusive_leaf_analysis.py), [`scripts/analyze_grapevine_inclusive_leaf_spectra.py`](../../scripts/analyze_grapevine_inclusive_leaf_spectra.py), [`tests/test_grapevine_inclusive_leaf_analysis.py`](../../tests/test_grapevine_inclusive_leaf_analysis.py)  
**Audited Outputs:** [`reports/grapevine_task_7e_r2/`](../grapevine_task_7e_r2/TASK_7E_R2_INCLUSIVE_MASK_REPORT.md)  
**Audit Date (UTC):** `2026-12-08`  
**Final Audit Decision:** **`CONDITIONAL ACCEPTANCE`** *(Useful, well-reproduced descriptive mask, with specific documented edge/silhouette/test limitations; supervised disease ML and biological ground-truth claims remain out of scope)*

---

## Executive Summary

An independent, read-only code, spatial-geometry, parameter-sensitivity, overfitting, spectral-reproducibility, and unit-test audit of the Task 7E-R2 inclusive mask across all 8 verified Grapevine POC cubes (`doi:10.57745/WW7TY7`) confirms:

1. **Bit-for-bit reproducibility & exclusivity:** All saved `.npz` masks match `build_grapevine_inclusive_candidate_leaf_mask()` identically (`np.array_equal`), partition every cube exhaustively into 7 mutually-exclusive classes (`0..6`), and match independently recomputed raw spectral means (`max_204band_mean_diff = 9.71e-17`) and vegetation indices (`<= 9.27e-08`), with `NDWI` verified `Unavailable` (Specim IQ `max = 1003.58 nm < 1240 nm`).
2. **Spatial discipline & cast-shadow rejection:** `100.0%` (`4,956 / 4,956`) of recovered pixels are `8-connected` to `conservative_leaf_total`; `0` pixels lie within `10 px` of any image edge (`min = 47 px`); `0` recovered pixels exhibit tray-gradient or cast-shadow `NIR < 0.28`; the `2.16%` (`107 / 4,956`) of recovered pixels touching the `8-connected` boundary of Task 7E's external cast-shadow mask exhibit high-NIR vegetative spectra (`NIR mean = 0.281–0.397`, `NDVI median = 0.400–0.565`).
3. **Parameter stability & overfitting check:** Around current settings (`ext_nir_min=0.28`, `ext_ndvi_min=0.25`, `ext_max_distance_px=24.0`), results are completely invariant to `ext_max_distance_px` across `16..1000 px` (`4,956 px` identical), smooth across `NDVI 0.20–0.30` on healthy controls (`Okga1`, `Okfe1`, `Okga6`) and Rabastens (`Fdga11`), and protected against tray-gradient bleed mainly by `ext_nir_min = 0.28` (`> 0.2663` bottom-tray ceiling), with inflection rules suppressing marginal noise (`-147 px` at `NIR=0.28`, `-3,345 px` if `NIR` drops to `0.22`).
4. **Remaining specific limitations:** Lack of manual polygon ground truth; inability of `binary_fill_holes` to isolate unenclosed U-shaped marginal folds; `8 px` on `Fdga11` abutting `1–5 px` from the puck holder boundary; `1` diagonal 8-connected tip pixel in `Fdga1` creating a 2nd 4-connected label; and conservative `closing(1)` filling isolated single-pixel interior non-finite points inside the green core.

---

## Part A — Complete Implementation & Precedence Audit

Audited [`build_grapevine_inclusive_candidate_leaf_mask()`](../../src/datasets/grapevine_inclusive_leaf_analysis.py) line-by-line:

1. **Frozen Conservative Call:** Calls [`build_grapevine_candidate_leaf_mask()`](../../src/datasets/grapevine_leaf_analysis.py) (`NDVI >= 0.45`, `NIR >= 0.18`, `opening(disk(1))`, `closing(disk(1))`, `remove_small_objects(min_size=100)`, `& (~calibration_puck)`), importing its locked `calibration_puck`, `conservative_leaf_total`, and `ndvi_map`.
2. **Band Selection (`tolerance_nm = 20.0`):** `Blue 449.35 nm (b18)`, `Green 548.55 nm (b52)`, `Red 663.81 nm (b91)`, `Red-Edge 705.57 nm (b105)`, `NIR 798.77 nm (b136)`, `vis_mean = (Blue + Green + Red) / 3.0`.
3. **Extension Eligibility (`ext_eligible`):** `finite_core & (~calibration_puck) & (~conservative_leaf_total)` AND:
   - Spectral floors/ceilings: `NDVI >= 0.25`, `NIR >= 0.28`, `VIS_mean < 0.35`, `Blue < 0.22`, `NIR >= Green`.
   - Spectral inflection: `(RedEdge - Blue) >= 0.08`, `(NIR - Red) >= 0.12`, `(NIR - Green) >= 0.15`.
   - Spatial proximity: Euclidean distance from `conservative_leaf_total <= 24.0 px`.
4. **Connectivity & Hole Recovery:** `scipy.ndimage.binary_propagation(cons_total, mask=(cons_total | ext_eligible), structure=8-conn)` + `binary_fill_holes(cons_total | connected_ext) & ext_eligible`. No `opening(1)` applied to extension.
5. **Glare (`label 5`) inside `inclusive_leaf_total`:** Evaluates `multi_band_glare` (`>= 3` bands in `[410, 985) nm` `> 1.0`) OR `broadband_glare` (`VIS_mean >= 0.35 & NIR >= 0.90`). Non-glare splits into `conservative_candidate_leaf` (`3`) and `inclusive_leaf_extension` (`4`).
6. **Internal Shadows (`label 6`):** `binary_fill_holes(inclusive_leaf_total) & (~inclusive_leaf_total) & (~calibration_puck) & finite_core & (NDVI >= 0.40) & (0.02 <= NIR < 0.28)`.
7. **Background (`0`) vs Uncertain (`2`):** `remaining = ~(puck | inclusive_leaf_total | internal_shadow_candidate)`. `background = remaining & finite_core & (NDVI < 0.42) & (NIR < 0.27) & (VIS_mean < 0.35)`; `uncertain = remaining & (~background)`.

**Identified Order-Dependent & Edge Behaviours:**
- **Conservative `closing(1)` precedes `finite_core` extension checks:** An isolated `1-px` `NaN`/`Inf` hole surrounded by valid `conservative_leaf` pixels can be filled into `conservative_leaf_total` by Task 7E's `closing(disk(1))` before R2 starts (mitigated in spectral summaries because `compute_masked_spectral_statistics` filters `np.isfinite`, though pixel area count includes it). Non-finite pixels on margins, extension holes, shadows, or tray strictly land in `uncertain`.
- **8-connected propagation vs 4-connected reporting (`Fdga1`):** `binary_propagation` uses `3x3` 8-connectivity while `ndimage.label(inclusive_leaf_total)` uses 4-connectivity, allowing `1` diagonal tip pixel in `Fdga1` to report `inclusive_4conn_components = 2` (`99.9986%` largest component) vs `8conn = 1` (`100.0%`).
- **Closed silhouette assumption for `internal_shadow_candidate`:** `binary_fill_holes` only encloses dark folds surrounded on all sides (`Okga1: 591`, `Noga1: 710`); dark deep folds that open out to the leaf edge (un-bridged U-shaped clefts) fall outside `filled_inclusive` and remain `uncertain`.

Exclusivity & completeness (`sum(labels 0..6) == 1` at every `(512, 512)` pixel) verified across `8/8` cubes (`assert` passed).

---

## Part B — Quantitative Cast-Shadow Leakage & Spatial Distribution Audit

Sources: [`recovered_spatial_distribution.csv`](recovered_spatial_distribution.csv), [`external_leakage_indicators.csv`](external_leakage_indicators.csv).

| `image_id` | Recovered (`In Sil.` / `Out Sil.`) | `8-Conn` Attached (`Disconn.`) | Dist `Min / Med / P95 / Max` (`px`) | Adj. to Cast Shadow (`% Rec` / `NIR` / `NDVI med`) | Min Image Border (`px`) | Within `5 px` / `10 px` Puck (`Min Dist`, `NIR` / `VIS` / `NDVI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Fdga1`** | **266** (22 / 244) | 266 (0) | 1.0 / 1.4 / 9.4 / 12.7 | 12 (`4.51%`, NIR `0.383`, NDVI `0.448`) | 58 (`0` in 10px) | 0 / 0 (`47.0 px`) |
| `Okga1` | **24** (0 / 24) | 24 (0) | 1.0 / 1.0 / 1.4 / 1.4 | 3 (`12.50%`, NIR `0.335`, NDVI `0.565`) | 72 (`0` in 10px) | 0 / 0 (`41.0 px`) |
| **`Noga1`** | **3,006** (1,154 / 1,852) | 3,006 (0) | 1.0 / 1.4 / 6.6 / 14.9 | 75 (`2.50%`, NIR `0.397`, NDVI `0.437`) | 47 (`0` in 10px) | 0 / 0 (`20.0 px`) |
| `Fdfe1` | **29** (5 / 24) | 29 (0) | 1.0 / 1.0 / 2.6 / 2.8 | 10 (`34.48%`, NIR `0.380`, NDVI `0.400`) | 123 (`0` in 10px) | 0 / 0 (`76.1 px`) |
| `Okfe1` | **2** (0 / 2) | 2 (0) | 1.0 / 1.0 / 1.0 / 1.0 | 0 (`0.00%`) | 158 (`0` in 10px) | 0 / 0 (`122.5 px`) |
| **`Nofe1`** | **1,089** (322 / 767) | 1,089 (0) | 1.0 / 1.4 / 4.2 / 6.7 | 1 (`0.09%`, NIR `0.281`, NDVI `0.422`) | 138 (`0` in 10px) | 0 / 0 (`26.8 px`) |
| **`Fdga11`** | **303** (130 / 173) | 303 (0) | 1.0 / 1.4 / 4.0 / 5.0 | **0 (`0.00%` out of 6,587 cast shadow px)** | 50 (`0` in 10px) | **8 / 8 (`1.0 px`)** (NIR `0.482`, VIS `0.164`, NDVI `0.364`) |
| `Okga6` | **237** (143 / 94) | 237 (0) | 1.0 / 1.0 / 3.0 / 4.0 | 6 (`2.53%`, NIR `0.357`, NDVI `0.459`) | 76 (`0` in 10px) | 0 / 0 (`21.0 px`) |

**Key Audit Findings:**
- **Cast-shadow leakage is quantitatively controlled:** Out of `29,193` total external dark cast-shadow pixels across all 8 cubes (`ext_cast_shadow_pool_px`), `0` enter `recovered_pixels` (`tot_low_nir_lt28_px = 0`). The tiny subset of recovered pixels bordering cast shadows (`107 / 4,956 = 2.16%`) retain clear vegetative NIR (`0.281–0.397`) and NDVI (`0.400–0.565`), representing physical leaf edges next to shadows rather than tray shadow bleed.
- **`Fdga11` Puck Contact Zone Verified:** `Fdga11` is the sole cube with recovered pixels near the calibration puck (`8 px` within `1–5 px`). Spectral check (`NIR mean = 0.4817`, `VIS mean = 0.1638`, `NDVI median = 0.3642`) confirms these are red petiole/lobe pixels abutting the `4 px` holder rim rather than bright white puck pixels (`VIS >= 0.50, NDVI < 0.20`). *(Ambiguity limitation: without manual polygons, `1–2 px` sub-pixel mixing at the holder contact cannot be fully excluded.)*

---

## Part C & Part D — Controlled Parameter Sensitivity & Overfitting Audit

Sources: [`parameter_sensitivity_summary.csv`](parameter_sensitivity_summary.csv), [`parameter_sensitivity_indices.csv`](parameter_sensitivity_indices.csv), Figure [`01_parameter_sensitivity_evidence.png`](figures/01_parameter_sensitivity_evidence.png).

### Summary Across All 23 Parameter Configurations (`8` Cubes Combined)

| Parameter Group | Variant (`vs. Current`) | Total Recovered (`8` Cubes) | Low-NIR `< 0.28` Pixels | Adj. Cast Shadow | Max `4cc` / `8cc` | Max Interior Spec `Δ` | Max `|Δ Mean Index|` | Material Sensitivity / Leakage? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline | `current_defaults` | 4,956 | 0 | 107 | 2 / 1 | 0.0000 | 0.0000 | — |
| NDVI (`0.25`) | `0.20` / `0.30` / `0.35` | 5,100 / 4,444 / 3,507 | 0 / 0 / 0 | 108 / 100 / 83 | 1 / 3 / 4 (`4cc`) | 0.0004 / 0.0012 / 0.0031 | 0.0007 / 0.0020 / 0.0052 | Smooth down (`0.20..0.30`); `0.35` re-censors `Noga1` (`1,996`) |
| NIR (`0.28`) | `0.22` / `0.25` / `0.32` / `0.36` | 5,247 / 5,164 / 4,687 / 4,437 | **291 / 208** / 0 / 0 | **168 / 138** / 80 / 58 | 2 (`4cc`) / 2 (`8cc` @ `0.25`) | `<= 0.0012` | `<= 0.0014` | **Cliff below `0.27`:** `0.22`/`0.25` admit tray/edge NIR `<0.28` |
| Distance (`24`) | `8` / `16` / `36` / `1000` | 4,825 / **4,956 / 4,956 / 4,956** | 0 | 96 / **107 / 107 / 107** | 3 / 2 / 2 / 2 | 0.0002 / **0.0000** | 0.0005 / **0.0000** | **100% invariant above `16 px`** (propagation is spectrally bounded) |
| `RE-Blue` (`0.08`) | `0.00` / `0.04` / `0.12` / `0.16` | 5,072 / 5,072 / 4,664 / 4,257 | 0 | 108 / 108 / 100 / 91 | 2 / 1 | `<= 0.0014` | `<= 0.0015` | Very stable around `0.04–0.12` |
| `NIR-R / NIR-G` (`0.12/0.15`) | `0.06/0.08` / `0.18/0.22` / `0.25/0.30` | 4,986 / 4,569 / 3,687 | 0 | 107 / 91 / 38 | 2 / 3 / 1 | `<= 0.0019` | `<= 0.0030` | `0.25/0.30` over-prunes `Fdga1` (`108`), `Okga6` (`98`) |
| `VIS / Blue` (`0.35/0.22`) | `0.25/0.15` / `0.45/0.30` | 4,742 / 4,981 | 0 | 107 / 107 | 3 / 2 | `<= 0.0007` | `<= 0.0011` | Minimal change (`Okga6` drops `237 -> 155` if `VIS<0.25`) |
| Stress check | `inflection_off` @ `NIR=0.28` / `0.22` | 5,103 / **8,448** | 0 / **3,345** | 108 / **196** | 2 / **6** | 0.0003 / **0.0075** | 0.0003 / **0.0080** | Proves `NIR>=0.28` + inflection rules act as joint tray guard |

### Potential Overfitting Assessment (Part D)
- **What depends on prior observations of the 8 cubes:** `ext_nir_min = 0.28` was explicitly chosen just above the empirically observed `0.2663` bottom-tray halogen gradient (`Fdga11`), and `ext_ndvi_min = 0.25` retains the red lobe minima observed in `Noga1` (`~0.256`) and `Nofe1` (`~0.310`). Thus these values reflect **dataset-informed engineering bounds** on Specim IQ tray acquisitions rather than universal species-level constants.
- **No brittle cliff / no collapse on healthy or Rabastens samples:** Healthy controls **`Okga1` (`24 px`), `Okfe1` (`2 px`), and `Okga6` (`237 px`, Rabastens)** and Rabastens **`Fdga11` (`303 px`)** remain remarkably stable across `NDVI 0.20–0.30` (`Okga1`/`Okfe1` vary by `0 px`!), `distance 16–1000 px` (`0 px` delta), and `RE-Blue 0.00–0.08` (`Okfe1 +9 px`, `Okga1 +17 px`, `Fdga11 +14 px`). Between Couffouleux (`Gamay`/`Fer`) and Rabastens (`Gamay`), no cross-site instability occurs, **though zero statistical generalization can be claimed from 8 non-independent leaves**.

---

## Part E — Independent Spectral & Index Reproducibility Audit

Source: [`spectral_reproducibility_audit.csv`](spectral_reproducibility_audit.csv).

- **Exact Independent Match Confirmed:** Recomputing all `204` float64 band means and manual index formulas (`Red = 663.81 nm`, `Green = 548.55 nm`, `RedEdge = 705.57 nm`, `NIR = 798.77 nm`, `PRI = 530.96 & 569.12 nm`) directly from verified raw cubes + saved `.npz` masks matched `inclusive_spectral_comparison.csv` and `inclusive_index_sensitivity.csv` across all 8 cubes and subsets:
  - `Count mismatches`: **`0`**
  - `max_204band_mean_diff`: **`9.71e-17`**
  - `NDVI_mean_diff / median_diff`: **`8.60e-08 / 3.60e-08`**
  - `NDRE_mean_diff / median_diff`: **`1.92e-08 / 2.19e-08`**
  - `GNDVI_mean_diff / median_diff`: **`9.27e-08 / 5.34e-08`**
  - `SAVI_mean_diff / median_diff`: **`7.73e-08 / 4.92e-08`**
  - `PRI_mean_diff / median_diff`: **`4.53e-09 / 4.29e-09`**
  - `NDWI (Gao 1996, 1240 nm)`: Verified **`Unavailable`** across every subset (`sensor max = 1003.58 nm`).
- **Per-Sample Shifts Hidden by Broad Qualitative Claims:**
  - While across-cube qualitative ordering (`healthy` vs. `water stress`/`flavescence dorée`) is unchanged and mean `NIR` changes `<= 0.0020`, **individual cubes `Noga1` and `Nofe1` show non-trivial bias removal**: recovering red blotches lowers `NDVI` mean by **`-0.0128`** on both (`Noga1` median `-0.0081`) and `SAVI` mean by **`-0.0096` / `-0.0106`**. Additionally, **`Fdga11`** carries a **`+0.0400` glare NIR shift** (`0.7359 -> 0.6960` when glare excluded). Reporting *both* conservative and inclusive `excl_glare` summaries remains essential.

---

## Part F — Synthetic Test Audit (`tests/test_grapevine_inclusive_leaf_analysis.py`)

Source: [`synthetic_test_coverage_audit.csv`](synthetic_test_coverage_audit.csv) (`2` tests, all `13` audited checks reviewed):

- **`12/13` items `COVERED`** with explicit spatial/label assertions (red internal holes `label==4`, chlorotic margins, enclosed fold shadows `label==6`, both `0.09` & `0.22` external cast shadows -> `uncertain`, elevated-NIR tray gradient vs disconnected high-NIR patch, puck + holder Precedence 1, 1-px petiole recovery, detached small specks, broadband glare `label==5` vs bright diffuse NIR `0.95` `label==3`, input immutability + `R>1.0` unclipped, determinism + conservative parity, and 7-class exhaustive exclusivity).
- **`1` Partial Gap Found (Non-finite interior single pixel):** Test #10 asserts `(0,0)` on tray and `(12,10)` abutting the chlorotic margin remain `uncertain`, **but does NOT test an isolated `1-px` `NaN` inside the conservative leaf core** (which conservative `closing(disk(1))` fills into `conservative_candidate_leaf`). No false-positive classification regressions were found in existing assertions.

---

## Part G — Explicit Answers & Final Decision

1. **Are `Noga1` and `Nofe1`'s recovered red regions supported by spatial and spectral evidence?**  
   **Yes.** `100.0%` (`3,006` and `1,089` px) are `8-connected` to the conservative leaf silhouette (`1,154` / `322` enclosed interior holes + attached outer red lobes) and exhibit clear leaf NIR plateaus (`0.5912` / `0.5846`) with strong red-edge jump (`705.6 nm`: `0.4426` / `0.4543`) and low blue (`< 0.10`), confirming genuine red leaf tissue rather than tray artifacts.
2. **Is external cast-shadow leakage quantitatively controlled?**  
   **Yes.** Out of `29,193` external dark cast-shadow pixels across all 8 cubes, `0` low-NIR (`< 0.28`) pixels enter the inclusive mask (`Fdga11` has `0` recovered pixels bordering cast shadows), and the few recovered edge pixels adjacent to shadows retain high vegetative NIR (`0.281–0.397`).
3. **Are the thresholds reasonably stable?**  
   **Yes within valid tray-safe operating bounds.** Distance `>= 16 px` is completely invariant (`4,956 px`), and `NDVI 0.20–0.30` / `RE-Blue 0.00–0.12` vary smoothly without healthy-leaf spikes; `ext_nir_min >= 0.28` is strictly required to stay above the halogen tray gradient (`0.2663`).
4. **Are the internal-shadow labels defensible?**  
   **Yes, for closed/semi-closed crevices.** By requiring silhouette enclosure (`binary_fill_holes`), `NDVI >= 0.40`, and `0.02 <= NIR < 0.28`, external cast shadows are strictly excluded while `Okga1` (`591 px`, NIR `0.153`) and `Noga1` (`710 px`, NIR `0.124`) cleanly isolate dark internal folds. *(Limitation: unenclosed marginal folds remain `uncertain`.)*
5. **Are the spectral and index comparisons reproducible?**  
   **Yes.** Independently verified to `9.71e-17` on all `204` spectral bands and `<= 9.27e-08` across `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI` (with `NDWI` confirmed `Unavailable`).
6. **What must be fixed before the mask can be used as the primary descriptive-analysis mask?**  
   - *(a)* Obtain manual polygon ground-truth annotations (even on a sub-sample) to benchmark edge/dark-fold precision/recall;
   - *(b)* Mask non-finite pixels out of `conservative_leaf_total` after `closing(1)` so single-pixel `NaN` detector dropouts inside leaf cores stay strictly `uncertain` (and add a unit test for it);
   - *(c)* Document or filter `1`-pixel 8-diagonal extension tips (`Fdga1` 4-connected vs 8-connected consistency) and add puck-contact sensitivity warnings (`Fdga11` `8 px` abutting puck holder);
   - *(d)* Keep running both conservative Task 7E and inclusive Task 7E-R2 side-by-side (`with` and `without` glare).

### Final Decision
**`CONDITIONAL ACCEPTANCE`** — Validated for descriptive exploratory use **with the four safeguards above documented**; production code, existing Task 7E / 7E-R1 / 7E-R2 reports, and all `16` official Dataverse raw files remain completely unmodified.
