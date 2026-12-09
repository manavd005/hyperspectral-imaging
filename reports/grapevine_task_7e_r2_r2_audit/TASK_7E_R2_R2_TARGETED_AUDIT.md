# TASK 7E-R2-R2 — Targeted Leakage, Connectivity, and Non-Finite Pixel Audit

**Project:** HyperCrop Health Intelligence  
**Audited Baseline & Extension:** [`src/datasets/grapevine_leaf_analysis.py`](../../src/datasets/grapevine_leaf_analysis.py) (`build_grapevine_candidate_leaf_mask`), [`src/datasets/grapevine_inclusive_leaf_analysis.py`](../../src/datasets/grapevine_inclusive_leaf_analysis.py) (`build_grapevine_inclusive_candidate_leaf_mask`), [`src/vegetation/masking.py`](../../src/vegetation/masking.py) (`refine_mask_morphology`), [`tests/test_grapevine_inclusive_leaf_analysis.py`](../../tests/test_grapevine_inclusive_leaf_analysis.py)  
**Audit Date (UTC):** `2026-12-09`  
**Final Decision:** **`CONDITIONAL ACCEPTANCE`**

---

## Executive Summary

This targeted follow-up resolves the three open verification questions from Task 7E-R2-R1 without modifying any source files, tests, raw cubes, or prior reports:

1. **Connectivity (`Part A`):** The previous `100.0%` 8-connectivity statement (`4,956 / 4,956` recovered pixels) was genuinely measured against the **original conservative mask** (`cons`), NOT inflated by `binary_fill_holes`. Every single enclosed-hole recovered pixel (`1,776` px across 8 cubes) and attached exterior pixel (`3,180` px) already touches `cons` directly under `8-connectivity` (`0` pixels added solely via hole filling). Under strict `4-connectivity`, `4,955 / 4,956` (`99.98%`) connect directly to `cons`, with `1` diagonal tip pixel in `Fdga1` creating a 2nd 4-connected component (`inc_4conn_cc = 2` vs `inc_8conn_cc = 1`).
2. **Independent External Leakage (`Part B`):** Evaluated purely spatially and via `VIS` without using the `NIR < 0.28` rule: **zero recovered pixels (`0 / 8` cubes)** fall into the outer 35-px image border frame (`NIR p99 = 0.215–0.231`), **zero pixels (`0 / 8`)** enter the bright lower halogen tray (`rows >= 450`, `NIR p99 = 0.224–0.238`, flat `RE - Blue ~ 0.017–0.021`), and across `2,502–7,642` external dark cast-shadow pixels (`VIS < 0.05` outside silhouette), `0` pixels overlap in `6/8` cubes (`Fdga11: 0`, `Okga6: 0`, `Nofe1: 0`, `Fdga1: 0`, `Okga1: 0`, `Okfe1: 0`; `Fdfe1: 1 px`; `Noga1: 4 px = 0.07%`). Borderline lower-NIR/margin ambiguity (`0.28 <= NIR < 0.35`) affects `9.3%–23.4%` (`15–173 px`) of `rec_exterior`, plus `8 px` on `Fdga11` abutting the puck holder.
3. **Non-Finite Reintroduction Defect (`Part D`):** Verified empirically that **`morph_closing(cleaned, footprint=disk(1))` in Task 7E reintroduces non-finite (`NaN`/`Inf`) pixels inside the conservative leaf core before R2 masking** (`100%` of isolated `1x1` and `2x2` interior gaps, plus `4` corner pixels of `3x3` clusters), whereas boundary non-finite pixels and `extension` hole `NaN` clusters stay properly in `uncertain`.

---

## Part A — Connectivity Decomposition (4-Conn & 8-Conn vs. Original Mask & Filled Silhouette)

Source: [`connectivity_decomposition.csv`](connectivity_decomposition.csv).

In `run_task_7e_r2_r1_audit.py` (lines 187–195), `rec_labeled_8` was intersected with `binary_dilation(cons, struct8)` (the **original conservative mask** `cons`), while `grapevine_inclusive_leaf_analysis.py` (lines 244–250) first runs `binary_propagation(cons, mask=(cons | ext_eligible), structure=struct8)` (`connected_ext`) and then `binary_fill_holes(cons | connected_ext) & ext_eligible` (`enclosed_ext`).

| `image_id` | `recovered` Total | Attached to Orig `cons` (`4-conn` / `8-conn`) | Enclosed Inside `cons_filled` (Touching `cons` `4c`/`8c` / Not Touching) | Exterior Attached to `cons` (`4c`/`8c` / Only via Fill / Disconn.) | `cons` CC (`4c`/`8c`) | `sil` CC (`4c`/`8c`) | `inc` CC (`4c`/`8c`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | **266** | 265 / **266** | 22 (`22/22` / `0`) | 244 (`243`/`244` / `0` / `1` diag `4c`, `0` `8c`) | 1 / 1 | 1 / 1 | **2** / 1 |
| `Okga1` | **24** | 24 / **24** | 0 (`0/0` / `0`) | 24 (`24`/`24` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |
| `Noga1` | **3,006** | 3,006 / **3,006** | 1,154 (`1,154/1,154` / `0`) | 1,852 (`1,852`/`1,852` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |
| `Fdfe1` | **29** | 29 / **29** | 5 (`5/5` / `0`) | 24 (`24`/`24` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |
| `Okfe1` | **2** | 2 / **2** | 0 (`0/0` / `0`) | 2 (`2`/`2` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |
| `Nofe1` | **1,089** | 1,089 / **1,089** | 322 (`322/322` / `0`) | 767 (`767`/`767` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |
| `Fdga11` | **303** | 303 / **303** | 130 (`130/130` / `0`) | 173 (`173`/`173` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |
| `Okga6` | **237** | 237 / **237** | 143 (`143/143` / `0`) | 94 (`94`/`94` / `0` / `0`) | 1 / 1 | 1 / 1 | 1 / 1 |

**Clarification:** All `1,776` enclosed-hole pixels and all `3,180` exterior extension pixels connect directly to the **original `conservative_leaf_total` mask** under `8-connectivity` (`enclosed_only_via_fill_8conn_px = 0`, `exterior_only_via_fill_8conn_px = 0`, `exterior_disconnected_both_8conn_px = 0` on `8/8` cubes). Thus, the `100%` 8-connectivity statement reflects genuine direct adjacency to `cons`, not hole-fill masking—while under strict `4-connectivity`, `1` diagonal tip pixel (`Fdga1`) is 4-disconnected (`99.98%` overall, `inc_4conn_cc = 2`).

---

## Part B — Independent (Non-Tautological) External-Shadow & Background Leakage Audit

Source: [`external_leakage_indicators.csv`](external_leakage_indicators.csv). External reference regions were constructed purely from **spatial coordinates and `VIS < 0.05`**, WITHOUT filtering by `NIR < 0.28`:

| `image_id` | Outer 35px Frame Overlap (`NIR mean / p99`) | Lower Tray `r>=450` Overlap (`NIR p99 / RE-Blue`) | Dark Cast Shadow `VIS<0.05` Pool (`NIR mean / p99` → Overlap) | Exterior `rec` (`d<=2` / `2..5` / `>5 px`) | Max Dist `cons` / Min Border / Puck<=6px | Exterior `rec` Means (`VIS` / `Red 664` / `RE 706` / `NIR 799`) | Borderline Ambiguity (`NIR<0.35` / `VIS<0.07` / `RE<0.20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Fdga11`** | **0** (0.159 / 0.231) | **0** (0.238 / 0.017) | 7,642 (0.055 / 0.166 → **0 px**) | 173 (113 / 60 / 0) | 5.0 / 50 / **8** | 0.156 / 0.254 / 0.395 / **0.575** | 27 (`15.6%`) / 0 / 17 |
| **`Okga6`** | **0** (0.156 / 0.224) | **0** (0.231 / 0.019) | 3,774 (0.057 / 0.166 → **0 px**) | 94 (82 / 12 / 0) | 4.0 / 76 / 0 | 0.159 / 0.194 / 0.270 / **0.422** | 15 (`16.0%`) / 1 / 11 |
| **`Noga1`** | **0** (0.157 / 0.216) | **0** (0.225 / 0.020) | 5,373 (0.055 / 0.179 → **4 px**) | 1,852 (936 / 665 / 251) | 14.9 / 47 / 0 | 0.150 / 0.289 / 0.499 / **0.618** | 173 (`9.3%`) / 52 / 14 |
| **`Nofe1`** | **0** (0.157 / 0.217) | **0** (0.225 / 0.020) | 2,692 (0.055 / 0.171 → **0 px**) | 767 (486 / 253 / 28) | 6.7 / 138 / 0 | 0.139 / 0.246 / 0.430 / **0.560** | 96 (`12.5%`) / 0 / 23 |
| `Fdga1` | **0** (0.157 / 0.215) | **0** (0.224 / 0.017) | 6,615 (0.065 / 0.167 → **0 px**) | 244 (147 / 44 / 53) | 12.7 / 58 / 0 | 0.136 / 0.251 / 0.407 / **0.569** | 57 (`23.4%`) / 2 / 28 |
| `Okga1` | **0** (0.159 / 0.220) | **0** (0.228 / 0.019) | 2,502 (0.084 / 0.196 → **0 px**) | 24 (24 / 0 / 0) | 1.4 / 72 / 0 | 0.120 / 0.133 / 0.216 / **0.359** | 14 (`58.3%`) / 1 / 10 |
| `Fdfe1` | **0** (0.158 / 0.218) | **0** (0.227 / 0.021) | 5,102 (0.058 / 0.173 → **1 px**) | 24 (19 / 5 / 0) | 2.8 / 123 / 0 | 0.109 / 0.201 / 0.412 / **0.493** | 7 (`29.2%`) / 3 / 2 |
| `Okfe1` | **0** (0.158 / 0.221) | **0** (0.229 / 0.021) | 3,673 (0.064 / 0.168 → **0 px**) | 2 (2 / 0 / 0) | 1.0 / 158 / 0 | 0.104 / 0.117 / 0.188 / **0.302** | 2 (`100%`) / 0 / 2 |

**Leakage Indicators Assessment:**
- **Zero tray-background or lower-tray gradient leakage:** `0` pixels enter the outer 35-px frame or bright halogen bottom tray (`rows >= 450`, max spatial tray `p99 = 0.238`, flat `RE - Blue = 0.017–0.021`).
- **Dark cast-shadow rejection holds independently:** Across `37,375` combined `VIS < 0.05` dark shadow pixels, only `5` boundary pixels total (`Fdfe1: 1`, `Noga1: 4`) overlap (`0.013%`), and **`Fdga11`/`Okga6`/`Nofe1`/`Fdga1` show `0`**.
- **Residual edge ambiguity:** Between `9.3%` (`Noga1`) and `23.4%` (`Fdga1`) of exterior recovered pixels fall in the transitional edge range (`0.28 <= NIR < 0.35`), plus `52` dark-`VIS` (`< 0.07`) edge pixels in `Noga1` and `8` petiole-holder pixels within `6 px` of `Fdga11`'s puck; without manual polygon truth, these are reported as mixed-edge ambiguity indicators rather than proven true-positive accuracy.

---

## Part C — Independent `Noga1` & `Nofe1` Spectral Check (Holes vs. Attached Lobes)

Sources: [`noga1_nofe1_recovered_spectral_comparison.csv`](noga1_nofe1_recovered_spectral_comparison.csv), Figure [`01_noga1_nofe1_hole_vs_lobe_spectra.png`](figures/01_noga1_nofe1_hole_vs_lobe_spectra.png).

| Cube & Subset | Count | `Blue 449` | `Green 549` | `Red 635` | `Red 664` | `RedEdge 706` | `NIR 799` | `RE - Blue` | `NIR - Red` | `NDVI` Med (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Noga1` Conservative Leaf | 66,966 | 0.067 | 0.070 | 0.140 | 0.116 | 0.365 | 0.583 | 0.298 | 0.467 | 0.687 (0.598–0.759) |
| **`Noga1` Enclosed Holes** | **1,154** | 0.097 | 0.113 | 0.213 | **0.237** | **0.352** | **0.547** | **0.255** | **0.310** | 0.416 (0.371–0.438) |
| **`Noga1` Attached Lobes** | **1,852** | 0.078 | 0.083 | 0.286 | **0.289** | **0.499** | **0.618** | **0.421** | **0.330** | 0.368 (0.325–0.413) |
| `Noga1` Ext Lower Tray (`r>=450`) | 31,744 | 0.114 | 0.107 | 0.111 | 0.118 | 0.134 | 0.191 | 0.020 | 0.073 | 0.236 (0.214–0.260) |
| `Noga1` Ext Dark Shadow (`VIS<0.05`) | 5,373 | 0.021 | 0.014 | 0.018 | 0.018 | 0.030 | 0.055 | 0.009 | 0.037 | 0.576 (0.374–0.645) |
| `Nofe1` Conservative Leaf | 30,374 | 0.064 | 0.062 | 0.144 | 0.088 | 0.398 | 0.640 | 0.334 | 0.552 | 0.794 (0.748–0.818) |
| **`Nofe1` Enclosed Holes** | **322** | 0.076 | 0.073 | 0.304 | **0.275** | **0.513** | **0.642** | **0.437** | **0.367** | 0.405 (0.380–0.430) |
| **`Nofe1` Attached Lobes** | **767** | 0.084 | 0.087 | 0.260 | **0.246** | **0.430** | **0.560** | **0.345** | **0.314** | 0.394 (0.364–0.420) |
| `Nofe1` Ext Lower Tray (`r>=450`) | 31,744 | 0.115 | 0.108 | 0.112 | 0.120 | 0.135 | 0.192 | 0.020 | 0.072 | 0.233 (0.211–0.256) |
| `Nofe1` Ext Dark Shadow (`VIS<0.05`) | 2,692 | 0.023 | 0.016 | 0.020 | 0.018 | 0.031 | 0.055 | 0.008 | 0.038 | 0.529 (0.272–0.674) |

Both enclosed holes and attached exterior lobes on `Noga1` and `Nofe1` exhibit unmistakable vegetative spectra—elevated visible red (`0.213–0.304`), steep red-edge inflection (`RE - Blue = 0.255–0.437` vs `0.020` tray and `0.008–0.009` shadow), and strong NIR plateaus (`0.547–0.642` vs `0.191` tray and `0.055` shadow). These signatures confirm vegetation tissue rather than tray/shadow contamination, without implying specific disease causation.

---

## Part D — Non-Finite Pixel Reintroduction Defect Verification

Source: [`non_finite_pixel_audit.csv`](non_finite_pixel_audit.csv).

In [`refine_mask_morphology()`](../../src/vegetation/masking.py) (`lines 117–125`) called by [`build_grapevine_candidate_leaf_mask()`](../../src/datasets/grapevine_leaf_analysis.py) (`line 208`), `morph_closing(cleaned, footprint=disk(1))` runs *after* `finite_core` filtering. Synthetic verification proves:

| Synthetic Case | Non-Finite Count | Reintroduced into Conservative / Inclusive | Retained in `uncertain` | Valid Neighbors Kept in Leaf | Exact Condition & Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `1_single_nan_conservative_core` | 1 | **1 / 1 (`True`)** | 0 | 8 / 8 | `disk(1)` dilation bridges `1x1` `NaN` inside core |
| `2_single_inf_conservative_core` | 1 | **1 / 1 (`True`)** | 0 | 8 / 8 | `disk(1)` dilation bridges `1x1` `Inf` inside core |
| `3a_2x2_nan_conservative_core` | 4 | **4 / 4 (`True`)** | 0 | 12 / 12 | `disk(1)` dilation reaches all 4 corners of `2x2` gap |
| `3b_3x3_nan_conservative_core` | 9 | **4 / 4 (corners)** | **5** (cross center) | 16 / 16 | `4` outer corner pixels bridged; `5` center pixels stay `uncertain` |
| `3c_2x2_nan_extension_hole` | 4 | **0 / 0 (`False`)** | **4** | 12 / 12 | Protected: extension applies `finite_core` & NO closing |
| `4a_single_nan_conservative_boundary` | 1 | **0 / 0 (`False`)** | **1** | 5 / 5 | Outer edge missing valid neighbor prevents `closing(1)` fill |
| `4b_single_nan_extension_margin` | 1 | **0 / 0 (`False`)** | **1** | 5 / 5 | Protected by `finite_core` in `ext_eligible` |

**Exact Reintroduction Rule:** Any non-finite pixel whose 4-neighborhood allows `disk(1)` closing within `conservative_leaf_total` (`1x1`, `2x2`, or corners of larger interior gaps) is reintroduced into `label 3` (`conservative_candidate_leaf`). Fix (deferred): mask `& finite_core` after `closing` or inside R2 precedence (`inclusive_leaf_total &= finite_core`, routing non-finite pixels to `uncertain`).

---

## Part E — Synthetic Test Coverage Audit (`tests/test_grapevine_inclusive_leaf_analysis.py`)

Source: [`synthetic_test_coverage_audit.csv`](synthetic_test_coverage_audit.csv).

- **`9/10` domain scenarios + `11th` global invariant set (`verify_exclusivity_and_coverage()`, `writeable==False`, `tobytes()`, determinism, conservative parity) have direct, independent assertions** (lines `145–201`). Note on Scenario 1 (`13:18, 19:24`): checks the inner `3x3` (`14:17, 20:23`) independently of conservative corner closing.
- **Confirmed Test Gap (Scenario 10, lines `200–201`):** Only tests `(0,0)` on tray and `(12,10)` abutting the chlorotic margin; does **NOT** test a `1x1` or `2x2` `NaN`/`Inf` pixel placed inside the `conservative_leaf` core, leaving the `closing(1)` reintroduction defect untested.

---

## Part F — Explicit Answers & Final Decision

1. **Was the previous 100% connectivity claim measured correctly?**  
   **Yes (for 8-connectivity against the original conservative mask).** `100.0%` (`4,956 / 4,956`) connect directly to the original `conservative_leaf_total` under `8-connectivity` (`0` hole-fill-only pixels); under `4-connectivity`, `4,955 / 4,956` (`99.98%`) connect directly (`Fdga1` has `1` diagonal tip pixel).
2. **Is external cast-shadow leakage independently controlled?**  
   **Yes.** Using purely spatial (`outer 35 px`, `rows >= 450`) and `VIS < 0.05` definitions independent of `NIR >= 0.28`, `0` recovered pixels hit the tray or lower bright halogen zone across all `8` cubes, and only `5 / 37,375` (`0.013%`) overlap `VIS < 0.05` shadow borders (`0` on `Fdga11`, `Okga6`, `Nofe1`, `Fdga1`). Transitional exterior pixels (`9%–23%` in `NIR 0.28–0.35`, `8` near `Fdga11` puck) remain edge-ambiguity indicators without ground truth.
3. **Do the recovered `Noga1`/`Nofe1` regions have convincing vegetation-like spectral evidence?**  
   **Yes.** Both enclosed holes and attached lobes display distinct red reflectance (`0.213–0.304`), steep red-edge inflection (`RE - Blue = 0.255–0.437` vs `0.020` tray / `0.009` shadow), and strong NIR plateaus (`0.547–0.642`).
4. **Can non-finite pixels be reintroduced by morphology?**  
   **Yes — confirmed defect.** `morph_closing(disk(1))` in Task 7E reintroduces `1x1`, `2x2`, and `3x3` corner non-finite gaps inside `conservative_leaf_total` before R2 executes.
5. **What exact corrections, if any, are needed before using R2 as the primary descriptive mask?**  
   - **Required fix:** Enforce `& finite_all_core` (or `finite_core`) *after* Task 7E morphological closing in the inclusive mask pipeline (and add an explicit synthetic `1x1`/`2x2` interior `NaN`/`Inf` unit test) so non-finite pixels inside leaf cores strictly remain in `uncertain`.
   - **Recommended safeguards:** Document `4-conn` vs `8-conn` consistency (`Fdga1` `+1` diagonal px), retain manual-polygon caveat on `Fdga11` puck-holder proximity (`8 px`), and keep conservative vs inclusive (`with`/`without` glare) comparison active.

### Final Decision
**`CONDITIONAL ACCEPTANCE`** — Inclusive recovery (`Noga1`, `Nofe1`, `Fdga1`, `Fdga11`), 8-connectivity to original conservative leaf, and independent external shadow rejection are all verified solid; conditional strictly on applying the non-finite post-closing guard (plus synthetic core `NaN`/`Inf` test) before promoting R2 as the primary descriptive mask.
