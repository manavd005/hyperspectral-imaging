# TASK 7E-R2 — Inclusive Multi-Cue Grapevine Leaf Mask Validation Report

**Project:** HyperCrop Health Intelligence  
**New Module:** [`src/datasets/grapevine_inclusive_leaf_analysis.py`](../../src/datasets/grapevine_inclusive_leaf_analysis.py) (`build_grapevine_inclusive_candidate_leaf_mask()`)  
**CLI Runner:** [`scripts/analyze_grapevine_inclusive_leaf_spectra.py`](../../scripts/analyze_grapevine_inclusive_leaf_spectra.py)  
**Unit Tests:** [`tests/test_grapevine_inclusive_leaf_analysis.py`](../../tests/test_grapevine_inclusive_leaf_analysis.py)  
**Baseline Preserved (Unchanged):** Task 7E ([`src/datasets/grapevine_leaf_analysis.py`](../../src/datasets/grapevine_leaf_analysis.py)) & Task 7E-R1 ([`reports/grapevine_task_7e_audit/`](../grapevine_task_7e_audit/TASK_7E_R1_MASK_BIAS_AUDIT.md))  
**Analysis Date (UTC):** `2026-12-08T20:14:04Z`  
**Decision:** **`CONDITIONAL ACCEPTANCE`** (Recommended exploratory mask for descriptive spectral/index analysis alongside Task 7E conservative baseline; no ground-truth lesion segmentation or ML claims)

---

## 1. Objective & Design Rationale (Multi-Cue vs. Global NDVI Thresholding)

Task 7E-R1 demonstrated that the conservative Task 7E baseline (`NDVI >= 0.45 & NIR >= 0.18`) systematically assigns bright-red/anthocyanin-enriched discoloured leaf tissue (`Noga1`: `3,078` high-NIR pixels including `1,893` enclosed interior holes; `Nofe1`: `1,084` pixels including `324` holes; `Fdga1` and `Fdga11` red margins) into `uncertain`, while `Okga1` drops `596` dark leaf-fold pixels (`NDVI median 0.888`, `NIR < 0.18`). Simultaneously, Task 7E-R1 proved that lowering `leaf_ndvi_min` globally to `0.35` with `NIR >= 0.18` leaks into elevated-NIR tray/cast-shadow penumbras on `Fdga11` and `Okga6`.

To recover plausible discoloured leaf tissue and isolate internal leaf-fold shadows **without admitting cast tray shadows, tray illumination gradients, or calibration puck halos**, [`build_grapevine_inclusive_candidate_leaf_mask()`](../../src/datasets/grapevine_inclusive_leaf_analysis.py) combines **spectral cues**, **spatial connectivity/enclosure cues**, and **shadow separation** while leaving the frozen Task 7E conservative baseline intact.

---

## 2. Method & 7-Class Deterministic Precedence (`GrapevineInclusiveMaskConfig`)

Every pixel in `(H, W)` is partitioned exclusively into 1 of 7 classes (`0..6`) in strict order:

1. **Precedence 1 — `calibration_puck` (`1`):** Reuses frozen Task 7E puck/halo/dark-holder segmentation (`VIS_mean >= 0.50 & NDVI < 0.20`, `2 px` edge `NDVI < 0.35`, `4 px` holder rim `VIS < 0.08 & NDVI < 0.45`). Never overwritten by leaf recovery.
2. **Precedence 2 — Conservative Leaf Core (`conservative_leaf_total`):** Exact unmodified Task 7E `build_grapevine_candidate_leaf_mask()` mask (`NDVI >= 0.45 & NIR >= 0.18` + `opening(1)`, `closing(1)`, `min_component >= 100 px`).
3. **Precedence 3 — `inclusive_leaf_extension` (Recovered Pixels):** Pixels outside `{1}` and conservative leaf require **BOTH** spectral leaf evidence **and** spatial attachment/enclosure:
   - *Spectral cues:* `finite_core`, `NDVI >= 0.25`, `NIR (798.77 nm) >= 0.28` (strictly above max bottom-tray gradient `0.2663`), `VIS_mean < 0.35`, `Blue (449.35 nm) < 0.22`, `NIR >= Green`, and positive vegetative red-edge/NIR inflection (`RedEdge 705.57 - Blue >= 0.08`, `NIR - Red 663.81 >= 0.12`, `NIR - Green 548.55 >= 0.15`).
   - *Spatial cues:* 8-connected propagation (`scipy.ndimage.binary_propagation`) seeded strictly from `conservative_leaf_total` bounded by Euclidean distance `<= 24.0 px` from conservative leaf, OR remaining enclosed interior holes (`binary_fill_holes`) meeting the same spectral cues. *Zero blind dilation and zero disconnected tray blobs.* No `opening(1)` is applied to the extension, also recovering thin `1–2 px` petioles and sharp serration tips nibbled by Task 7E `opening(1)`.
4. **Precedence 4 — `potential_specular_glare` (`5`) vs. Non-Glare (`3`, `4`):** Evaluated across `inclusive_leaf_total = conservative_leaf_total | recovered_pixels` using the audited physical glare rule (`>= 3` interior bands in `[410, 985) nm` `> 1.0` OR broadband highlight `VIS_mean >= 0.35 & NIR >= 0.90`). Non-glare splits cleanly into `conservative_candidate_leaf` (`3`) and `inclusive_leaf_extension` (`4`).
5. **Precedence 5 — `internal_shadow_candidate` (`6`):** Pixels strictly **enclosed inside** `binary_fill_holes(inclusive_leaf_total)` outside leaf and puck, with vegetative chlorophyll absorption (`NDVI >= 0.40`) and low-to-moderate NIR (`0.02 <= NIR < 0.28`). External cast shadows are strictly excluded by silhouette enclosure.
6. **Precedence 6 — `background` (`0`):** Remaining pixels satisfying frozen tray bounds (`NDVI < 0.42 & NIR < 0.27 & VIS_mean < 0.35`).
7. **Precedence 7 — `uncertain` (`2`):** All unresolved remaining pixels (exterior cast tray shadows, ambiguous tray-edge transition pixels, detached fragments `< 100 px`, non-finite pixels).

---

## 3. Per-Cube Mask Areas & Spatial Distribution (`8/8` Cubes)

Source: [`inclusive_mask_summary.csv`](inclusive_mask_summary.csv) (`262,144` px per cube)

| `image_id` | Symptom (Variety) | Conservative Leaf (`%`) | Inclusive Leaf Total (`%`) | Recovered (`+%` of Cons. / Holes / Ext.) | Max / Med Dist (`px`) | Internal Shadow (`6`) | Glare (`5`) | Puck (`1`) | Background (`0`) | Uncertain (`2`, `%`) | 4-Conn CC (`Largest %`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | FD (Gamay) | 69,052 (26.34%) | 69,318 (26.44%) | `+266` (`+0.39%`: 22 / 244) | 12.7 / 1.4 | 0 | 2,665 (3.84%) | 2,528 | 184,644 (70.44%) | 5,654 (2.16%) | 2* (`99.999%`) |
| `Okga1` | Healthy (Gamay) | 59,948 (22.87%) | 59,972 (22.88%) | `+24` (`+0.04%`: 0 / 24) | 1.4 / 1.0 | **591** | 612 (1.02%) | 2,534 | 196,746 (75.05%) | 2,301 (0.88%) | 1 (`100.0%`) |
| `Noga1` | Water stress (Gamay) | 66,966 (25.55%) | 69,972 (26.69%) | **`+3,006` (`+4.49%`: 1,154 / 1,852)** | 14.9 / 1.4 | **710** | 133 (0.19%) | 2,696 | 184,726 (70.47%) | 4,040 (1.54%) | 1 (`100.0%`) |
| `Fdfe1` | FD (Fer) | 31,482 (12.01%) | 31,511 (12.02%) | `+29` (`+0.09%`: 5 / 24) | 2.8 / 1.0 | 1 | 4 (0.01%) | 2,700 | 223,153 (85.13%) | 4,779 (1.82%) | 1 (`100.0%`) |
| `Okfe1` | Healthy (Fer) | 33,593 (12.81%) | 33,595 (12.82%) | `+2` (`+0.01%`: 0 / 2) | 1.0 / 1.0 | 7 | 54 (0.16%) | 2,652 | 222,939 (85.04%) | 2,951 (1.13%) | 1 (`100.0%`) |
| `Nofe1` | Water stress (Fer) | 30,374 (11.59%) | 31,463 (12.00%) | **`+1,089` (`+3.59%`: 322 / 767)** | 6.7 / 1.4 | 0 | 0 (0.00%) | 2,762 | 226,291 (86.32%) | 1,628 (0.62%) | 1 (`100.0%`) |
| `Fdga11` | FD (Gamay) | 32,296 (12.32%) | 32,599 (12.44%) | `+303` (`+0.94%`: 130 / 173) | 5.0 / 1.4 | 20 | 4,883 (14.98%) | 2,374 | 220,362 (84.06%) | 6,789 (2.59%) | 1 (`100.0%`) |
| `Okga6` | Healthy (Gamay) | 35,203 (13.43%) | 35,440 (13.52%) | `+237` (`+0.67%`: 143 / 94) | 4.0 / 1.0 | 5 | 847 (2.39%) | 2,398 | 221,762 (84.60%) | 2,539 (0.97%) | 1 (`100.0%`) |

*\*Note on `Fdga1`: 8-connected propagation recovered a single diagonal tip pixel (`1` px) which Python's 4-connected `ndimage.label()` counts as a 2nd 4-connected component (`69,317` + `1` px = `99.999%` largest).*

### Comparison Against Task 7E-R1 Uncertain-Region Audit
- **`Noga1`:** Recovered **`3,006`** of the **`3,078`** (`97.7%`) high-NIR red-region pixels identified in Task 7E-R1 (`1,154` interior red holes + `1,852` attached red lobes up to `14.9 px` deep) AND isolated **`710`** enclosed dark crevice/fold shadow pixels into `internal_shadow_candidate`.
- **`Nofe1`:** Recovered **`1,089`** pixels (`322` enclosed holes + `767` left-margin red blotches, matching Task 7E-R1's `1,084` high-NIR uncertain target `100%` + `5` additional border pixels).
- **`Fdga1` & `Fdga11`:** Recovered **`266`** and **`303`** high-NIR red tooth/blotch pixels (vs. `371` / `332` in R1), **with zero right-edge tray cast-shadow leakage** (`Fdga11` cast shadow stays `6,789` uncertain; `Fdfe1` stays `4,779`).
- **`Okga1`:** Separated **`591`** of **`596`** enclosed dark self-shadow fold pixels into `internal_shadow_candidate` while leaving healthy blade unchanged (`+0.04%`).

---

## 4. Spectral & Vegetation Index Sensitivity (Part E)

Sources: [`recovered_region_summary.csv`](recovered_region_summary.csv), [`inclusive_spectral_comparison.csv`](inclusive_spectral_comparison.csv), [`inclusive_index_sensitivity.csv`](inclusive_index_sensitivity.csv), Figure [`01_spectral_sensitivity_8cubes.png`](figures/01_spectral_sensitivity_8cubes.png).

### 4.1 Recovered & Internal-Shadow Mean Reflectance vs. Leaf Baseline (`798.77 nm` & Visible/Red-Edge)

| `image_id` | Recovered `Green 549` | Recovered `Red 664` | Recovered `Red-Edge 706` | Recovered `NIR 799` | Conservative `NIR 799` | Inclusive `NIR 799` (All) | Inclusive `NIR 799` (Excl. Glare) | Internal Shadow `NIR 799` (`N>=20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | 0.0795 | 0.2551 | 0.4097 | 0.5816 | 0.7411 | 0.7405 | 0.7303 | — (`n=0`) |
| `Okga1` | 0.1259 | 0.1330 | 0.2158 | 0.3593 | 0.6512 | 0.6511 | 0.6479 | **0.1528** (`n=591`) |
| `Noga1` | 0.0945 | **0.2689** | 0.4426 | **0.5912** | 0.5831 | 0.5834 | 0.5827 | **0.1236** (`n=710`) |
| `Fdfe1` | 0.0902 | 0.2071 | 0.4220 | 0.5071 | 0.6933 | 0.6931 | 0.6931 | — (`n=1`) |
| `Okfe1` | 0.0956 | 0.1173 | 0.1878 | 0.3019 | 0.7455 | 0.7455 | 0.7451 | — (`n=7`) |
| `Nofe1` | 0.0832 | **0.2547** | 0.4543 | **0.5846** | 0.6404 | 0.6384 | 0.6384 | — (`n=0`) |
| `Fdga11` | 0.1185 | **0.2737** | 0.4200 | **0.6142** | 0.7371 | 0.7359 | 0.6960 | **0.1517** (`n=20`) |
| `Okga6` | 0.1678 | 0.2213 | 0.2962 | 0.4706 | 0.7662 | 0.7642 | 0.7596 | — (`n=5`) |

- **Mean NIR invariance:** Adding recovered pixels shifts whole-leaf mean `798.77 nm` reflectance by **`<= 0.0020`** across all `8/8` cubes because recovered red pixels possess genuine leaf NIR plateaus (`0.471–0.614` on recovered blotches/margins), whereas tray cast shadows stay excluded (`~0.05–0.07`).

### 4.2 Vegetation Indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`; `NDWI` Stays `Unavailable`)

| `image_id` | `NDVI` Cons → Inc (`Δ Mean` / `Excl.Glare`) | `NDRE` Cons → Inc (`Δ Mean`) | `GNDVI` Cons → Inc (`Δ Mean`) | `SAVI` Cons → Inc (`Δ Mean` / `Excl.Glare`) | `PRI` Cons → Inc (`Δ Mean`) | `NDWI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fdga1` | 0.7557 → 0.7543 (`-0.0014` / 0.7544) | 0.2186 → 0.2185 (`-0.0001`) | 0.8268 → 0.8264 (`-0.0003`) | 0.7029 → 0.7016 (`-0.0013` / 0.6983) | -0.0011 → -0.0012 (`-0.0001`) | Unavailable |
| `Okga1` | 0.8243 → 0.8242 (`-0.0001` / 0.8243) | 0.4693 → 0.4693 (`-0.0001`) | 0.6086 → 0.6085 (`-0.0001`) | 0.7089 → 0.7088 (`-0.0001` / 0.7075) | +0.0097 → +0.0097 (`-0.0000`) | Unavailable |
| `Noga1` | 0.6762 → 0.6635 (**`-0.0128`** / 0.6636) | 0.2449 → 0.2411 (`-0.0038`) | 0.7905 → 0.7874 (`-0.0031`) | 0.5741 → 0.5646 (**`-0.0096`** / 0.5644) | -0.0433 → -0.0444 (`-0.0011`) | Unavailable |
| `Fdfe1` | 0.8147 → 0.8143 (`-0.0004` / 0.8144) | 0.3093 → 0.3092 (`-0.0002`) | 0.8346 → 0.8345 (`-0.0001`) | 0.7243 → 0.7240 (`-0.0003` / 0.7239) | -0.0189 → -0.0189 (`+0.0000`) | Unavailable |
| `Okfe1` | 0.8317 → 0.8317 (`-0.0000` / 0.8317) | 0.4820 → 0.4820 (`-0.0000`) | 0.6184 → 0.6184 (`-0.0000`) | 0.7682 → 0.7682 (`-0.0000` / 0.7680) | +0.0154 → +0.0154 (`-0.0000`) | Unavailable |
| `Nofe1` | 0.7636 → 0.7508 (**`-0.0128`** / 0.7508) | 0.2374 → 0.2336 (`-0.0037`) | 0.8250 → 0.8221 (`-0.0029`) | 0.6710 → 0.6604 (**`-0.0106`** / 0.6604) | -0.0712 → -0.0723 (`-0.0010`) | Unavailable |
| `Fdga11` | 0.7625 → 0.7590 (`-0.0035` / 0.7654) | 0.2624 → 0.2618 (`-0.0006`) | 0.8130 → 0.8118 (`-0.0012`) | 0.6964 → 0.6933 (`-0.0031` / 0.6837) | -0.0309 → -0.0316 (`-0.0008`) | Unavailable |
| `Okga6` | 0.7993 → 0.7964 (`-0.0029` / 0.7974) | 0.4358 → 0.4344 (`-0.0014`) | 0.5676 → 0.5670 (`-0.0006`) | 0.7477 → 0.7447 (`-0.0029` / 0.7440) | +0.0132 → +0.0128 (`-0.0004`) | Unavailable |

**Materiality Assessment:**
- Spectral rankings, `NDRE`/`GNDVI`/`PRI` distributions (`delta <= 0.0038`), and cross-sample patterns remain **qualitatively unchanged**, while **`NDVI` (`-0.0128`) and `SAVI` (`-0.0096` / `-0.0106`) on `Noga1`/`Nofe1` are now un-censored** rather than biased upward by dropping high-red blotches.
- Glare counts track cleanly (`Fdga11`: `4,870 -> 4,883`, `Fdga1`: `2,657 -> 2,665`, `Okga6`: `827 -> 847`, `Noga1`: `124 -> 133`), shifting `Fdga11` NIR mean by `+0.0400` (`0.7359` vs `0.6960` excl. glare) with `< 0.011` shifts on all other cubes.

---

## 5. Spatial Validation, Figures & Synthetic Test Coverage

- **Visual Figures Reviewed:**
  - All-8 overview grid: [`00_conservative_vs_inclusive_8cubes.png`](figures/00_conservative_vs_inclusive_8cubes.png)
  - All-8 spectral grid: [`01_spectral_sensitivity_8cubes.png`](figures/01_spectral_sensitivity_8cubes.png)
  - Individual conservative-vs-inclusive 4-panel overlays: [`Noga1`](figures/per_sample_panels/Noga1_2020-09-10_018_r2_comparison.png), [`Nofe1`](figures/per_sample_panels/Nofe1_2020-09-10_043_r2_comparison.png), [`Fdga1`](figures/per_sample_panels/Fdga1_2020-09-10_003_r2_comparison.png), [`Fdga11`](figures/per_sample_panels/Fdga11_2020-09-10_075_r2_comparison.png), [`Okga1`](figures/per_sample_panels/Okga1_2020-09-10_013_r2_comparison.png) (plus `Fdfe1`, `Okfe1`, `Okga6`).
- **Spatial Plausibility:** In `Noga1` and `Nofe1`, recovered cyan regions strictly trace visible red blotches, leaf lobes, and interior holes without overflowing into exterior gold cast shadows. In `Fdga11` and `Okga6`, right-side tray shadows remain cleanly un-contaminated (`uncertain`), and `Okga1`'s purple patches map squarely onto dark internal self-shadow folds.
- **Test Coverage ([`tests/test_grapevine_inclusive_leaf_analysis.py`](../../tests/test_grapevine_inclusive_leaf_analysis.py)):** Covers all 10 required synthetic cases (red internal holes, chlorotic outer margin, enclosed internal fold shadow, low-NIR & elevated-NIR exterior cast shadows, elevated-NIR tray gradient vs disconnected high-NIR patch, calibration puck + dark holder adjacency, 1-px petiole connection, small detached fragments, multi-band & broadband glare vs bright diffuse NIR leaf tissue, non-finite margin/tray pixels) plus determinism, array immutability, Task 7E parity, and `NDWI == Unavailable`.

---

## 6. Unresolved Ambiguities, Scientific Limitations & Decision

- **Remaining Ambiguities:**
  1. `Fdfe1` dark/red regions adjacent to right-edge folded margins (`29` px recovered; `1` interior shadow) and `Fdga11` deeply shaded curled crevices bordering the right exterior remain partially ambiguous without stereo geometry or manual pixel polygons.
  2. Extremely thinned sub-pixel translucent edges (`0.18 <= NIR < 0.28`, `NDVI ~ 0.35–0.44`) are intentionally left in `uncertain` (`1.5%–2.6%`) to prevent tray-gradient mixing.
  3. Notice `1`-pixel diagonal 8-connected extension tips (`Fdga1` `+1` px under 4-connected `ndimage.label`).
- **Dataset Limitations Preserved:** One leaf per `(location, variety, symptom)` cell (`n=8` total), no `vine_plant_id`, no pixel-level masks, no severity ground truth, no per-leaf PCR confirmation; water stress and flavescence dorée overlap spectrally; zero disease classification, significance testing, or generalization claims made.

### Final Recommendation
- **Decision:** **`CONDITIONAL ACCEPTANCE`** — Suitable for **exploratory descriptive leaf-level spectral and feature analysis** alongside the conservative Task 7E baseline (reducing red-tissue censoring on `Noga1`, `Nofe1`, `Fdga1`, `Fdga11` without tray/cast-shadow bleed), subject to explicit non-ground-truth disclaimers and no premature supervised ML training.
