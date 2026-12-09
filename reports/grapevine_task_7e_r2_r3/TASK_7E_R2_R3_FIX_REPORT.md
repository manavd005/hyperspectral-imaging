# TASK 7E-R2-R3 — Post-Morphological Finite-Pixel Integrity Fix Report

**Project:** HyperCrop Health Intelligence  
**GitHub Checkpoint:** `10fe479bee605206544a3e7a58132399d7c5ac0c` (`main`)  
**Fix Module:** [`src/datasets/grapevine_leaf_analysis.py`](../../src/datasets/grapevine_leaf_analysis.py) (`build_grapevine_candidate_leaf_mask`)  
**Regression Tests:** [`tests/test_grapevine_leaf_analysis.py`](../../tests/test_grapevine_leaf_analysis.py), [`tests/test_grapevine_inclusive_leaf_analysis.py`](../../tests/test_grapevine_inclusive_leaf_analysis.py)  
**Supporting Artifacts:** [`synthetic_finite_pixel_matrix.csv`](synthetic_finite_pixel_matrix.csv), [`valid_pixel_parity_8cubes.csv`](valid_pixel_parity_8cubes.csv), [`dataset_md5_verification.csv`](dataset_md5_verification.csv), [`analysis_metadata.json`](analysis_metadata.json)

---

## 1. Implementation Summary

Applied a minimal, single-site fix inside `build_grapevine_candidate_leaf_mask()` in [`src/datasets/grapevine_leaf_analysis.py`](../../src/datasets/grapevine_leaf_analysis.py) without modifying `src/vegetation/masking.py` (`refine_mask_morphology()`), `src/datasets/grapevine_inclusive_leaf_analysis.py`, segmentation thresholds, spectral index formulas, or existing reports/raw cubes.

- All non-finite (`NaN`, `+Inf`, `-Inf`) pixels inside the conservative leaf core, along conservative leaf boundaries, and inside inclusive leaf extension regions are excluded from leaf masks and routed deterministically to `uncertain` (`label == 2`).
- For all valid pixels across all `8` authenticated Specim IQ Grapevine POC cubes (`doi:10.57745/WW7TY7`), both conservative (`{0..4}`) and inclusive (`{0..6}`) masks match Task `7E` and Task `7E-R2` bit-for-bit.

---

## 2. Root Cause of the Original Defect

In `build_grapevine_candidate_leaf_mask()` (`src/datasets/grapevine_leaf_analysis.py`):
1. `finite_core = np.isfinite(vis_mean) & np.isfinite(n64) & np.isfinite(ndvi_map)` properly gated `leaf_spectral` *before* morphology (`line 201–206`), turning non-finite interior leaf pixels to `False`.
2. Next, `refine_mask_morphology(..., apply_closing=(cfg.closing_radius > 0), closing_radius=1, ...)` executed `morph_closing(cleaned, footprint=disk(1))` in `src/vegetation/masking.py`. Because `closing(disk(1))` dilates then erodes spatial boolean holes, it bridged `1x1` (`100%`), `2x2` (`100%`), and `3x3` outer corner (`4/9`) interior gaps where valid leaf surrounded non-finite pixels.
3. Post-morphology at line 218 previously checked only `candidate_leaf_total = candidate_leaf_total & (~calibration_puck)`—omitting `& finite_core`.
4. `build_grapevine_inclusive_candidate_leaf_mask()` then inherited `cons_res.candidate_leaf_total` directly as its frozen conservative base (`cons_total`), carrying any closed non-finite pixels into `conservative_candidate_leaf` (`label 3`).

---

## 3. Exact Correction

In `src/datasets/grapevine_leaf_analysis.py` (line 218, immediately following `refine_mask_morphology(...)`):

```python
        # Ensure morphology never bleeds into calibration_puck or reintroduces non-finite pixels
        candidate_leaf_total = candidate_leaf_total & finite_core & (~calibration_puck)
```

- **Why finite-pixel integrity is guaranteed downstream:**
  - In Task `7E` (`build_grapevine_candidate_leaf_mask`): `candidate_leaf_total` strictly intersects `finite_core`; `potential_specular_glare` and `candidate_leaf` are subsets of `candidate_leaf_total`; `background` intersects `finite_core`; so remaining non-finite pixels fall into `uncertain` (`label == 2`) unless overridden by `calibration_puck`.
  - In Task `7E-R2` (`build_grapevine_inclusive_candidate_leaf_mask`): `cons_total = cons_res.candidate_leaf_total` now excludes non-finite core pixels; `ext_eligible` (`line 230`) requires `finite_core`; `connected_ext` and `enclosed_ext` propagate strictly within `ext_eligible`; `internal_shadow_candidate` (`line 274`) and `background` (`line 284`) both require `finite_core`; therefore invalid pixels cannot enter `{0, 3, 4, 5, 6}` and land strictly in `uncertain` (`label == 2`).

---

## 4. Independent Synthetic Regression Test Results

Source: [`synthetic_finite_pixel_matrix.csv`](synthetic_finite_pixel_matrix.csv).

| Scenario | Description | Injected Invalid Px | Cons. Leaf Px | Cons. Uncertain Px | Inc. Leaf Px | Inc. Uncertain Px | Valid Neighbors & Other Classes Preserved | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | `1x1` `NaN` inside conservative core | 1 | `0` | `1` | `0` | `1` | 8/8 valid neighbors kept `label 3` | **PASS** |
| **B** | `1x1` `+Inf` inside conservative core | 1 | `0` | `1` | `0` | `1` | 8/8 valid neighbors kept `label 3` | **PASS** |
| **C** | `1x1` `-Inf` inside conservative core | 1 | `0` | `1` | `0` | `1` | 8/8 valid neighbors kept `label 3` | **PASS** |
| **D** | `2x2` `NaN` block inside conservative core | 4 | `0` | `4` | `0` | `4` | 12/12 ring neighbors kept `label 3` | **PASS** |
| **E** | `2x2` `Inf` block inside conservative core | 4 | `0` | `4` | `0` | `4` | 12/12 ring neighbors kept `label 3` | **PASS** |
| **F** | `3x3` `NaN` block inside conservative core (all 4 corners checked) | 9 | `0` | `9` | `0` | `9` | 16/16 ring neighbors kept `label 3` | **PASS** |
| **G** | `1x1` `NaN` on conservative boundary | 1 | `0` | `1` | `0` | `1` | Adjacent blade pixels kept `label 3` | **PASS** |
| **H** | `1x1` `+Inf` in inclusive extension lobe | 1 | `0` | `1` | `0` | `1` | 8/8 extension neighbors kept `label 4` | **PASS** |

---

## 5. Focused & Full Regression Suite Results

1. **Focused Conservative Tests (`python3 -m pytest -ra tests/test_grapevine_leaf_analysis.py`):** **`10 passed`** in `25.22s` (`3` prior + `7` new parametrized cases `A–G`).
2. **Focused Inclusive Tests (`python3 -m pytest -ra tests/test_grapevine_inclusive_leaf_analysis.py`):** **`10 passed`** in `21.47s` (`2` prior + `8` new parametrized cases `A–H`).
3. **All Grapevine Tests (`python3 -m pytest -ra tests/test_grapevine*.py`):** **`41 passed`** in `102.30s` (`0:01:42`).
4. **Full Regression Suite (`python3 -m pytest -ra`):** **`180 passed, 0 failed, 0 skipped, 10 warnings`** in `103.92s` (`0:01:43`).
   - Count delta vs prior baseline (`165` → `180`): `+15` new self-contained synthetic regression tests (`+7` in `test_grapevine_leaf_analysis.py` + `+8` in `test_grapevine_inclusive_leaf_analysis.py`).
   - Warnings (`10`): pre-existing advisory `rasterio` `NotGeoreferencedWarning` and `tifffile` `DeprecationWarning` on synthetic GeoTIFF fixtures.

---

## 6. Eight-Cube Validation & Valid-Pixel Parity Comparison

Sources: [`dataset_md5_verification.csv`](dataset_md5_verification.csv), [`valid_pixel_parity_8cubes.csv`](valid_pixel_parity_8cubes.csv).

- **Raw File Integrity:** All `8` `.dat` (`213,909,504 B`) + `8` `.hdr` (`2,007 B`) files match `GRAPEVINE_POC_SAMPLE_MANIFEST` MD5 checksums before and after evaluation, with `0` non-finite voxels present in any of the `8` cubes (`512 × 512 × 204` `float32`).
- **Bit-for-Bit Parity (`8 / 8` Exact Match):** Every cube (`Fdga1`, `Okga1`, `Noga1`, `Fdfe1`, `Okfe1`, `Nofe1`, `Fdga11`, `Okga6`) produces **`np.array_equal == True`** on `label_map` against both [`reports/grapevine_task_7e/masks/`](../grapevine_task_7e/masks/) (`conservative`) and [`reports/grapevine_task_7e_r2/masks/`](../grapevine_task_7e_r2/masks/) (`inclusive`), preserving all leaf, glare, internal shadow, puck, uncertain, and background pixel counts identically.

---

## 7. Remaining Limitations

- Conservative mask `finite_core` checks finiteness across the bands used by masking (`Blue`, `Green`, `Red`, `NIR`, `NDVI`), and inclusive `finite_core` adds `Red-Edge` (`705.57 nm`). Inside `build_grapevine_candidate_leaf_mask()`, an isolated non-finite value strictly restricted to an unused spectral band (not in Blue/Green/Red/NIR) would not exclude the pixel from conservative masking—consistent with Task `7E` masking semantics (spectral summary routines still guard with `np.isfinite`).
- Calibration puck seed closing (`puck_core` via `refine_mask_morphology`) was intentionally left untouched so calibration-puck segmentation behavior remains identical.
- General repository docs (`README.md`, `PROJECT_STATUS.md`, `KNOWN_LIMITATIONS.md`, `NEXT_STEPS.md`) remain unchanged awaiting a dedicated doc-sync task; supervised disease ML on the 8-cube POC remains `NO-GO`.
