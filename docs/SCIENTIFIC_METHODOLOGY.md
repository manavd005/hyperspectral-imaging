# Scientific Methodology & Governance Principles

HyperCrop Health Intelligence enforces strict separation between **established mathematical/structural processing** and **unverified scientific hypotheses**, preventing common remote-sensing and spectral ML pitfalls (data leakage, uncalibrated Raw DN confounding, circular NDVI optimization, and label conflation).

---

## 1. Established Core Signal & Spatial Methods

1. **Dynamic Wavelength Selection (`src/vegetation/wavelength_selection.py`):**
   - Never hardcodes band indices (e.g., `band[40]`); resolves nearest available wavelength within explicit tolerance `±Δλ` and marks out-of-range indices (e.g., `NDWI` on VNIR-only cubes) explicitly as `UNAVAILABLE`.
2. **Spectral-Only Filtering (`src/preprocessing/smoothing.py`):**
   - Savitzky-Golay smoothing operates strictly along `axis=2` (spectral axis), preserving pixel spatial sharpness and boundary localization.
3. **Normalization ≠ Radiometric Calibration (`src/preprocessing/normalization.py`):**
   - Min-max, Z-score standardization, and L2 normalization modify numerical scaling for visualization/modeling convenience and explicitly flag `is_radiometric_reflectance = False`.
   - Physical reflectance requires white reference (`Spectralon SRS99` $I_0(\lambda)$ with calibrated $R_{\text{panel}}(\lambda)$) and dark current ($I_d(\lambda)$): $R(\lambda) = \frac{I(\lambda) - I_d(\lambda)}{I_0(\lambda) - I_d(\lambda)}$. Because $R_{\text{panel}}(\lambda)$ and panel ROI bounds are absent locally, Raw DN is never relabeled as reflectance.
4. **Canopy Masking ≠ Disease Diagnosis (`src/vegetation/masking.py`):**
   - `NDVI >= threshold` + `skimage` morphology separates candidate plant canopy from soil/tray background while preserving exact 1:1 `[row, col]` pixel correspondence into `FeatureMatrix`.
5. **Leakage-Free Dimensionality Reduction & Splitting:**
   - `LeakageFreePCATransformer` supports explicit `fit_on_train_only` fitting parameters solely on `X_train` before projecting `val`/`test`.
   - `split_dataset()` partitions strictly at `biological_group_id` / `plant_id` / `source_image_id` granularity so repeated observations of a plant or pixels from one scan never span train and test sets.

---

## 2. Independent Coordinate Registration Methodology (`src/datasets/wheat_septoria_coordinates.py`)

Because MATLAB R2021a crop anchors are omitted from `doi:10.57745/WVP0FJ`, naive overlay or NDVI maximization is circular and scientifically invalid. Our audit (`evaluate_independent_group_registration`) enforces:

- **Disjoint Fitting vs. Validation Landmarks:**
  - *Fitting (`F`):* Broadband gray Otsu centerlines (`L_0`, plus `L_2` if present) fit candidate offset `dc_fit` (`[90, 125]` VNIR; `[-13, 0]` SWIR) on non-NDVI intensity strips excluding bright Spectralon rows (`compute_swir_strip_gray`).
  - *Validation (`V`):* Vertical intensity-gradient boundaries (`argmax/argmin dI/dy`) on a **strictly held-out leaf (`L_1`)** measure out-of-sample alignment residual (`val_rmse_px`, `val_max_error_px`, `fit_val_dc_gap_px`).
- **Four Conservative Decision States (`PARTIALLY_VERIFIED`, `AMBIGUOUS`, `QC_FAILED`, `INSUFFICIENT_EVIDENCE`):**
  - Flat/horizontal leaves cannot localize `dc` horizontally and are flagged `AMBIGUOUS` (e.g., `67.4%` of SWIR scans at `0.75 mm/px`).
  - Mismatches above thresholds trigger `QC_FAILED` and preserve raw `(col0, col1)` coordinates intact.
  - Even passing groups are capped strictly at **`PARTIALLY_VERIFIED`** with `labelled_pixel_export_allowed = False`.

---

## 3. Epistemic Distinctions for Multi-Date & Experimental Claims

1. **Metadata Match ≠ Plausible Biological Continuity ≠ Verified Physical Leaf:**
   - Identical `POT{pot:02d}_{side}_L{leaf}` keys across dates prove string equality only; documented vertical tray re-mounting shifts (`35.3 px` median, up to `100.9 px` in SWIR), `17` non-monotonic scans, rank swaps (`POT21_G`), and leaf omission/reappearance (`POT33_G_L2`) block asserting physical leaf identity without tag provenance.
2. **Treatment Assignment ≠ Confirmed Symptomatic Leaf ≠ Pixel Disease Mask:**
   - Static `Infected` vs `Non-infected` treatment labels identify inoculation group, not active visual symptoms on a specific `dpi` (especially `-1 dpi` pre-inoculation or asymptomatic intervals) and never justify training pixel-level lesion classifiers on whole-leaf outlines.
