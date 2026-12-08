---
trigger: always_on
description: Mandatory scientific, radiometric, geometric, and anti-leakage guardrails for HyperCrop Health Intelligence.
---

# Hyperspectral Scientific Safeguards

1. **Genuine Hyperspectral Data Only:** Ingest multi-band scientific cubes (`GeoTIFF`, spectral band TIFF folders, ENVI `.hdr` + `.hyspex`). Always reject `.jpg`, `.png`, `.bmp`, `.gif`, and RGB previews as spectral inputs.
2. **RGB Previews Are Not Hyperspectral Cubes:** Never extract model features from preview `.jpg` files or treat reconstructed RGB/994 nm previews as calibrated cubes.
3. **Raw DN Is Not Reflectance:** Native HySpex `.hyspex` values are dark-current-subtracted `uint16` Raw DN. Keep `radiometric_status` explicit (`"Raw DN (Digital Numbers; not reflectance)"`); mathematical scaling (`minmax`, `standardize`, `l2`) must keep `is_radiometric_reflectance = False`.
4. **Never Invent Calibration or Wavelength Information:** Never synthesize missing `SRS99` panel reflectance curves $R_{\text{panel}}(\lambda)$, missing panel ROI coordinates, missing dark references, or unverified band wavelengths.
5. **Treatment Labels Are Not Pixel-Level Lesion Labels:** Static pot-side inoculation status (`Infected` vs `Non-infected` in `Data_description.csv`) is a biological treatment assignment, not a pixel segmentation mask or a date-specific symptom severity score.
6. **Vegetation Indices Do Not Independently Diagnose Diseases:** Indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`) measure canopy vigor/pigment/water optical proxies and must never be claimed as causal septoria diagnosis on uncalibrated Raw DN cubes.
7. **Coordinate Mappings Require Independent Evidence:** Leaf CSV ROIs (`_leaf*.csv`) remain strictly `PARTIALLY_VERIFIED` because MATLAB crop scripts/offsets are missing. Retain disjoint fitting (`L_0`/`L_2`) vs held-out validation (`L_1`) and worst-case tray checks; never auto-promote to `VERIFIED` without external geometric proof.
8. **Physical Leaf Identity Cannot Be Assumed:** Identical `POT{pot:02d}_{side}_L{leaf}` keys across dates (`-1, 8, 12, 18 dpi`) represent table metadata only (`0/276` physically verified due to tray re-mounting shifts, non-monotonic orderings, and rank swaps). Never impute destructively sampled (`4, 7, 10, 14, 17 dpi`) missing trays.
9. **No Unsupported Disease-Classification Claims:** Distinguish clearly between verified software readiness, `PARTIALLY_VERIFIED` geometric evidence, and unsupported biological/diagnostic claims. Never claim multi-date disease progression from raw uncalibrated DN spectra showing `~2.5%` white-reference drift.
10. **No ML Training Until Scientific Readiness Is Justified:** Supervised Wheat Septoria disease classification and HybridSN/pixel-level ML remain **`NO-GO`** (`allow_labelled_pixel_export=False`) until calibration, leaf tracking, crop registration, and symptom ground-truth blockers are resolved (or a calibrated alternative dataset passes `src/datasets/` audit gates).
11. **Prevent Biological and Image-Level Data Leakage:** Partition train/val/test strictly by `pot_id`, `plant_id`, or `source_image_id`—never by raw pixels, patches, or unverified leaf indices—and fit preprocessing/PCA transformers (`fit_on_train_only`) exclusively on training folds.
