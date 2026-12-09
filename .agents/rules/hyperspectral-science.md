---
trigger: always_on
description: Mandatory scientific, radiometric, segmentation, and anti-leakage guardrails for HyperCrop Health Intelligence.
---

# Hyperspectral Scientific Safeguards

1. **Genuine Hyperspectral Data Only:** Ingest multi-band scientific cubes (`GeoTIFF`, spectral band TIFF folders, ENVI `.hdr` + `.dat`/`.hyspex`). Always reject `.jpg`, `.png`, `.bmp`, `.gif`, and RGB previews as spectral inputs.
2. **Radiometric Provenance Is Mandatory:** Only MD5-authenticated Grapevine Specim IQ `REFLECTANCE_*.dat` + `.hdr` entries in `GRAPEVINE_POC_SAMPLE_MANIFEST` carry verified `"Reflectance"` (`Calibration SRS-40-010`). Native HySpex `.hyspex` cubes remain `"Raw DN (Digital Numbers; not reflectance)"`, and mathematical scaling (`minmax`, `standardize`, `l2`) must keep `is_radiometric_reflectance = False`.
3. **Never Clip or Fabricate Spectral Values:** Preserve the actual non-uniform `204`-band Specim IQ wavelength grid (`397.32–1003.58 nm`; never substitute `np.linspace()`). Never silently clip Grapevine reflectance values `> 1.0` (physically observed on the Spectralon puck and specular leaf ridges), never compute Gao `NDWI` (`1240 nm`, outside Specim IQ range), and never invent missing calibration curves or wavelengths.
4. **Preserve Vegetation-Index Formulas & Class Separation:** Keep existing vegetation-index formulas intact. In Grapevine masking, never treat every low-NDVI pixel as background, never classify every `uncertain` pixel as leaf, keep `potential_specular_glare` and `internal_shadow_candidate` strictly separate, and maintain exact mutual exclusivity across `{0..6}`.
5. **No Supervised Disease ML on Current Datasets:** Neither the `8`-cube Grapevine POC (no pixel lesion masks, no severity scores, no `vine_plant_id`, small `n=8` technical sample) nor Wheat Septoria (`PARTIALLY_VERIFIED` coords, `0/276` tracked leaves, `Raw DN`, no dated lesions) supports supervised disease classification or disease-detection claims.
6. **Leaf-Level Labels Are Not Pixel-Level Lesion Masks:** Neither Grapevine leaf diagnoses (`Flavescence dorée`, `Healthy`, `Water stress`) / Dualex traits nor Wheat Septoria treatment labels represent pixel segmentation ground truth or severity scores.
7. **Prevent Biological and Image-Level Data Leakage:** Partition any future modeling datasets strictly by independent biological plant/pot or source image ID—never by raw pixels or patches—and fit preprocessing/PCA transformers (`fit_on_train_only`) strictly on training folds.
8. **Preserve Wheat Septoria Audit Boundaries:** Retain `PARTIALLY_VERIFIED` limits (`allow_labelled_pixel_export=False`) and unverified cross-date `L1/L2/L3` identity warnings on all Wheat Septoria artifacts.
