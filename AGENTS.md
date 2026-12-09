# AGENTS.md — Persistent Antigravity Project Instructions

## 1. Project Identity & Objective

**HyperCrop Health Intelligence** (*Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping*) is a scientifically guarded Python and Streamlit framework for agricultural hyperspectral imaging (`HSI`): standardized `(height, width, bands)` cube ingestion, quality/anomaly diagnostics, non-destructive signal preprocessing, wavelength-aware vegetation indexing, leaf-level mask/spectral analysis, and strict dataset governance.

- **Active Target Domain (Since Task 7A):** Grapevine Leaf Hyperspectral POC (`doi:10.57745/WW7TY7`, Specim IQ `512 × 512 × 204` `float32` calibrated reflectance cubes across `397.32–1003.58 nm`, `8` approved samples from `2020-09-10`).
- **Prior Phase Archived (`NO-GO` Preserved):** Wheat Septoria (`doi:10.57745/WVP0FJ`, Tasks `6.1–6.6B-R1`) remains **`NO-GO`** for supervised disease ML due to unverified coordinates/leaf IDs/calibration/symptom labels.
- **Last Confirmed Completed Task:** **Task 7E-R2-R2 — Targeted Leakage, Connectivity, and Non-Finite Pixel Audit** (Final Decision: **`CONDITIONAL ACCEPTANCE`**).
- **Next Authorized Task (Await User Approval & Prompt):** **Task 7E-R2-R3 — Post-Morphological Finite-Pixel Integrity Fix** (guard against `morph_closing(disk(1))` reintroducing core `NaN`/`Inf` pixels into leaf masks + independent synthetic regression tests).
- **Overall Supervised Disease ML Status:** **`NO-GO`** on both Grapevine POC (`8` samples, no pixel lesion masks) and Wheat Septoria.

---

## 2. Main Technologies & Architecture

- **Stack:** Python `>=3.10` (`3.13.1` verified on macOS and Windows), `numpy`, `pandas`, `scipy`, `scikit-image`, `scikit-learn`, `rasterio`, `tifffile`, `matplotlib`, `Pillow`, `streamlit`, `pytest`.
- **Core Pipeline (`src/`):**
  - `src/data/` — `HyperspectralCube`, GeoTIFF/band-folder loader, ENVI `.hdr`/`.dat`/`.hyspex` BIL/BIP/BSQ loader (`load_envi_cube`, `load_envi_cube_from_handle`), validators, wavelength parser.
  - `src/preprocessing/` — Inspection, categorized quality checks, bad-band masking, spectral-only `axis=2` Savitzky-Golay smoothing, numerical scaling (`NormalizationMethod`), `PreprocessingPipeline`.
  - `src/vegetation/` — Dynamic nearest-wavelength selection (`find_nearest_band`, `extract_band_by_wavelength`), safe spectral indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`), `refine_mask_morphology` & canopy masking (`masking.py`).
  - `src/features/` — Per-pixel summary/non-uniform derivative stats, red-edge slope & REIP, `FeatureMatrix`, validation, `LeakageFreePCATransformer`.
  - `src/datasets/` — Generic schemas/splitting, Grapevine POC stack (`grapevine.py`, `grapevine_quality.py`, `grapevine_leaf_analysis.py`, `grapevine_inclusive_leaf_analysis.py`), Wheat Septoria (`wheat_septoria*.py`, `wheat_septoria_reconstruct.py`), and `eschikon.py`.
  - `scripts/` — Grapevine CLI runners (`assess_grapevine_quality.py`, `analyze_grapevine_leaf_spectra.py`, `analyze_grapevine_inclusive_leaf_spectra.py`) & Wheat Septoria reconstruction CLI (`reconstruct_dataset.py`).
  - `app.py` — 5-section Streamlit UI (`sample_data/` fixtures built-in).
  - `reports/` & `diagnostics/` — Task 7D–7E-R2-R2 Grapevine audit reports/figures (`reports/grapevine_task_7*`) and Task 6.x Wheat Septoria audits (`diagnostics/`).

---

## 3. Mandatory Reading Before Any Significant Work

1. [`docs/ANTIGRAVITY_HANDOFF.md`](docs/ANTIGRAVITY_HANDOFF.md) — Current primary handover covering Grapevine POC (`Tasks 7A–7E-R2-R2`), frozen vs inclusive masks, unresolved non-finite defect, and prior Wheat Septoria modules.
2. [`docs/research/TASK_7A_DATASET_RESEARCH.md`](docs/research/TASK_7A_DATASET_RESEARCH.md) — Alternative dataset selection rationale promoting Grapevine (`doi:10.57745/WW7TY7`).
3. [`reports/grapevine_task_7e_r2_r2_audit/TASK_7E_R2_R2_TARGETED_AUDIT.md`](reports/grapevine_task_7e_r2_r2_audit/TASK_7E_R2_R2_TARGETED_AUDIT.md) — Latest audit findings (`CONDITIONAL ACCEPTANCE`) and exact next defect (`Task 7E-R2-R3`).
4. [`docs/SCIENTIFIC_METHODOLOGY.md`](docs/SCIENTIFIC_METHODOLOGY.md) & [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) — Radiometric, geometric, anti-leakage, and biological guardrails.
5. [`docs/PROJECT_HISTORY.md`](docs/PROJECT_HISTORY.md) & [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) — Historical Task 1–6.8C baseline context *(note: general README/status docs still contain Task 6.x framing and await a separate doc sync)*.

---

## 4. Documented Dataset Inventories

- **Active Grapevine POC (`datasets/grapevine_poc/`, `~1.59 GiB`, excluded via `/datasets/`):** `8` approved Specim IQ `REFLECTANCE_2020-09-10_*.{dat,hdr}` cubes (`Fdga1`, `Okga1`, `Noga1`, `Fdfe1`, `Okfe1`, `Nofe1`, `Fdga11`, `Okga6`) MD5-authenticated via `GRAPEVINE_POC_SAMPLE_MANIFEST`. Technical/descriptive POC only—no supervised classification.
- **Archived Wheat Septoria (`$WHEAT_SEPTORIA_DATA_DIR`, default `minor project data/`, `~110.97 GB`, excluded):** `6` baseline/post-inoculation acquisitions (`20210311VNIR/SWIR`, `20210320SWIR`, `20210324VNIR/SWIR`, `20210330SWIR`); preserved read-only.

---

## 5. Active Scientific & Segmentation Rules

1. **No Supervised ML on 8-Cube POC:** Leaf-level diagnoses and Dualex traits are not pixel-level disease masks or severity scores; do not train disease classifiers.
2. **Preserve Both Mask Pipelines & Mutually-Exclusive 7 Classes:** Keep [`src/datasets/grapevine_leaf_analysis.py`](src/datasets/grapevine_leaf_analysis.py) (frozen conservative baseline `{0..4}`) and [`src/datasets/grapevine_inclusive_leaf_analysis.py`](src/datasets/grapevine_inclusive_leaf_analysis.py) (`{0: background, 1: calibration_puck, 2: uncertain, 3: conservative_candidate_leaf, 4: inclusive_leaf_extension, 5: potential_specular_glare, 6: internal_shadow_candidate}`).
3. **Strict Spectral & Edge Handling:** Preserve non-uniform `204`-band Specim IQ wavelengths (`397.32–1003.58 nm`); never substitute `np.linspace()`, never silently clip reflectance `> 1.0`, keep glare & internal shadows separate from uncertain/background, and keep Gao `NDWI` (`1240 nm`) `UNAVAILABLE`.
4. **Known Deferred Defect (`Task 7E-R2-R3`):** Morphological `closing(disk(1))` currently reintroduces interior `1x1`/`2x2`/corner `NaN`/`Inf` pixels into the conservative core before R2. Do NOT fix unprompted; await explicit Task `7E-R2-R3` authorization.
5. **General HSI Guardrails:** Genuine HSI cubes only (no `.jpg`/`.png` RGB), `Raw DN != Reflectance`, never fabricate calibration or leaf IDs, and enforce group-aware leakage-free splits.

---

## 6. Collaboration & Development Workflow

The developer drives work via scoped Antigravity task prompts followed by critical review (`ACCEPT` / `CONDITIONAL ACCEPTANCE` / `REJECT`):
- Inspect existing code before changing it; preserve frozen APIs unless explicitly authorized.
- Add self-contained synthetic / `tmp_path` regression tests (`pytest -ra` must run without raw cubes).
- Never delete/modify original datasets or `reports/` outputs, and never commit/push changes or start the next task without explicit authorization.
