# Developer Continuation Guide (Day-1 Onboarding)

Welcome to **HyperCrop Health Intelligence**. This concise single-page briefing lets you pick up the project independently without access to the original developer's laptop or chat history.

---

## 1. What the Project Aims to Achieve
Build a scientifically rigorous, leakage-resistant hyperspectral crop-health analysis pipeline—covering multi-format cube ingestion, signal preprocessing, dynamic vegetation indexing, feature extraction, strict dataset/coordinate auditing, and supervised modeling *only once data quality and ground truth are defensible*.

## 2. What Has Already Been Built (Through Task 6.6B-R1)
- **Full Core Framework (`src/`):** Cube abstraction & TIFF/ENVI BIL loaders (`data/`), inspection/quality/SavGol/scaling pipeline (`preprocessing/`), wavelength-aware indices & NDVI canopy masking (`vegetation/`), derivative/red-edge/REIP feature matrices & leakage-safe PCA (`features/`), and dataset validation, splitting, Wheat Septoria audits, and ZIP64 streaming acquisition (`datasets/`).
- **Streamlit Workbench (`app.py`):** Ready to inspect cubes, preprocess spectra, visualize indices/canopy masks, extract features, and audit local datasets.
- **Forensic & Multi-Date Audits (`diagnostics/`):** Complete records proving why Wheat Septoria stays capped at `NO-GO` (`PARTIALLY_VERIFIED` ROI crop offsets, unverified `L1/L2/L3` physical continuity, dark-subtracted Raw DN `~2.5%` drift, missing `SRS99` curve, and missing dated severity / pixel lesion labels).
- **137 Automated Tests (`tests/`):** All self-contained on synthetic fixtures/GeoTIFFs.

## 3. Recommended First-Day Workflow

1. **Clone & Install (~5 minutes):** Follow [SETUP.md](SETUP.md) to create `.venv` and run `pip install -r requirements-lock.txt`.
2. **Verify Tests Immediately:** Run `pytest -v` and confirm `137 passed`.
3. **Explore the Interactive App on Fixtures:** Run `streamlit run app.py` and load `sample_data/multiband_drone_cube.tif` or generate a synthetic canopy cube to step through Sections 1–4.
4. **Read Scientific Boundaries Before Writing ML Code:** Read [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), [SCIENTIFIC_METHODOLOGY.md](SCIENTIFIC_METHODOLOGY.md), and [PROJECT_STATUS.md](PROJECT_STATUS.md).
5. **Inspect Reconstructible Data Options:** Run `python scripts/reconstruct_dataset.py --list` and review [DATASET_RECONSTRUCTION.md](DATASET_RECONSTRUCTION.md). Only reconstruct the dates you have storage for (e.g., SWIR `2021-03-30` is `2.55 GB`, all 4 SWIR dates are `18.7 GB`, full 6-date inventory is `111 GB`).
6. **Pick Next Priority from [NEXT_STEPS.md](NEXT_STEPS.md):** Either perform a clean `12 dpi` VNIR (`20210324VNIR`) geometric/calibration QC diagnostic matching Task 6.4, or evaluate a better-documented calibrated crop/disease hyperspectral dataset for supervised ML benchmarking.
