# Current Project Status & Readiness Snapshot (Post Task 6.6B-R1)

**Repository State:** Synchronized software framework, tests, diagnostics, and reproducible dataset reconstruction manifest through **Task 6.6B-R1**, with cross-platform Windows `Python 3.13.1` environment & Streamlit `AppTest` verification completed through **Task 6.8C**.

**Overall Supervised ML Recommendation:** **`NO-GO`** (until unresolved coordinate, calibration, leaf-ID, and symptom-label gaps are resolved, or a better-documented dataset is adopted).

---

## 1. Software & Test Suite Health

- **Automated Tests:** **`139 / 139` passing on Windows `Python 3.13.1` `.venv`** (Task 6.8B–6.8C; `0` failed, `0` skipped; `10` advisory `rasterio` `NotGeoreferencedWarning` / `tifffile` `DeprecationWarning` warnings on synthetic GeoTIFF fixtures — not test failures). In the earlier historical macOS verification, `134` tests passed; the current `139`-test suite has not been freshly verified on macOS.
- **Verified Environments:** Lockfile [`requirements-lock.txt`](../requirements-lock.txt) (originally captured on macOS `Python 3.13.1`) installed cleanly on **Windows `Python 3.13.1`** inside an isolated `.venv`, with cross-platform `shutil.disk_usage()` storage gating in `src/datasets/wheat_septoria_reconstruct.py` (Linux remains untested here).
- **Streamlit Verification (`app.py`):** Live HTTP startup (`/_stcore/health` `200 ok`) and `sample_data/` workflows (ingestion, preprocessing, indices, canopy masking, feature matrix, PCA, and Section 5 missing-data handling) succeeded via `streamlit.testing.v1.AppTest`. Interactive Chrome browser verification remains incomplete (`DevToolsActivePort` unavailable), and `streamlit 1.65.0` emits advisory `use_container_width` deprecation warnings. Synthetic sample data verifies software execution only, not biological or disease-detection validity.
- **Modules Completed (`src/`):** `data` (GeoTIFF + ENVI BIL/BIP/BSQ loaders), `preprocessing`, `vegetation`, `features`, `datasets` (integrity, disjoint registration QC, splitting, multi-date audit, streaming ZIP64 reconstruction), plus Streamlit 5-section workbench (`app.py`).

---

## 2. Documented Dataset Reconstruction State

| Acquisition ID | Sensor | Date (`dpi`)        | Archive File ID & MD5 Verified | Status at Task 6.6B-R1                             |            Clean / Total Groups            |
| :------------- | :----- | :------------------ | :----------------------------- | :------------------------------------------------- | :----------------------------------------: |
| `20210311VNIR` | VNIR   | `2021-03-11` (`-1`) | `349086` (`376e6a...`)         | Documented Baseline (`55.58 GB`)                   |   `82 / 96` (`4` missing, `14` rejected)   |
| `20210311SWIR` | SWIR   | `2021-03-11` (`-1`) | `398058` (`7ad4e3...`)         | Documented Baseline (`6.81 GB`)                    | `93 / 96` (`18_D`, `13_D`, `25_G` flagged) |
| `20210320SWIR` | SWIR   | `2021-03-20` (`8`)  | `398071` (`920eae...`)         | Acquired & Validated Task 6.3B (`5.11 GB`)         |                 `72 / 72`                  |
| `20210324SWIR` | SWIR   | `2021-03-24` (`12`) | `398069` (`1ca4b3...`)         | Acquired & Validated Task 6.3B (`4.26 GB`)         |                 `60 / 60`                  |
| `20210324VNIR` | VNIR   | `2021-03-24` (`12`) | `361481` (`095c20...`)         | **Acquired & Validated Task 6.6B-R1 (`36.66 GB`)** |               **`60 / 60`**                |
| `20210330SWIR` | SWIR   | `2021-03-30` (`18`) | `398070` (`b0ad31...`)         | Acquired & Validated Task 6.3B (`2.55 GB`)         |                 `36 / 36`                  |

---

## 3. Seven-Category Readiness Matrix (Task 6.4 / 6.5)

| Code  | Capability / Task Axis                 | Status                    | Summary Reason                                                                                                                                                     |
| :---: | :------------------------------------- | :------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A** | Temporal biological identity tracking  | **`CONDITIONALLY READY`** | `36` `G`-side pot-sides (`Pots 13..48`) span `-1, 8, 12, 18 dpi` with `0` genotype/treatment conflicts; must group splits by `pot_id`/`plant_id`, NOT leaf number. |
| **B** | Leaf-level annotation correspondence   | **`NOT READY`**           | `0/276` leaves have verified physical leaf identity across dates (`35.3 px` shifts, `17` non-monotonic scans, `POT21_G` swaps).                                    |
| **C** | Geometric coordinate registration      | **`NOT READY`**           | MATLAB crop scripts/offsets absent; `12/264` SWIR groups pass disjoint QC at `PARTIALLY_VERIFIED` (`178` `AMBIGUOUS`, `66` `QC_FAILED`).                           |
| **D** | Radiometric calibration                | **`NOT READY`**           | `Partially available`: dark-subtracted Raw DN + uncalibrated in-scene `SRS99` strip exist; $R_{\text{panel}}(\lambda)$ certificate, ROI bounds & scripts missing.  |
| **E** | Exploratory temporal spectral analysis | **`CONDITIONALLY READY`** | `261/264` SWIR + `60/60` `12 dpi` VNIR cubes intact; safe strictly for acquisition QC & stationary target drift diagnostics.                                       |
| **F** | Supervised leaf-level ML               | **`NOT READY`**           | Blocked by unresolved crop provenance (`pixel_extraction_allowed=False`), Raw DN `~2.5%` drift, and undated symptom ground truth.                                  |
| **G** | Pixel-level disease classification     | **`NOT READY`**           | Zero pixel-level disease/lesion masks exist anywhere in the dataset.                                                                                               |
