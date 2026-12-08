# Developer Guide

Practical instructions for extending HyperCrop Health Intelligence safely while maintaining existing scientific invariants and automated tests.

---

## 1. Adding a New Sensor or File Format (`src/data/`)

1. Implement a dedicated reader returning a standardized `HyperspectralCube(cube, wavelengths, wavelength_unit, metadata, source, radiometric_status)`.
   - Use `(height, width, bands)` dimension ordering.
   - Sort `wavelengths` strictly ascending in nanometers (`nm`), reordering cube bands along `axis=2` if necessary.
   - Set `radiometric_status` accurately (never label raw DN as `"Reflectance"` unless verified radiometric calibration is documented and applied).
   - Explicitly reject visual RGB preview formats (`.jpg`, `.png`, `.bmp`, `.gif`) via `validate_image_format()` / extension checks.
2. Export public symbols in `src/data/__init__.py`.
3. Add round-trip tests (shape, dtype, wavelength order, malformed-file rejection, RGB rejection) in `tests/`.

---

## 2. Adding a New Agricultural Dataset (`src/datasets/`)

Follow the pattern established in [src/datasets/wheat_septoria.py](../src/datasets/wheat_septoria.py) and [src/datasets/eschikon.py](../src/datasets/eschikon.py):

1. Define `get_<name>_provenance()` returning a `DatasetProvenance` with exact repository DOI, license, crop species, band counts, and grouping identifiers (`biological_group_id`, `plant_id`, `leaf_id`, `source_image_id`).
2. Create `create_<name>_candidate_schema()` using `LabelSchema` and `LabelGranularity` (`LEAF_LEVEL`, `PLANT_LEVEL`, `PLOT_LEVEL`, `PIXEL_LEVEL`) — explicitly blocking invalid granularity promotions.
3. Implement a read-only `audit_<name>_directory()` returning `LocalDirectoryAudit` with `DatasetStatus.NOT_PRESENT_LOCALLY` when absent (never auto-download on import or app startup, never synthesize fake ground truth).
4. Emit `SampleRecord` objects inside a `LabelledDataset` and validate with `validate_dataset()` + `split_dataset()` to confirm zero biological/image leakage.
5. For any large public dataset, add an entry/manifest + CLI integration path rather than committing binary cubes.

---

## 3. Modifying Preprocessing, Features, or Validation

- **Preprocessing (`src/preprocessing/`):** Keep the input `HyperspectralCube` immutable (`cube.clone()`), append structured audit metadata to `PreprocessingResult`, and enforce `axis=2` spectral constraints (never blur spatial dimensions unless explicitly documented as spatial preprocessing).
- **Vegetation Indices (`src/vegetation/indices.py`):** Select bands exclusively via `select_nearest_band()` using calibrated wavelengths + tolerance `±Δλ`; never hardcode integer band indices. Guard against divide-by-zero (`0/0 -> NaN`).
- **Features (`src/features/`):** Register any new feature block in `build_feature_matrix()` with corresponding `FeatureMetadata` entries, verify exact row alignment (`X.shape[0] == coordinates.shape[0] == int(mask.sum())`), and validate via `validate_feature_matrix()`.
- **Validation Rules (`src/datasets/dataset_validation.py` / `wheat_septoria_integrity.py`):** Extend checks additively; never weaken zero-line scans, checksum checks, or coordinate QC thresholds to make noisy data pass.

---

## 4. Extending the Streamlit Application (`app.py`)

- Keep heavy cube/audit operations behind `@st.cache_data` or explicit button triggers (note the optional binary payload checkbox in Section 5 is off by default so UI startup stays responsive).
- Never bypass `extract_leaf_pixel_spectra()` or `allow_labelled_pixel_export=False` guardrails for `PARTIALLY_VERIFIED` records.
- Always run `streamlit run app.py` headless smoke-check and verify all 5 sections render without unhandled exceptions on `sample_data/multiband_drone_cube.tif`.

---

## 5. Writing & Running Regression Tests

- Place new tests in `tests/test_<module>.py` using synthetic deterministic arrays or `tmp_path` fixtures so the full suite runs on any machine **without requiring the 111 GB raw dataset**.
- Run the complete suite before committing:
  ```bash
  pytest -v
  ```
- Maintain zero failures and zero weakened assertions.
