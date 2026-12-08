# Project Architecture

HyperCrop Health Intelligence follows a layered scientific-computing architecture separating **raw data ingestion**, **signal preprocessing**, **vegetation analysis**, **feature engineering**, **dataset governance & splitting**, **streaming data reconstruction**, and the **Streamlit presentation layer**.

---

## 1. High-Level Pipeline & Module Dependency Flow

```mermaid
flowchart TD
    UI["app.py (Streamlit 5-Section UI)"]
    DATA["src/data/ (HyperspectralCube, TIFF & ENVI Loaders, Validators)"]
    PREP["src/preprocessing/ (Inspect, Quality, Bad Bands, SavGol, Norm, Pipeline)"]
    VEG["src/vegetation/ (Wavelength Selector, Indices, Canopy Mask & Coords)"]
    FEAT["src/features/ (Stats/Derivatives, Red-Edge/REIP, FeatureMatrix, Validation, PCA)"]
    DS["src/datasets/ (Schemas, Wheat Septoria & Eschikon Adapters, Splits, Multidate, Reconstruct)"]
    CLI["scripts/reconstruct_dataset.py + data/dataset_manifest.json"]
    DIAG["diagnostics/ (ROI Mapping, Acquisition, Multidate & Provenance Audits)"]

    UI --> DATA
    UI --> PREP
    UI --> VEG
    UI --> FEAT
    UI --> DS
    PREP --> DATA
    VEG --> DATA
    FEAT --> VEG
    FEAT --> PREP
    DS --> DATA
    CLI --> DS
    DIAG -. "Audits & Reports" .-> DS
```

---

## 2. Subsystem Breakdown

### A. Data Layer (`src/data/`)
- [cube.py](../src/data/cube.py): Defines immutable-provenance `HyperspectralCube(cube, wavelengths, wavelength_unit, metadata, source, radiometric_status)` enforcing `(height, width, bands)` shape, cloning, and spectral slicing without mutating source arrays.
- [image_loader.py](../src/data/image_loader.py): Loads multiband GeoTIFFs (`rasterio`/`tifffile`), directories of single-band spectral TIFFs sorted by wavelength, and Streamlit in-memory buffers. Strictly rejects `.jpg`/`.png`/3-channel RGB images.
- [envi_loader.py](../src/data/envi_loader.py): Parses ENVI `.hdr` metadata (`EnviHeader`) and binary `.hyspex` BIL/BIP/BSQ cubes via zero-copy `np.memmap`, validating exact byte count (`header_offset + lines * samples * bands * itemsize`), scanning zero/partial-zero scan lines (`BinaryPayloadInspection`), preserving `uint16` `Raw DN`, and refusing preview `.jpg` inputs.
- [validators.py](../src/data/validators.py) & [wavelength_parser.py](../src/data/wavelength_parser.py): Enforces spectral monotonicity, dimensional parity, band coverage, and filename nanometer parsing.

### B. Preprocessing Layer (`src/preprocessing/`)
- [inspection.py](../src/preprocessing/inspection.py): Spatial, spectral spacing, global numerical, and per-band noise diagnostics.
- [quality.py](../src/preprocessing/quality.py): Categorizes anomalies (`ALL_NAN_BANDS`, `EXCESSIVE_NAN_BANDS`, `INF_VALUES_DETECTED`, `CONSTANT_BANDS`, `SUSPICIOUSLY_NOISY_BANDS`, `UNSORTED_WAVELENGTHS`) into `ERROR`, `WARNING`, or `VALID`.
- [bad_bands.py](../src/preprocessing/bad_bands.py): Auto-detects bad bands and applies optional user wavelength exclusion windows without hardcoding sensor-specific atmospheric absorption ranges.
- [smoothing.py](../src/preprocessing/smoothing.py): 1D Savitzky-Golay filter strictly along spectral `axis=2`.
- [normalization.py](../src/preprocessing/normalization.py): Min-max, per-band min-max, standardization, and L2-vector scaling (explicitly tagged `is_radiometric_reflectance=False`).
- [pipeline.py](../src/preprocessing/pipeline.py): Orchestrates end-to-end preprocessing, preserves original cube, and tracks `RadiometricStatus`.

### C. Vegetation Analysis Layer (`src/vegetation/`)
- [wavelength_selection.py](../src/vegetation/wavelength_selection.py): Nearest-wavelength matching within explicit `±Δλ` tolerance, logging exact target vs selected nanometers.
- [indices.py](../src/vegetation/indices.py): Safe numerical calculation and availability auditing for `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`.
- [masking.py](../src/vegetation/masking.py): Heuristic NDVI canopy thresholding + morphological opening/closing/small-component filtering + `extract_vegetation_pixels()` returning aligned `(N, bands)` spectra and `(N, 2)` `[row, col]` coordinates.

### D. Feature Engineering Layer (`src/features/`)
- [spectral_features.py](../src/features/spectral_features.py): Per-pixel spectral stats and first/second derivatives respecting non-uniform `Δλ`.
- [red_edge.py](../src/features/red_edge.py): Red-edge slope and coverage-gated REIP.
- [index_features.py](../src/features/index_features.py): Flattens 2D vegetation indices cleanly at mask coordinates.
- [feature_matrix.py](../src/features/feature_matrix.py): Assembles `FeatureMatrix(X, feature_names, coordinates, pixel_indices, feature_metadata, cube_source, radiometric_status)` verifying exact row-count parity with `mask.sum()` and zero background leakage.
- [validation.py](../src/features/validation.py) & [dimensionality.py](../src/features/dimensionality.py): Detects NaN/Inf, zero-variance, duplicate, and collinear (`|r| > threshold`) features; provides `LeakageFreePCATransformer` forbidding fit on validation/test partitions.

### E. Dataset Governance & Reconstruction (`src/datasets/`)
- [base.py](../src/datasets/base.py), [label_schema.py](../src/datasets/label_schema.py), [annotations.py](../src/datasets/annotations.py): `SampleRecord`, `LabelledDataset`, `LabelGranularity`, schema enforcement blocking leaf-to-pixel label conflation, and read-only CSV inspection.
- [dataset_validation.py](../src/datasets/dataset_validation.py) & [splitting.py](../src/datasets/splitting.py): Validates group integrity and executes `GROUP_STRATIFIED`, `SPATIAL_IMAGE_GROUP`, `TEMPORAL`, and `GENOTYPE_HOLDOUT` splits with `zero_biological_group_leakage` and `zero_image_overlap` guarantees.
- [wheat_septoria_integrity.py](../src/datasets/wheat_septoria_integrity.py): Parses `Data_description.csv`, `VNIR_data.csv`, `SWIR_data.csv`, scans binaries/CSVs/misplaced files across dates.
- [wheat_septoria_coordinates.py](../src/datasets/wheat_septoria_coordinates.py): Separates `original_coords`, `transformed_coords`, and `valid_extracted_coords`; performs disjoint Otsu-fit vs gradient-edge-validation registration QC while blocking `VERIFIED` promotion and pixel export.
- [wheat_septoria.py](../src/datasets/wheat_septoria.py): Real dataset loader (`diagnostic_only` default, `extract_leaf_pixel_spectra()` guardrail) + [eschikon.py](../src/datasets/eschikon.py) auxiliary schema stub.
- [wheat_septoria_multidate.py](../src/datasets/wheat_septoria_multidate.py): Longitudinal identity, strict table conflict, coordinate consistency, calibration inventory, and 7-category readiness auditing.
- [wheat_septoria_reconstruct.py](../src/datasets/wheat_septoria_reconstruct.py): Streaming ZIP64 manifest reconstruction and verification engine driving [scripts/reconstruct_dataset.py](../scripts/reconstruct_dataset.py).

### F. Presentation Layer (`app.py`)
Single-page Streamlit workbench organized into 5 sequential sections:
1. Hyperspectral Ingestion (upload GeoTIFF/single-band folder or synthetic generator)
2. Inspection, Quality Diagnostics & Preprocessing
3. Vegetation Indices & Canopy Masking
4. Advanced Feature Engineering & Leakage-Safe PCA Preview
5. Agricultural Dataset Audit, Coordinate QC & Group-Aware Splitting
