# HyperCrop Health Intelligence

A modular, scientifically guarded Python and Streamlit platform for agricultural hyperspectral cube ingestion, quality diagnostics, preprocessing, wavelength-aware vegetation indexing, leakage-safe feature engineering, and reproducible Wheat Septoria (`doi:10.57745/WVP0FJ`) dataset auditing and reconstruction.

> [!IMPORTANT]
> **Current Scientific Status (`Task 6.6B-R1` Complete):** Supervised disease classification (including HybridSN / pixel-level disease ML) remains **`NO-GO`** pending resolution of horizontal ROI crop provenance (`PARTIALLY_VERIFIED`), physical cross-date leaf tracking (`L1/L2/L3`), `Spectralon SRS99` radiometric reflectance calibration (`Raw DN` on disk), and dated symptom/severity labels. See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) and [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

---

## Key Features

- **Standardized Hyperspectral Cube Model (`src/data/`):** Unified `(height, width, bands)` in-memory representation (`HyperspectralCube`), ascending nanometer wavelength vectors, strict RGB-format rejection (`.jpg`/`.png` previews never loaded as cubes), multiband/folder GeoTIFF ingestion, and zero-copy `np.memmap` ENVI `.hdr` + `.hyspex` BIL/BIP/BSQ loader preserving `uint16` `Raw DN` and `data_ignore_value`.
- **Quality Inspection & Preprocessing (`src/preprocessing/`):** Four-axis inspection (spatial, spectral, numerical, per-band noise), categorized health validation (`ERROR`/`WARNING`/`VALID`), bad-band detection, 1D spectral Savitzky-Golay smoothing (zero spatial blurring), mathematical scaling explicitly separated from physical reflectance, and provenance tracking.
- **Wavelength-Aware Vegetation Analysis (`src/vegetation/`):** Nearest-band selection within configurable nanometer tolerances, safe zero-division `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`, canopy thresholding + `scikit-image` morphological cleanup, and 1:1 coordinate preservation.
- **Leakage-Safe Feature Engineering (`src/features/`):** Summary statistics, first/second non-uniform derivatives, red-edge slope & REIP, feature-matrix alignment verification (`validate_feature_matrix`), and `LeakageFreePCATransformer` (`fit_on_train_only` / `global_exploratory`).
- **Dataset Governance & Audits (`src/datasets/`, `diagnostics/`):** `Data_description.csv` + `VNIR_data.csv` + `SWIR_data.csv` parser, byte-level ENVI + binary zero-line + null-byte CSV auditing, disjoint fitting-vs-validation leaf landmark registration (`PARTIALLY_VERIFIED` safety gates), multi-date biological identity & calibration auditing, group/pot-aware leakage-resistant splitting (`SplitStrategy`), and reproducible ZIP64 streaming acquisition (`scripts/reconstruct_dataset.py`).
- **Interactive Workbench (`app.py`):** 5-section Streamlit UI covering ingestion, inspection/preprocessing, vegetation indexing, feature engineering, and dataset/split auditing.

---

## Technology Stack

- **Language:** Python `>= 3.10` (reference macOS `Python 3.13.1`; current suite verified on Windows `Python 3.13.1`)
- **Scientific & Spectral Computing:** `numpy`, `scipy`, `pandas`, `rasterio`, `tifffile`, `scikit-image`, `scikit-learn`, `matplotlib`, `Pillow`
- **Interactive UI:** `streamlit`
- **Testing:** `pytest` (`139` automated tests passing on Windows `Python 3.13.1`)

---

## Repository Structure

```text
├── app.py                              # Streamlit interactive workbench (5 workflow sections)
├── data/
│   └── dataset_manifest.json           # Machine-readable Wheat Septoria manifest (6 acquisitions + metadata)
├── docs/                               # Architecture, setup, reconstruction, methodology, status & history
├── diagnostics/                        # Reproducible scientific, ROI, multidate & provenance audits + scripts
├── scripts/
│   └── reconstruct_dataset.py          # Portable CLI to reconstruct & validate official acquisitions
├── sample_data/                        # Lightweight synthetic drone GeoTIFF fixtures (safe to distribute)
│   ├── multiband_drone_cube.tif        # 7-band cube (450–800 nm)
│   └── drone_bands/                    # 7 single-band spectral TIFFs
├── src/
│   ├── data/                           # Cube representation, TIFF/ENVI loaders, validators, wavelengths
│   ├── preprocessing/                  # Inspection, quality checks, bad bands, smoothing, normalization, pipeline
│   ├── vegetation/                     # Dynamic band selection, NDVI/NDRE/GNDVI/SAVI/PRI/NDWI, canopy masking
│   ├── features/                       # Stats/derivatives, red-edge/REIP, FeatureMatrix, validation, PCA
│   └── datasets/                       # Schemas, integrity, coordinates, splitting, multidate & reconstruction
├── tests/                              # 23 automated test suites (139 tests)
├── .env.example                        # Safe environment variable template
├── pyproject.toml                      # Project metadata & pytest configuration
├── requirements.txt                    # Core dependencies
└── requirements-lock.txt               # Pinned environment versions (macOS reference; installed cleanly on Windows Python 3.13.1)
```

---

## Quick Start

### 1. Environment Setup (Fresh Machine)

Full platform-specific instructions (macOS, Linux, and Windows PowerShell) live in [docs/SETUP.md](docs/SETUP.md). Quick start (macOS / Linux):

```bash
git clone https://github.com/manavd005/hyperspectral-imaging.git
cd hyperspectral-imaging
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

### 2. Run the Automated Test Suite

```bash
pytest -v
```

_(Latest verified baseline on Windows Python 3.13.1 `.venv`, Task 6.8B–6.8C: `139 passed, 0 failed, 0 skipped` with 10 advisory `rasterio`/`tifffile` warnings — not failures. Earlier historical macOS verification passed `134` tests; the current `139`-test suite has not been freshly verified on macOS.)_

### 3. Launch the Streamlit Application

```bash
streamlit run app.py
```

_(HTTP startup and `sample_data/` end-to-end workflows verified via `streamlit.testing.v1.AppTest`—synthetic fixtures verify software execution only, not biological/disease validity; `streamlit 1.65.0` emits advisory `use_container_width` deprecation warnings, and interactive Chrome browser verification remains incomplete.)_

### 4. Reconstruct Official Wheat Septoria Acquisitions

Large raw `.hyspex` cubes (~`111 GB` total across 6 acquisitions) are intentionally excluded from Git. Reconstruct individual dates/sensors or the full documented inventory directly from [Recherche Data Gouv (`doi:10.57745/WVP0FJ`)](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ):

```bash
# List all 6 documented acquisitions, file IDs, sizes, and MD5 checksums
python scripts/reconstruct_dataset.py --list

# Reconstruct only metadata CSVs + a single SWIR date (~2.55 GB extracted)
python scripts/reconstruct_dataset.py --sensor SWIR --date 2021-03-30

# Validate already-reconstructed local acquisitions
python scripts/reconstruct_dataset.py --all --verify-only
```

See [docs/DATASET_RECONSTRUCTION.md](docs/DATASET_RECONSTRUCTION.md) for storage budgets, ZIP64 streaming extraction, checksum verification, and external-SSD placement via `WHEAT_SEPTORIA_DATA_DIR`.

---

## Documentation Index

| Document                                                               | Purpose                                                                     |
| :--------------------------------------------------------------------- | :-------------------------------------------------------------------------- |
| [AGENTS.md](AGENTS.md) & [.agents/rules/](.agents/rules/)              | Persistent Antigravity workspace instructions & always-on guardrails        |
| [docs/ANTIGRAVITY_HANDOFF.md](docs/ANTIGRAVITY_HANDOFF.md)             | Primary 19-section technical handover reference for continuing agents       |
| [docs/ANTIGRAVITY_FIRST_SESSION.md](docs/ANTIGRAVITY_FIRST_SESSION.md) | Ready-to-paste read-only onboarding prompt for fresh Antigravity sessions   |
| [docs/SETUP.md](docs/SETUP.md)                                         | Fresh-laptop installation, OS notes, env config, troubleshooting            |
| [docs/CONTINUATION_GUIDE.md](docs/CONTINUATION_GUIDE.md)               | Concise Day-1 developer onboarding & first-day workflow                     |
| [docs/DATASET_RECONSTRUCTION.md](docs/DATASET_RECONSTRUCTION.md)       | Official source reconstruction (`doi:10.57745/WVP0FJ`) & manifest inventory |
| [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md)           | Module interactions, data structures, and Streamlit integration             |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)                     | ENVI formats, cube shapes, ignore values, CSV schemas, and coords           |
| [docs/SCIENTIFIC_METHODOLOGY.md](docs/SCIENTIFIC_METHODOLOGY.md)       | Signal-processing, masking, PCA leakage guards, and landmark QC             |
| [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md)                 | Extending datasets, loaders, features, validation rules, and UI             |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)                 | Unresolved geometric, calibration, leaf-ID, and label blockers              |
| [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)                       | Readiness matrix (`A–G`), inventory state, and test summary                 |
| [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md)                     | Chronological record from Task 1 through Task 6.6B-R1                       |
| [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md)                               | Safe development priorities and alternative dataset evaluation              |
