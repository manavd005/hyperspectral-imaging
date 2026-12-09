# HyperCrop Health Intelligence

**Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping**

A scientifically guarded agricultural hyperspectral imaging (`HSI`) platform built with **React + Vite + TypeScript + Tailwind CSS**, **FastAPI**, and a modular **Python** hyperspectral processing core (`src/`), with the original **Streamlit** workbench (`app.py`) preserved alongside it.

> [!NOTE]
> **New to this repository?** Read **[docs/DEVELOPER_HANDOVER.md](docs/DEVELOPER_HANDOVER.md)** for complete architecture notes, fresh-machine setup, exact dataset reconstruction paths, API documentation, model reproduction steps, and troubleshooting.

---

## Core Platform Capabilities

HyperCrop separates three domain-specific workflows backed by separate datasets and radiometric policies (never mixing scales or claiming a universal cross-crop classifier):

1. **UAV Field Monitoring — UAVINE Korinthos Vineyard (`doi:10.5281/zenodo.24440224`)**
   - Memory-mapped loading of georectified Specim AFX-10 flight lines (`2594 × 2444 × 224` bands, `397.67–1003.82 nm`, `3 cm/px` in UTM Zone 34N).
   - True-color RGB & Color Infrared (CIR) composites, zero-border swath masking, optical NDVI canopy-density tiers, radiance-ratio maps (`NDVI`, `NDRE`, `GNDVI`, `PRI`; `SAVI` and `1240 nm` `NDWI` excluded), and interactive UTM patch spectral extraction.

2. **Grapevine Leaf-Level Research Explorer (`doi:10.57745/WW7TY7`)**
   - MD5-authenticated loading of `8` Specim IQ surface reflectance cubes (`512 × 512 × 204` non-uniform bands across `397.32–1003.58 nm`, `Spectralon SRS-40-010`).
   - 5-class conservative vs. 7-class inclusive leaf segmentation separating unclipped (`>1.0`) specular glare ridges, internal folds, and outer uncertainty from core/chlorotic foliage.
   - Supported reflectance indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`; `1240 nm` `NDWI` omitted) plus interactive pixel and rectangular ROI 204-band spectral plotting.

3. **Machine Learning & Disease Detection — Wageningen UAV Potato (`doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3`)**
   - Supervised spatial-spectral classification of **pre-localized plant bounding boxes** (`HLT`, `BLD`, `PVY`) across masked `120 × 120 × 20` hyperspectral tiles (`420–970 nm`, `1,100`-tile stratified subset, zero-overlap spatial Folds `0–4`).
   - Committed trained artifacts (`models/potato_disease_dl_artifact.joblib`, `models/potato_disease_metadata.json`) with live Fold 4 tile inference and per-box 20-band inspection.
   - Includes a compact **Crop Water-Stress Assessment** note documenting that no water-stress ML classifier is trained because raw Pearl Millet cubes (`HSI-PearlMillet-WaterStress`) require institutional IIT Hyderabad TiHAN approval.

4. **5-Step Guided Analysis Workflow (`New Analysis`)**
   - Step-by-step interactive workflow across local UAVINE and Grapevine datasets with configuration guards, live backend execution, session caching, fullscreen zoomable visualizations, and `Cmd+K` / `Ctrl+K` Command Palette navigation.

---

## Technology Stack

- **Frontend:** React `19`, TypeScript `5.7`, Vite `6`, Tailwind CSS `v4`, `lucide-react`
- **Backend API:** FastAPI, Uvicorn, Pydantic v2 (`backend/main.py`)
- **Scientific & ML Core (`Python >= 3.10`, `3.13.1` verified):** `numpy`, `scipy`, `pandas`, `scikit-learn`, `scikit-image`, `joblib`, `rasterio`, `tifffile`, `matplotlib`, `Pillow`
- **Legacy Workbench & Testing:** `streamlit`, `pytest`

---

## Architecture Overview

```text
React + TypeScript (http://127.0.0.1:5173)
        │  (/api/* Vite proxy)
        ▼
FastAPI Server (backend/main.py, http://127.0.0.1:8000)
  ├── Bounded 1-cube / 1-flight LRU memory cache
  ├── src/datasets/   (Grapevine POC, segmentation, UAVINE swath, Wheat Septoria audits)
  ├── src/vegetation/ (Nearest-wavelength band lookup, NDVI/NDRE/GNDVI/SAVI/PRI, masking)
  ├── src/preprocessing/ & src/features/ & src/data/ (ENVI/GeoTIFF ingestion, SavGol, PCA)
  └── src/models/potato_disease.py -> models/potato_disease_dl_artifact.joblib
```

Visual architecture diagrams and Streamlit verification screenshots are archived in [reports/final_project_report/diagrams/](reports/final_project_report/diagrams/) and [reports/final_application/screenshots/](reports/final_application/screenshots/).

---

## Quick Start (Fresh Machine)

### 1. Clone & Install Python Dependencies
```bash
git clone https://github.com/manavd005/hyperspectral-imaging.git
cd hyperspectral-imaging

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Install Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

### 3. Start Backend & Frontend
Run in two terminals from the repository root:

```bash
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
source .venv/bin/activate
MPLCONFIGDIR=/tmp/mpl_cache python3 -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

```bash
# Terminal 2 — React Web App (http://127.0.0.1:5173)
cd frontend
npm run dev
```

Open **`http://127.0.0.1:5173/`** in your browser. Press **`Cmd+K`** (macOS) or **`Ctrl+K`** (Windows/Linux) anywhere to jump across views or samples.

---

## Datasets (Excluded from Git)

Large raw cubes are intentionally excluded via `.gitignore`. Place downloaded datasets in their default paths (or override via `.env` copied from [`.env.example`](.env.example)):

| Dataset | Source / DOI | License | Default Local Path |
|---|---|---|---|
| **Grapevine Leaf POC (8 cubes)** | [Recherche Data Gouv (`doi:10.57745/WW7TY7`)](https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/WW7TY7) | Etalab 2.0 / CC BY 4.0 | `datasets/grapevine_poc/` |
| **UAVINE Korinthos Field Line** | [Zenodo (`doi:10.5281/zenodo.24440224`)](https://doi.org/10.5281/zenodo.24440224) & [uavine](https://github.com/aelsaer/uavine) | CC-BY-4.0 / BSD-3-Clause | `datasets/uav_field_poc/` |
| **Wageningen UAV Potato (20-band)** | [4TU.ResearchData (`doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3`)](https://doi.org/10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3) | CC BY-NC 4.0 | `datasets/potato_disease_poc/` |
| **Pearl Millet Water Stress** | [HSI-PearlMillet-WaterStress](https://github.com/sankaraug/HSI-PearlMillet-WaterStress) | Gated (IIT-H TiHAN) | Not distributed (`No ML trained`) |

See [docs/DEVELOPER_HANDOVER.md](docs/DEVELOPER_HANDOVER.md#4-dataset-acquisition-and-setup-guide) for exact folder structures, checksums, and partial-availability behavior.

---

## Potato Disease Classification Results (Held-Out Fold 4)

Evaluated strictly on `1,916` pre-localized, annotated plant bounding boxes across `220` unseen Fold 4 tiles (`band_subset_20b_tiles`, `marker_mask` and `uncertain_mask` excluded):

| Model | Overall Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| **Deep MLP (`126→256→128→64→3`)** | **89.87%** | **79.84%** | **0.7500** | **0.9040** |
| **Balanced Random Forest (`200` trees)** | **91.44%** | **72.88%** | **0.7543** | **0.9117** |

Reproduce training locally from `datasets/potato_disease_poc/`:
```bash
python3 -m scripts.train_potato_disease_model
```

---

## Scientific Limitations & Guardrails

- **Non-diagnostic screening on Grapevine & UAVINE:** Whole-leaf Grapevine notes, Dualex traits, vegetation indices, and NDVI canopy tiers describe optical spectral properties—not automated disease confirmation or pixel lesion ground truth.
- **Pre-localized Potato bounding boxes:** The Deep MLP and Balanced Random Forest classify `HLT`, `BLD`, and `PVY` inside already-localized plant bounding boxes and are **not** an end-to-end YOLO box detector.
- **No Pearl Millet ML model:** Supervised water-stress classification awaits institutional TiHAN access approval.
- **Sensor spectral bounds:** Gao `NDWI (1240 nm)` is strictly omitted on both Specim IQ (`397.32–1003.58 nm`) and Specim AFX-10 (`397.67–1003.82 nm`).
- **Wheat Septoria (`doi:10.57745/WVP0FJ`):** Archived read-only (`NO-GO` for supervised ML).

---

## Testing & Verification

```bash
# Full Python test suite (runs cleanly using synthetic/tmp_path fixtures even without raw cubes)
MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra

# Frontend TypeScript check & Vite production bundle
cd frontend && npm run build
```

---

## Key Documentation

- **[docs/DEVELOPER_HANDOVER.md](docs/DEVELOPER_HANDOVER.md)** — Complete onboarding, architecture, setup, dataset guide, ML reproduction, API reference, troubleshooting, and contribution workflow.
- **[AGENTS.md](AGENTS.md)** & **[.agents/rules/](.agents/rules/)** — Persistent Antigravity project context and scientific safeguards.
- **[WEB_APP_README.md](WEB_APP_README.md)** — Focused React + FastAPI quick reference.
- **[docs/SCIENTIFIC_METHODOLOGY.md](docs/SCIENTIFIC_METHODOLOGY.md)** & **[docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)** — Detailed radiometric, geometric, and anti-leakage rules.
