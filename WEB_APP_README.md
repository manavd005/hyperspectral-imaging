# HyperCrop Health Intelligence — Local Web Application (React + FastAPI)

This guide explains how to install and launch the **React + Vite + TypeScript + Tailwind CSS** frontend and **FastAPI** backend wrapping the existing verified Grapevine hyperspectral analysis pipelines.

> **Preservation Note:** The original Streamlit dashboard ([`app.py`](app.py)) and all existing scientific Python modules under [`src/`](src/) remain completely intact and unchanged.

---

## 1. Folder Structure

```text
Hyperspectral imaging/
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI server exposing verified Python HSI analysis
│   └── requirements.txt         # FastAPI, Uvicorn, Pydantic, HTTPX dependencies
├── frontend/
│   ├── .gitignore               # Ignores node_modules/ and dist/
│   ├── README.md                # Frontend quick-start
│   ├── index.html
│   ├── package.json             # React 19, Vite 6, TypeScript, Tailwind CSS v4
│   ├── tsconfig.json
│   ├── vite.config.ts           # Proxies /api/* requests to http://127.0.0.1:8000
│   └── src/
│       ├── api/client.ts        # Typed API client with friendly error parsing
│       ├── types/api.ts         # TypeScript interfaces matching FastAPI schemas
│       ├── components/
│       │   ├── Layout.tsx                   # Sidebar nav, sample dropdown, advanced params
│       │   ├── InteractiveImageSelector.tsx # Clickable RGB pixel & ROI box picker
│       │   └── SpectralChart.tsx            # Interactive 204-band reflectance SVG chart
│       ├── pages/
│       │   ├── OverviewPage.tsx
│       │   ├── SampleAnalysisPage.tsx
│       │   ├── VegetationHealthPage.tsx
│       │   ├── SpectralExplorerPage.tsx
│       │   └── SegmentationComparisonPage.tsx
│       ├── App.tsx
│       ├── index.css
│       └── main.tsx
├── src/                         # Existing verified hyperspectral scientific modules (unchanged)
├── datasets/grapevine_poc/      # 8 MD5-verified Specim IQ cubes (local, Git-ignored)
├── tests/
│   └── test_web_backend.py      # FastAPI endpoint & single-cube cache unit tests
└── app.py                       # Original Streamlit UI (preserved)
```

---

## 2. Prerequisites & Installation

### Python Backend Dependencies

Ensure your Python environment (`>=3.10`) has the core project requirements plus FastAPI/Uvicorn:

```bash
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

### Node.js Frontend Dependencies

Requires Node.js (`>=18`) and `npm`:

```bash
cd frontend
npm install
cd ..
```

---

## 3. Launching the Local Application

Run the backend and frontend in two separate terminal windows from the project root:

**Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`):**

```bash
python3 -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Start React + Vite Frontend (`http://127.0.0.1:5173`):**

```bash
cd frontend
npm run dev
```

Open **`http://127.0.0.1:5173`** (or **`http://localhost:5173`**) in your browser. Vite automatically forwards `/api/*` requests to `http://127.0.0.1:8000`.

### Optional Dataset Path Override

By default, the backend loads cubes from `datasets/grapevine_poc/`. To point it at another directory, export:

```bash
export HYPERCROP_GRAPEVINE_DIR="/path/to/grapevine_poc"
```

---

## 4. API Endpoints Exposed

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health, dataset availability, supported/unsupported index summary |
| `GET` | `/api/samples` | Lists the 8 MD5-manifest Grapevine cubes & leaf-level metadata |
| `GET` | `/api/samples/{sample_id}/metadata` | Radiometric calibration specs, cube dimensions, MD5 hashes, Dualex stats |
| `GET` | `/api/samples/{sample_id}/visualizations` | RGB, CIR, conservative mask, inclusive mask, and RGB overlay PNGs |
| `GET` | `/api/samples/{sample_id}/indices` | Heatmaps & stats for `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI` (`NDWI` omitted) |
| `GET` | `/api/samples/{sample_id}/segmentation` | Conservative vs. inclusive class pixel counts, deltas, and plain explanations |
| `POST` | `/api/samples/{sample_id}/spectrum` | 204-band unclipped reflectance curve for a single pixel or rectangular ROI |

---

## 5. Scientific Boundaries

- **Exploratory POC only (`doi:10.57745/WW7TY7`):** All visualizations, vegetation indices, and spectral curves describe measured leaf reflectance patterns across 8 approved cubes (`2020-09-10`).
- **No automated disease diagnosis:** Leaf-level metadata (`Flavescence dorée`, `Healthy`, `Water stress`) and Dualex numbers are whole-leaf notes, not pixel-level ground truth masks.
- **No SWIR `NDWI`:** `NDWI (1240 nm)` is explicitly omitted because the Specim IQ sensor covers `397.32–1003.58 nm`.
