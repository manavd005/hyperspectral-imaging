# Fresh-Machine Installation & Environment Setup

This guide assumes you are starting on a fresh laptop with no prior local setup from the original development machine.

---

## 1. Platform Support & Tested Environment

| Platform                         | Support Status               | Notes                                                                                                                                                                                                                                                                                                                    |
| :------------------------------- | :--------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **macOS**                        | **Historical Reference**     | Original reference environment tested on macOS with **Python `3.13.1`** (`134` tests passed in the earlier historical verification; the current `139`-test suite has not been freshly verified on macOS).                                                                                                                |
| **Linux (Ubuntu/Debian/Fedora)** | **Portable / Untested Here** | Pure Python + standard binary wheels (`rasterio`, `scipy`, `scikit-image`). Storage gating uses cross-platform `shutil.disk_usage()`.                                                                                                                                                                                    |
| **Windows 10/11**                | **Verified & Tested**        | Verified in an isolated `.venv` on Windows with **Python `3.13.1`** installed from `requirements-lock.txt` (`139/139` `pytest` passing in Task 6.8B–6.8C). `check_storage_budget()` uses cross-platform `shutil.disk_usage()` (archived acquisition scripts under `diagnostics/acquisition/` still retain `os.statvfs`). |

- **Python Requirement:** `>= 3.10` (macOS historical reference `3.13.1`; current `139`-test suite verified on Windows `Python 3.13.1`).
- **System Dependencies:** Standard binary wheels on PyPI bundle GDAL/PROJ inside `rasterio>=1.4.0`; prebuilt wheels installed cleanly on macOS (historical reference) and Windows `Python 3.13.1` (Linux untested here).

---

## 2. Clone the Repository

Verify Git is installed (`git --version`) and clone:

```bash
git clone https://github.com/manavd005/hyperspectral-imaging.git
cd hyperspectral-imaging
```

---

## 3. Create Virtual Environment & Install Dependencies

### Option A — Reproducible Pinned Environment (Reference macOS Snapshot; Installed & Verified on Windows Python 3.13.1)

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

### Option B — Flexible Version Ranges (Python 3.10–3.13)

```bash
pip install -r requirements.txt
```

_(Optionally editable install via `pip install -e ".[dev]"` using `pyproject.toml`.)_

---

## 4. Environment Variables & Dataset Root Configuration

Copy `.env.example` if you want to store the reconstructed raw datasets outside the repository directory (for example, on an external SSD, since all 6 acquisitions total **`~111 GB`** uncompressed):

```bash
cp .env.example .env
```

Edit `.env` or export directly in your shell:

```bash
# POSIX (macOS / Linux)
export WHEAT_SEPTORIA_DATA_DIR="/path/to/external_ssd/wheat_septoria"

# Default when unset: relative directory `minor project data` inside repo root
```

Never commit `.env` (already excluded by `.gitignore`).

---

## 5. Run the Automated Test Suite

Verify the installation before downloading large data (all unit tests run without needing the 111 GB raw dataset):

```bash
pytest -v
```

Expected output on Windows `Python 3.13.1` (`.venv`, Task 6.8B–6.8C): `139 passed` (`0 failed`, `0 skipped`; `10` advisory warnings from `rasterio` `NotGeoreferencedWarning` and `tifffile` `DeprecationWarning` on synthetic GeoTIFF fixtures without geospatial CRS — not test failures). _(Note: `134` tests passed in the earlier historical macOS verification; the current `139`-test suite has not been freshly verified on macOS.)_

---

## 6. Launch the Streamlit Application

```bash
streamlit run app.py
```

By default Streamlit opens `http://localhost:8501`.

- **Without raw Wheat Septoria cubes:** Sections 1–4 run immediately on included lightweight fixtures (`sample_data/multiband_drone_cube.tif`, `sample_data/drone_bands/`, or the in-app synthetic canopy generator). Synthetic fixtures verify **software execution only**, not biological or disease-detection validity.
- **Automatic download safeguard:** Launching `app.py` **never** triggers automatic dataset downloads. Section 5 cleanly shows missing-directory status until you explicitly reconstruct data.
- **Verification & advisory warnings:** On Windows `Python 3.13.1` (`.venv`), `streamlit run app.py` passed HTTP health/HTML checks (`200 ok`) and `sample_data/` end-to-end workflows passed via `streamlit.testing.v1.AppTest`. Interactive Chrome browser verification remains incomplete (`DevToolsActivePort` unavailable). Under `streamlit 1.65.0`, `app.py` emits advisory `use_container_width` deprecation warnings in logs.

---

## 7. Reconstruct Official Wheat Septoria Acquisitions

Inspect documented acquisitions and selectively download/validate what fits your storage:

```bash
# View inventory
python scripts/reconstruct_dataset.py --list

# Download only metadata CSVs (~20 KB)
python scripts/reconstruct_dataset.py --metadata-only

# Dry-run feasibility check for a specific acquisition (e.g. 2021-03-30 SWIR)
python scripts/reconstruct_dataset.py --sensor SWIR --date 2021-03-30 --dry-run

# Stream, MD5/CRC32 verify, extract & validate 2021-03-30 SWIR (~2.55 GB)
python scripts/reconstruct_dataset.py --sensor SWIR --date 2021-03-30
```

See [DATASET_RECONSTRUCTION.md](DATASET_RECONSTRUCTION.md) for all 6 acquisitions and external-drive storage planning.

---

## 8. Common Setup Issues & Solutions

| Issue                                                             | Cause                                                              | Fix                                                                                                                                                     |
| :---------------------------------------------------------------- | :----------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ModuleNotFoundError: No module named 'src'`                      | Running Python from outside repo root without `PYTHONPATH=.`       | Run commands from repository root (`pytest` uses `pyproject.toml` `pythonpath = ["."]`), or `export PYTHONPATH=.`                                       |
| `rasterio` install failure on very new Python                     | Missing prebuilt binary wheel for bleeding-edge CPython            | Use Python `3.10`–`3.13` and upgrade `pip` first                                                                                                        |
| `Matplotlib created a temporary cache directory` warning          | Non-writable `$HOME/.matplotlib`                                   | `export MPLCONFIGDIR=/tmp/matplotlib_cache`                                                                                                             |
| Storage gate failure during `reconstruct_dataset.py`              | Target volume lacks uncompressed size + `5 GB` reserve             | Point `--data-root` / `WHEAT_SEPTORIA_DATA_DIR` to an external drive or use `--sensor SWIR --date 2021-03-30` (`2.55 GB`)                               |
| `os.statvfs` in historical `diagnostics/acquisition/*.py` scripts | Archived macOS acquisition logs/scripts predate cross-platform fix | Active `check_storage_budget()` in `src/datasets/wheat_septoria_reconstruct.py` uses cross-platform `shutil.disk_usage()` and works natively on Windows |
