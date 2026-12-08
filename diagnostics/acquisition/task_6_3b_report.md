# Task 6.3B — Controlled Download and Validation Report (Three Post-Inoculation SWIR Acquisitions)

**Authorized Scope:** Sequential acquisition, checksum verification, safe extraction, full integrity validation, and verified temporary ZIP cleanup for:
1. `2021-03-20` (`8 dpi`, `SWIR`) → `minor project data/20210320SWIR/`
2. `2021-03-24` (`12 dpi`, `SWIR`) → `minor project data/20210324SWIR/`
3. `2021-03-30` (`18 dpi`, `SWIR`) → `minor project data/20210330SWIR/`

**Baseline Preservation Confirmed:** Existing `minor project data/20210311VNIR/`, `minor project data/20210311SWIR/`, and `minor project data/dataverse_files/` remain completely untouched. No VNIR archives or other dates were downloaded, and no ML training was performed.

---

## 1. Sequential Execution, Storage Monitoring & Checksum Verification

| Step / Date | `dpi` | File ID & Official Archive | Verified Size (Bytes / GB) | MD5 Checksum (Verified) | Exact Extracted (Bytes / GB) | Peak Temp Footprint (GB) | Post-Cleanup Free (`conservative` / `statvfs` GB) |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| **Start Baseline** | `-1` | *(Existing `20210311VNIR` + `SWIR`)* | — | — | — | — | `35.000` / `49.052` |
| **1. `2021-03-20`** | `8` | `398071` / `20210320.zip` | `3,533,622,676` (`3.534 GB`) | `920eae2f573345946c25d1017e0097c2` | `5,107,129,213` (`5.107 GB`) | `8.641 GB` (`40.405 GB` `statvfs`, `26.359 GB` cons.) | `29.893` / `43.946` |
| **2. `2021-03-24`** | `12` | `398069` / `20210324.zip` | `2,961,134,996` (`2.961 GB`) | `1ca4b396374785949679bd8400abc09c` | `4,255,977,987` (`4.256 GB`) | `7.217 GB` (`36.715 GB` `statvfs`, `22.676 GB` cons.) | `25.637` / `39.685` |
| **3. `2021-03-30`** | `18` | `398070` / `20210330.zip` | `1,775,103,546` (`1.775 GB`) | `b0ad3196a83dd47ea9f476d80c445aaa` | `2,552,908,991` (`2.553 GB`) | `4.328 GB` (`35.350 GB` `statvfs`, `21.309 GB` cons.) | **`23.084`** / **`37.129`** |
| **Total Added (Net)** | `8,12,18` | `3` temporary `.zip`s deleted after verification | `8,269,861,218` (`8.270 GB`) | `3/3` MD5 exact match | **`11,916,016,191` (`11.916 GB`)** | Max peak never violated `10.0 GB` reserve | **`23.084 GB`** cons. (`>10 GB`) |

---

## 2. Integrity Validation Summary (`audit_wheat_septoria_integrity` + `load_envi_cube`)

Each archive passed path-traversal safety checks (stripped single top-level wrapper `{date}/`), non-overwrite extraction, full line-by-line zero-payload verification (`scan_binary_payloads=True`), ENVI header/binary pairing checks, `SWIR_data.csv` & `Data_description.csv` count verification, leaf CSV validation, and representative native cube reads (`load_envi_cube`):

| Folder | `dpi` | Groups Audited | Valid Clean Groups | Missing / Zero / Partial-Zero / Truncated | Null-Byte / Missing / Duplicate / OOB CSVs | Misplaced / Missing Meta | Sample Cubes Verified (`lines, samples, bands`, dtype, wl nm, ignore, status) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `20210320SWIR/` | `8` | `72` | **`72 / 72`** | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0` | `13_G`, `13_D`, `14_G`: `(420, 320, 256)`, `uint16`, `964.18–2494.39 nm`, `ignore=16383.0`, `acq=2021-03-20`, `Raw DN` |
| `20210324SWIR/` | `12` | `60` | **`60 / 60`** | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0` | `13_G`, `14_G`, `15_G`: `(420, 320, 256)`, `uint16`, `964.18–2494.39 nm`, `ignore=16383.0`, `acq=2021-03-24`, `Raw DN` |
| `20210330SWIR/` | `18` | `36` | **`36 / 36`** | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0` | `13_G`, `14_G`, `15_G`: `(420, 320, 256)`, `uint16`, `964.18–2494.39 nm`, `ignore=16383.0`, `acq=2021-03-30`, `Raw DN` |
| **Combined Post-Inoculation** | `8,12,18` | **`168`** | **`168 / 168`** | **`0`** | **`0`** | **`0`** | `9/9` sample cubes verified (`964.18–2494.39 nm`, `Raw DN (Digital Numbers; not reflectance)`) |

---

## 3. Scientific Guardrails Preserved
- Native cubes remain **Raw DN (`uint16`)**, not calibrated reflectance.
- Leaf ROI CSV coordinate mappings in the new acquisitions retain **`PARTIALLY_VERIFIED`** status (`SWIR: cube_row = col0 - 1`, `cube_col = 320 - col1 + dc`, `dc ∈ [-13, 0]`) — same folder structure does **not** promote crop offsets to `VERIFIED`; independent geometric validation & contamination checks must still be run before any spectral extraction or downstream ML.
- Original annotations and metadata remain unmodified.

---

## 4. Saved Per-Date Validation Logs & Scripts
- Acquisition runner: [controlled_swir_acquire.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/controlled_swir_acquire.py)
- `2021-03-20` (`8 dpi`) validation JSON: [validation_20210320SWIR.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/validation_20210320SWIR.json)
- `2021-03-24` (`12 dpi`) validation JSON: [validation_20210324SWIR.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/validation_20210324SWIR.json)
- `2021-03-30` (`18 dpi`) validation JSON: [validation_20210330SWIR.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/validation_20210330SWIR.json)
