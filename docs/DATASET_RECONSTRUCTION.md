# Reproducible Dataset Reconstruction Guide

All large hyperspectral binary cubes (`.hyspex`, `.zip`) and original local dataset directories are excluded from GitHub to comply with repository size limits and open-data provenance rules. A collaborator can deterministically reconstruct and verify the exact documented dataset inventory on any machine directly from the official repository using [data/dataset_manifest.json](../data/dataset_manifest.json) and [scripts/reconstruct_dataset.py](../scripts/reconstruct_dataset.py).

---

## 1. Official Source Attribution

- **Dataset Title:** *Early detection of septoria infection on wheat leaves using hyperspectral imaging data*
- **Repository (Data INRAE / Recherche Data Gouv):** [`doi:10.57745/WVP0FJ`](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ)
- **Associated Data Article:** Latchoumane et al. (2025), *Data in Brief*, Vol. 59, Article 111404 — DOI [`10.1016/j.dib.2025.111404`](https://doi.org/10.1016/j.dib.2025.111404) (`PMC11919375`)
- **License:** Etalab Open License 2.0

---

## 2. Documented Metadata Files (`Data annotation`)

These three metadata CSVs (`20,697 B` total) are downloaded into `<data_root>/dataverse_files/Data annotation/` and MD5-checked automatically by `ensure_metadata_files()`:

| Filename | File ID | Size (Bytes) | Official MD5 | Role |
| :--- | :---: | :---: | :--- | :--- |
| `Data_description.csv` | `347352` | `9,415` | `2efd148e433016da14a3209e6db575df` | Master `(Pot, Side, Leaf)` -> `Genotype`, `Treatment`, static visual `Confidence level` |
| `SWIR_data.csv` | `347351` | `5,640` | `12dc1a89b7f0d648948750247ef488a3` | Expected SWIR leaf count per `(Pot, Side)` across 18 dates (`dpi -1..20`) |
| `VNIR_data.csv` | `347350` | `5,642` | `181f1f7a63b0434210d57841e3d7d7f8` | Expected VNIR leaf count per `(Pot, Side)` across 18 dates (`dpi -1..20`) |

---

## 3. Documented Local Acquisition Inventory (6 Acquisitions)

Total footprint of all 6 acquisitions reconstructed on disk: **`110,969,355,919` bytes (`110.97 GB` uncompressed excluding OS `.DS_Store`)**, or **`80,268,378,442` bytes (`80.27 GB` compressed)**. Because streaming ZIP64 extraction never stores the `.zip` and extracted cubes simultaneously, each individual acquisition peaks strictly at its extracted size.

| Sensor | Date (`dpi`) | Archive (`File ID`, Dir) | Compressed Bytes (GB) | Official MD5 | Extracted Bytes (GB) | Dest Folder | Groups (Sched / Clean) | Files (excl. OS) |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: |
| **VNIR** | `2021-03-11` (`-1`) | `20210311.zip` (`349086`, `Data/VNIR`) | `41,572,335,910` (`41.572`) | `376e6a4360657f28a4bbc0eaaea88223` | `55,583,798,371` (`55.584`) | `20210311VNIR/` | `96` (`92` dirs, `82` clean) | `498` |
| **SWIR** | `2021-03-11` (`-1`) | `20210311.zip` (`398058`, `Data/SWIR`) | `4,600,920,431` (`4.601`) | `7ad4e3b5a9a14704af51191269d2e019` | `6,808,965,048` (`6.809`) | `20210311SWIR/` | `96` (`96` dirs, `93` clean) | `547` |
| **SWIR** | `2021-03-20` (`8`) | `20210320.zip` (`398071`, `Data/SWIR`) | `3,533,622,676` (`3.534`) | `920eae2f573345946c25d1017e0097c2` | `5,107,129,213` (`5.107`) | `20210320SWIR/` | `72` (`72` clean) | `419` |
| **SWIR** | `2021-03-24` (`12`) | `20210324.zip` (`398069`, `Data/SWIR`) | `2,961,134,996` (`2.961`) | `1ca4b396374785949679bd8400abc09c` | `4,255,977,987` (`4.256`) | `20210324SWIR/` | `60` (`60` clean) | `352` |
| **VNIR** | `2021-03-24` (`12`) | `20210324.zip` (`361481`, `Data/VNIR`) | `25,825,260,883` (`25.825`) | `095c20cd484ba6c4e6c27276944219f7` | `36,660,556,309` (`36.661`) | `20210324VNIR/` | `60` (`60` clean) | `352` |
| **SWIR** | `2021-03-30` (`18`) | `20210330.zip` (`398070`, `Data/SWIR`) | `1,775,103,546` (`1.775`) | `b0ad3196a83dd47ea9f476d80c445aaa` | `2,552,908,991` (`2.553`) | `20210330SWIR/` | `36` (`36` clean) | `210` |

### ENVI Specifications & Known Archive Caveats
- **VNIR (`VNIR_1024_SN00601`):** `(lines=1370, samples=1024, bands=216)`, `uint16` (`data type=12`, little-endian), `BIL`, `header offset = 3,547,136 B`, `411.36–993.17 nm`, `data ignore value = 4095`. Baseline `20210311VNIR` contains upstream defects (`4` missing groups `18_G, 21_G, 22_G, 23_G`, `6` zero-filled, `5` partial-zero, `13` null-byte CSVs, `32_G` misplaced inside `31_G/`) automatically isolated by `audit_wheat_septoria_integrity`.
- **SWIR (`SWIR_320me_SN3518`):** `(lines=420, samples=320, bands=256)`, `uint16` (`data type=12`, little-endian), `BIL`, `header offset = 1,974,272 B`, `964.18–2494.39 nm`, `data ignore value = 16383`. Baseline `20210311SWIR` has `18_D` misplaced inside `18_G/` and `G/D` count table swaps on `Pot 13` and `Pot 25` in `SWIR_data.csv`.
- **All Dates:** Values are dark-subtracted **Raw DN** (not physical reflectance), and leaf CSV horizontal crop offsets remain **`PARTIALLY_VERIFIED`** (`VNIR ~95..120 px`; `SWIR -13..0 px` horizontally flipped).

---

## 4. Reconstruction CLI Workflow

All reconstruction logic lives in [src/datasets/wheat_septoria_reconstruct.py](../src/datasets/wheat_septoria_reconstruct.py) and [scripts/reconstruct_dataset.py](../scripts/reconstruct_dataset.py):

1. **Inspect Catalog & Check Space (Dry Run):**
   ```bash
   python scripts/reconstruct_dataset.py --list
   python scripts/reconstruct_dataset.py --sensor VNIR --date 2021-03-24 --dry-run
   ```
2. **Reconstruct Single Acquisition (e.g. `2021-03-24` VNIR using Streaming ZIP64):**
   ```bash
   python scripts/reconstruct_dataset.py --sensor VNIR --date 2021-03-24 --data-root "minor project data"
   ```
   What this executes automatically:
   - Fetches and cross-checks live Dataverse metadata (`file_id`, `filesize`, `checksum`)
   - Reads the ZIP64 Central Directory tail via HTTP `Range` (`exact_uncompressed_bytes` & SWIR/traversal check)
   - Enforces filesystem free space >= `uncompressed_bytes + reserve` (`--min-reserve-gb`, default `5.0 GB`)
   - Streams the archive into `_staging_<id>/` while computing full-stream `MD5` (with `Range` socket-interrupt recovery) and per-file `CRC32` + uncompressed byte counts
   - Atomically commits `<data_root>/<extracted_dir>/`
   - Runs `audit_wheat_septoria_integrity(..., scan_binary_payloads=True)` + `load_envi_cube` validation
   - Writes `<data_root>/acquisition_manifests/<id>_validation.json`
3. **Reconstruct Only the Lightweight SWIR Multi-Date Subset (~`18.7 GB` total):**
   ```bash
   python scripts/reconstruct_dataset.py --sensor SWIR --data-root "/path/to/data"
   ```
4. **Reconstruct All 6 Documented Acquisitions (~`111 GB` + `>= 5 GB` reserve recommended on External SSD):**
   ```bash
   python scripts/reconstruct_dataset.py --all --data-root "/Volumes/ExternalSSD/wheat_septoria"
   ```
5. **Validate Pre-Downloaded Local Folders Without Downloading:**
   ```bash
   python scripts/reconstruct_dataset.py --all --verify-only --data-root "minor project data"
   ```

*(Additional unacquired repository dates—e.g. `2021-03-12` through `2021-04-01` VNIR/SWIR—are cataloged in [diagnostics/acquisition/archive_inventory.csv](../diagnostics/acquisition/archive_inventory.csv), totaling `> 600 GB` uncompressed; only the 6 locally verified acquisitions above are included in `data/dataset_manifest.json`.)*
