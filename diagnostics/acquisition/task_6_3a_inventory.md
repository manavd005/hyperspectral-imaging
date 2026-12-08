# Task 6.3A — Post-Inoculation Dataset Inventory and Storage Feasibility Audit

**Official Repository:** Recherche Data Gouv — `doi:10.57745/WVP0FJ` (`https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ`, Dataverse v1.0, released `2024-11-15T16:16:45Z`)
**Hard Policy Followed:** Zero data archives downloaded, zero archives extracted, zero files moved/deleted/modified, existing `20210311VNIR/` and `20210311SWIR/` baselines untouched.

---

## 1. Current Local Storage Status

| Storage Metric | Measured / Reported Value | Notes |
| :--- | :--- | :--- |
| **Volume & Mount** | `/dev/disk1s1` mounted on `/System/Volumes/Data` | Contains `/Users/mac/Desktop/Hyperspectral imaging` |
| **Total Volume Capacity** | **`250.79 GB`** (`233.57 GiB` / `244,912,536` 1K blocks) | APFS system data volume |
| **Used Space (`df` / `statvfs`)** | **`201.58 GB`** (`187.74 GiB`) | Includes existing `minor project data/` |
| **Available Space (`df -k` / `statvfs`)** | **`49.21 GB`** (`45.83 GiB` / `47,500,508` 1K blocks in `df`) | Includes APFS purgeable snapshots |
| **Guaranteed Non-Purgeable Free Space** | **`~35.0 GB`** (`~32.6 GiB`, user-reported Finder ceiling) | **Hard planning ceiling used for all feasibility checks** |
| **Existing `minor project data/` (Logical Bytes)** | **`62.39 GB`** (`58.11 GiB` = `62,392,835,554` bytes) | `20210311VNIR`: `55.58 GB`; `20210311SWIR`: `6.81 GB`; `dataverse_files`: `27.07 KB` |
| **Existing `minor project data/` (`du -sk` Physical Blocks)** | **`56.98 GB`** (`53.07 GiB` / `55,646,984` KiB) | Sparse zero-filled VNIR captures (`09_G–26_G`) occupy fewer physical blocks |
| **Duplicate / Leftover Archives in Workspace** | **`0` archives found** | No `.zip`, `.tar*`, `.7z`, `.gz`, or `.rar` files exist in project workspace |

---

## 2. Official Repository Inventory (`18` Acquisition Dates, `40` Files)

All `40` repository files are **`restricted = False` (open access)** with verified MD5 checksums recorded in [archive_inventory.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/archive_inventory.csv). Metadata CSVs (`Data_description.csv` `9,415 B`, `VNIR_data.csv` `5,642 B`, `SWIR_data.csv` `5,640 B`) match the exact MD5 checksums of the local copies already inside `minor project data/dataverse_files/Data annotation/`.

### Calibration Basis for Extracted Size Estimates (Clearly Distinguished from Verified Compressed Sizes)
- **Verified Sizes:** Compressed `.zip` byte counts come directly from the Dataverse API catalog (`dataverse_metadata_raw.json`).
- **Estimated Extracted Sizes:** Extrapolated from the measured `2021-03-11` (`-1 dpi`) baseline expansion ratios (`logical_extracted_bytes / zip_bytes`):
  - **VNIR expansion ratio:** `55,583,056,942 / 41,572,335,910` = **`1.3370x`** (verified physically via `du -sk`: `1.207x` on sparse blocks; `1.337x` conservative logical byte bound).
  - **SWIR expansion ratio:** `6,809,751,552 / 4,600,920,431` = **`1.4799x`**.
  - **Exception Marked `UNKNOWN`:** `2021-04-01` (`20 dpi`) VNIR is split across two parts (`20210401_part1.zip` = `30.91 GB` + `20210401_part2.zip` = `30.91 GB` = **`61.83 GB` compressed**) despite `VNIR_data.csv` scheduling only `36` pot-sides (identical count to `dpi 18` & `19` whose archives are `15.56–15.57 GB`). Because the contents of this unexpectedly large archive cannot be inspected remotely, its extracted size is explicitly marked **`UNKNOWN`**.

### Complete Date-by-Date Inventory (`2021-03-11` to `2021-04-01`)

| Date | `dpi` | Status | Sched. Groups | Sched. Leaves (VNIR `+`/`-`) | VNIR Zip (Verified, GB) | VNIR Est. Extracted (GB) | VNIR Extract Peak (GB) | SWIR Zip (Verified, GB) | SWIR Est. Extracted (GB) | SWIR Extract Peak (GB) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2021-03-11` | `-1` | **Already Local** | `96` | `128+` / `131-` | `41.57` | `55.58` *(actual)* | — | `4.60` | `6.81` *(actual)* | — |
| `2021-03-12` | `0` | Remote (`open`) | `96` | `133+` / `137-` | `41.39` | `55.34` | `96.73` | `4.63` | `6.85` | `11.48` |
| `2021-03-16` | `4` | Remote (`open`) | `96` | `138+` / `137-` | `41.76` | `55.84` | `97.60` | `4.62` | `6.84` | `11.46` |
| `2021-03-17` | `5` | Remote (`open`) | `84` | `118+` / `119-` | `36.06` | `48.21` | `84.27` | `4.05` | `5.99` | `10.04` |
| `2021-03-18` | `6` | Remote (`open`) | `84` | `119+` / `121-` | `36.34` | `48.59` | `84.93` | `4.04` | `5.98` | `10.02` |
| `2021-03-19` | `7` | Remote (`open`) | `84` | `119+` / `121-` | `36.18` | `48.38` | `84.57` | `4.12` | `6.10` | `10.22` |
| `2021-03-20` | `8` | Remote (`open`) | `72` | `100+` / `103-` | `31.06` | `41.53` | `72.58` | `3.53` | `5.23` | `8.76` |
| `2021-03-22` | `10` | Remote (`open`) | `72` | `100+` / `100-` | `30.64` | `40.97` | `71.62` | `3.49` | `5.16` | `8.65` |
| `2021-03-23` | `11` | Remote (`open`) | `60` | `86+` / `86-` | `25.90` | `34.63` | `60.52` | `2.95` | `4.37` | `7.33` |
| `2021-03-24` | `12` | Remote (`open`) | `60` | `86+` / `86-` | `25.83` | `34.53` | `60.35` | `2.96` | `4.38` | `7.34` |
| `2021-03-25` | `13` | Remote (`open`) | `60` | `86+` / `86-` | `25.74` | `34.41` | `60.15` | `2.96` | `4.38` | `7.34` |
| `2021-03-26` | `14` | Remote (`open`) | `60` | `85+` / `86-` | `25.76` | `34.44` | `60.20` | `2.95` | `4.37` | `7.33` |
| `2021-03-27` | `15` | Remote (`open`) | `48` | `68+` / `69-` | `20.79` | `27.80` | `48.60` | `2.37` | `3.50` | `5.87` |
| `2021-03-28` | `16` | Remote (`open`) | `48` | `68+` / `68-` | `20.76` | `27.76` | `48.51` | `2.36` | `3.50` | `5.86` |
| `2021-03-29` | `17` | Remote (`open`) | `48` | `68+` / `68-` | `20.72` | `27.71` | `48.43` | `2.36` | `3.50` | `5.86` |
| `2021-03-30` | `18` | Remote (`open`) | `36` | `50+` / `52-` | `15.56` | `20.80` | `36.36` | `1.78` | `2.63` | `4.40` |
| `2021-03-31` | `19` | Remote (`open`) | `36` | `50+` / `52-` | `15.57` | `20.82` | `36.39` | `1.77` | `2.63` | `4.40` |
| `2021-04-01` | `20` | Remote (`open`) | `36` | `50+` / `52-` | `61.83` *(2 parts)* | **`UNKNOWN`** | **`UNKNOWN`** | `1.77` | `2.62` | `4.40` |

*Note: Extract Peak = Compressed `.zip` + Estimated Extracted Folder (simultaneous disk requirement during extraction or when retaining both zip and extracted data).*

---

## 3. Storage Feasibility Scenarios vs. ~35 GB Free Space Limit

Full scenario calculations are stored in [storage_scenarios.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/storage_scenarios.json):

| Scenario | Description | Compressed Size | Est. Extracted Size | Temp Peak During Extract / Retain Both | Fits 35 GB Limit? |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **A** | Download archive only (single early VNIR `20210316`) | `41.76 GB` | — | `41.76 GB` | **NO** |
| **A** | Download archive only (mid/late VNIR `20210324` / `20210330`) | `25.83` / `15.56 GB` | — | `25.83` / `15.56 GB` | **YES** (zip only, unextracted) |
| **A** | Download archive only (any single SWIR date) | `1.77–4.63 GB` | — | `1.77–4.63 GB` | **YES** |
| **B** | Download + extract 1 VNIR early/mid date (`20210316` / `20210324`) | `41.76` / `25.83 GB` | `55.84` / `34.53 GB` | `97.60` / `60.35 GB` | **NO** |
| **B** | Download + extract 1 late VNIR date (`20210330`, `18 dpi`) | `15.56 GB` | `20.80 GB` | `36.36 GB` | **NO / UNSAFE** (exceeds `35 GB`) |
| **B** | Download + extract 1 SWIR date (`20210330` or `20210324` or `20210316`) | `1.78–4.62 GB` | `2.63–6.84 GB` | `4.40–11.46 GB` | **YES** (`23–30 GB` free left) |
| **C** | Download + extract 1 date for BOTH sensors (`20210330`, smallest) | `17.34 GB` | `23.43 GB` | `40.76 GB` | **NO** |
| **D** | Sequential 3-date SWIR (`20210320`, `20210324`, `20210330`; delete zip after verify) | `8.27 GB` total | `12.24 GB` total | **`14.01 GB` peak** (`20.51 GB` if zips kept) | **YES** (`~21 GB` free left) |
| **D** | 2 late VNIR dates (`20210330` + `20210331`) | `31.13 GB` | `41.62 GB` | `72.75 GB` | **NO** |
| **E** | Complete 17 post-inoculation SWIR dates | `52.73 GB` | `78.04 GB` | `130.77 GB` | **NO** |
| **E** | Complete 17 post-inoculation VNIR dates (`+ 20210401`) | `511.89 GB` | `601.75 GB` *(excl. `0401`)* + `UNKNOWN` | `> 1,113 GB` | **NO** |

---

## 4. Recommended Minimal Acquisition Strategy (For Future User Approval Only)

### Critical Trade-Off Identified from Metadata & Task 6.2
- **Metadata Selection (`VNIR_data.csv`, `SWIR_data.csv`):** Every acquisition date from `dpi = 4` (`2021-03-16`) through `dpi = 19` (`2021-03-31`) keeps a nearly **50/50 balanced `Infected` / `Non-infected`** design across **both genotypes (`EPO_67`, `EPO_68`)**. Destructive sampling removes ~12 pot-sides every few days (`96 → 84 → 72 → 60 → 48 → 36` groups).
- **Sensor Scientific Trade-Off:**
  - **VNIR (`411–993 nm`)** captures chlorophyll/red-edge/necrosis pigments critical for *Zymoseptoria tritici* symptoms and has `0.28 mm/px` spatial resolution (`22/96` baseline groups geometrically localized), **but every single post-inoculation VNIR archive exceeds `35 GB` peak extraction storage** on internal SSD.
  - **SWIR (`964–2494 nm`)** fits comfortably inside `35 GB` (`1.77–4.63 GB` zip), **but lacks chlorophyll red-edge bands** and showed higher background contamination (`45/259` baseline leaves) and `65/96` ambiguous horizontal crop fits in Task 6.2.

### Two Viable Paths (No Downloads Started)
1. **Option 1 — Recommended Best Scientific Path (External Drive ≥ 250 GB):**
   - Store downloaded `.zip` archives and extracted VNIR + SWIR folders on an external SSD, keeping internal Mac disk untouched (`~35 GB` safe).
   - Acquire **4 strategically spaced post-inoculation dates** (both sensors): **`2021-03-16` (`4 dpi`, early/pre-symptomatic)**, **`2021-03-20` (`8 dpi`, transition)**, **`2021-03-24` (`12 dpi`, mid-symptomatic)**, **`2021-03-30` (`18 dpi`, late-symptomatic)** → **`~127.1 GB` compressed / `~169.9 GB` extracted**.
2. **Option 2 — Minimal Internal-Only Feasibility Plan (Strictly Inside ~35 GB Free Space):**
   - **SWIR 3-date longitudinal progression (`dpi 8, 12, 18`):** Download and verify **`20210320.zip`** (`3.53 GB`), **`20210324.zip`** (`2.96 GB`), and **`20210330.zip`** (`1.78 GB`) under `Data/SWIR/` **one at a time**: verify MD5 → extract → verify `.hdr`/`.hyspex` integrity → delete verified `.zip` before downloading the next.
   - **Storage envelope:** **`12.24 GB` final extracted footprint**, **`14.01 GB` peak temporary disk usage**, leaving **`~21 GB` free headroom**. Paired with the already-local `2021-03-11` (`-1 dpi`) SWIR baseline (`6.81 GB`), this covers pre-inoculation plus 3 post-inoculation stages (`-1, 8, 12, 18 dpi`) for SWIR water/biochemical modeling.
   - *(Note: Local VNIR extraction on `2021-03-30` (`18 dpi`) requires `~36.36 GB` zip+extracted peak and is **NOT recommended** on `35 GB` free internal space unless streamed directly or after freeing `≥15 GB` additional space.)*

---

## 5. Exact Remaining Uncertainties
1. **`2021-04-01` (`20 dpi`) VNIR Archive Anomaly:** Why `20210401_part1.zip` + `part2.zip` equals `61.83 GB` compressed despite `36` scheduled pot-sides (`~15.57 GB` on `dpi 18` and `19`) cannot be verified without listing/inspecting zip contents.
2. **Unconfirmed Corruption Rate in Post-Inoculation Dates:** Whether later VNIR dates also contain zero/partial-zero captures (as found in `11` baseline VNIR `G`-side groups) cannot be known until extracted and audited.
3. **Purgeable vs. Non-Purgeable APFS Space:** `statvfs`/`df` reports `49.21 GB` (`45.83 GiB`), whereas non-purgeable guaranteed space is `~35.0 GB`; relying on purgeable reclaim during large unzips risks out-of-disk failures.
4. **Crop Offset Provenance:** As established in Task 6.2, post-inoculation leaf CSVs will likely share the same `PARTIALLY_VERIFIED` crop offset limitation unless upstream scripts are obtained.
