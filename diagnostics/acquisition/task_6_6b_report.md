# Task 6.6B — Controlled VNIR Acquisition and Validation (`2021-03-24`, `12 dpi`) Report

## Final Status: **`STOPPED`** (Mandatory Pre-Acquisition Storage Gate Failed)

---

## 1. Scope Confirmation
- Target requested: **VNIR only**, **`2021-03-24` (`12 dpi`) only**.
- Because the mandatory Section 1 pre-acquisition storage gate failed cleanly before download, **zero archives were downloaded, zero files were extracted, zero SWIR/other-date files were touched, and zero existing files were modified or deleted**.

## 2. Storage Gate Measurements & Feasibility Calculation
- **Volume:** `/dev/disk1s1` mounted on `/System/Volumes/Data`
- **Total Volume Capacity:** `250,790,436,864 B` (`250.790 GB` / `233.567 GiB`)
- **Current Available Space (`os.statvfs` / `df`):** **`53,423,067,136 B` (`53.423 GB` / `49.754 GiB`)** (`df -k` reports `52,201,764` 1K blocks = `53.455 GB`).
  - *Purgeable space note:* macOS `diskutil`, Finder AppleScript, and Swift Foundation resource-key queries could not run under sandbox restrictions; `statvfs`/`df` figures **include APFS purgeable space**, meaning guaranteed non-purgeable free space is `<= 53.423 GB`.
- **Existing `minor project data/` Directory:** `66,723,116 KiB` (`68.324 GB` physical blocks via `du -sk`; `74,308,851,745 B` / `74.309 GB` logical bytes across `2,033` files).
- **Target Archive (`2021-03-24` VNIR):** `25,825,260,883 B` (`25.825 GB`)
- **Expected Extracted Size (`1.3370x` baseline VNIR ratio):** `34,528,897,999 B` (`34.529 GB`) *(60 uncorrupted cubes alone = `~36.58 GB`)*
- **Estimated Peak Temporary Requirement (`archive + extracted`):** **`60,354,158,882 B` (`60.354 GB`)**
- **Conservative Requirement (`archive + extracted + 10.000 GB reserve`):** **`70,354,158,882 B` (`70.354 GB`)**
- **Projected Free Space at Peak Extraction (optimistic `statvfs`):** **`-6.931 GB`** (insufficient even without the `10 GB` reserve; **`-16.931 GB` below the `70.354 GB` mandatory requirement**).

**Gate Decision:** **STOPPED** cleanly before any network transfer. Existing data and the `10 GB` reserve were never put at risk.

## 3. Official Archive Verification (`doi:10.57745/WVP0FJ`)
Verified from [dataverse_metadata_raw.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/dataverse_metadata_raw.json) and `VNIR_data.csv`:
- **Repository:** `https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ`
- **Directory Label / Filename / File ID:** `Data/VNIR` / `20210324.zip` / `361481`
- **Official Size / Checksum:** `25,825,260,883` bytes (`25.825 GB`), `MD5 = 095c20cd484ba6c4e6c27276944219f7`
- **Schedule Match:** `12 dpi` (`60` pot-side groups, `172` leaves)
- **Download Checksum Result:** Not downloaded (stopped at storage gate).

## 4. Extraction Summary & Technical Validation
- **Extraction:** `0` files extracted; `20210324VNIR/` does not exist on disk.
- **Preservation Verified:** `20210311VNIR/` (`499` files, `55.584 GB`), `20210311SWIR/` (`548` files, `6.809 GB`), `20210320SWIR/` (`419` files, `5.107 GB`), `20210324SWIR/` (`352` files, `4.256 GB`), `20210330SWIR/` (`210` files, `2.553 GB`), and `dataverse_files/` (`5` files, `27,071 B`) remain completely untouched.

## 5. Regression Tests
- Executed `/usr/local/bin/python3 -m pytest -q`: **`132` total, `132` passed, `0` failed, `0` skipped** (`10` pre-existing `rasterio`/`tifffile` warnings).

## 6. Scientific Readiness & Actionable Next Option
- Task 6.4/6.5 readiness verdicts remain unchanged (`NO-GO` for supervised disease ML).
- Acquiring `2021-03-24 VNIR` cleanly with a guaranteed `10 GB` reserve requires either freeing at least **`~20–30 GB` of genuine non-purgeable disk space** (to exceed `70.354 GB` non-purgeable free) or directing acquisition/extraction onto an **external volume** with ≥ `100 GB` free space.
