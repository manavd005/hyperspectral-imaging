# Task 6.6B-R1 — Revised Storage Gate and Controlled VNIR Acquisition (`2021-03-24`, `12 dpi`)

## Final Status: **`PASS`**

**Absolute Scope Verified:** Acquired and validated **only** `Data/VNIR/20210324.zip` (`2021-03-24`, `12 dpi`, `VNIR`, `file_id = 361481`) into `minor project data/20210324VNIR/`. Zero SWIR archives or other dates were downloaded, and all existing acquisitions (`20210311VNIR/`, `20210311SWIR/`, `20210320SWIR/`, `20210324SWIR/`, `20210330SWIR/`, `dataverse_files/`) remain untouched.

---

## 1. Storage & Acquisition Method

- **Volume:** `/dev/disk1s1` mounted on `/System/Volumes/Data` (`250.790 GB` total capacity)
- **Initial Free Space (Measured Freshly):**
  - `os.statvfs` / `NSURLVolumeAvailableCapacityKey` / APFS `Capacity Not Allocated`: **`63.004–63.016 GB`** (`63,015,886,848 B` at script start)
  - `NSURLVolumeAvailableCapacityForImportantUsageKey`: `63.249 GB`
  - `NSURLVolumeAvailableCapacityForOpportunisticUsageKey`: `50.695 GB`
- **Archive & Exact Uncompressed Sizes (Verified Live):**
  - Compressed `.zip` (`file_id = 361481`): **`25,825,260,883 B` (`25.825 GB`)**
  - Exact uncompressed footprint from live ZIP64 Central Directory (`413` entries): **`36,660,556,309 B` (`36.661 GB`)**
  - Combined zip + extracted storage (`62.486 GB`) would have exceeded the `60.000 GB` task cap and threatened the `5.000 GB` reserve.
- **Chosen Method:** Single-pass Range-resilient HTTPS streaming extraction directly into staging directory `minor project data/_staging_20210324VNIR/` via custom ZIP64/DEFLATE parser ([stream_vnir_acquire.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/stream_vnir_acquire.py)), computing incremental `MD5` across the complete `25,825,260,883`-byte wire stream and per-member `CRC32` + exact byte counts on every extracted file before atomic rename to `20210324VNIR/`.
- **Peak & Final Storage:**
  - **Peak task consumption:** **`36,660,556,309 B` (`36.661 GB`)** (`<< 60.000 GB` budget)
  - **Minimum observed free space:** **`28,117,880,832 B` (`28.118 GB`)** (`>> 5.000 GB` reserve)
  - **Final free space:** **`28.126 GB`** APFS unallocated / `NSURLVolumeAvailableCapacityKey` (`28.382 GB` important usage, `15.817 GB` opportunistic usage).

---

## 2. Verification, Validation & Safeguards ([validation_20210324VNIR.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/validation_20210324VNIR.json))

- **MD5 Checksum:** Complete wire stream (`25,825,260,883 B`) matched official `095c20cd484ba6c4e6c27276944219f7` exactly; all `352` files passed `CRC32` and uncompressed size checks.
- **Integrity Audit (`audit_wheat_septoria_integrity`):** **`60 / 60` clean groups** (`13_G`..`48_G`, `172` leaf CSVs, `60` `.hdr`, `60` `.hyspex`, `60` `.jpg`); `0` missing, truncated, all-zero, or partial-zero payloads; `0` null-byte, duplicate-coordinate, or out-of-bounds CSVs; `0` misplaced files.
- **ENVI & Loader Compatibility:** All `60` headers verify `(1370, 1024, 216)`, `uint16` (`<u2`), `BIL`, `header_offset = 3,547,136 B`, wavelengths `411.360017–993.172149 nm`, `data ignore value = 4095.0`, `Integration time = 6500`, `Frameperiod = 6600`, `acquisition_date = 2021-03-24`. Sample cubes (`13_G..17_G`) loaded cleanly via `load_envi_cube` (`0` NaN/Inf, `~0.00002` `4095.0` ignore-value fraction, status `Raw DN`). Existing baseline VNIR and all 4 SWIR acquisitions remain readable.
- **Metadata & Coordinate Findings:** Matches `VNIR_data.csv` at `12 dpi` (`60` groups, `172` leaves); `col1_max = 781` across all `172` CSVs (`col1_min` reaches `>1` on short/inset leaves `27, 47, 55, 70, 227`); `2` scans (`24_G`, `46_D`) repeat the exact same non-monotonic `(L1, L2, L3)` tray ordering observed in `20210324SWIR`.
- **Scientific Safeguards:** All mappings remain **`PARTIALLY_VERIFIED`**, radiometric units remain **`Raw DN`**, physical leaf identity across dates remains unverified, and supervised disease ML remains **`NO-GO`**.
- **Regression Tests (`/usr/local/bin/python3 -m pytest -q`):** **`134` total, `134` passed, `0` failed, `0` skipped, `10` pre-existing warnings** (including `2` new tests in [test_stream_vnir_acquire.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/tests/test_stream_vnir_acquire.py)).
- **Cleanup:** No `.zip` file was left on disk; temporary `_staging_20210324VNIR/` was committed atomically to `minor project data/20210324VNIR/`.
