# Second Independent Audit: Wheat Septoria ROI Coordinate Mapping & Dataset Integrity

**Date:** 2026-12-08  
**Scope:** Standalone diagnostic audit of `minor project data/` (`20210311VNIR`, `20210311SWIR`, `dataverse_files`). No existing project modules (`src/`, `app.py`, `tests/`) or original dataset files were modified.

---

## 1. Re-verification of Native Coordinate Mapping & Discovery of Column Crop / Flip Transforms

Testing `cube_row = col0 - 1, cube_col = col1 - 1` directly on the native `.hyspex` cubes `(lines, samples, bands)` revealed **two critical sensor-specific column discrepancies** that were masked in the first visual check on `01_D`:

1. **VNIR (`1370 × 1024 × 216`, CSV `col1 = 1..781`):**
   - `col0` maps directly to `cube_row = col0 - 1` (1-based line index).
   - However, `col1` (`1..781`) corresponds to a **781-pixel horizontal crop** inside the `1024`-sample width, shifted right by **`dc ≈ +113` pixels** (`cube_col = (col1 - 1) + 113`, spanning samples `113..893`).
   - Evidence across `10` VNIR groups (`01_D, 01_G, 02_D, 03_D, 05_D, 08_D, 12_D, 33_D, 37_D, 39_D`):
     - Naive `col = col1 - 1`: `65.84%–88.29%` inside Otsu 800 nm leaf foreground.
     - Fixed `dc = +113` (`col = col1 - 1 + 113`): **`95.84%–97.64%`** inside visible leaf foreground (up `+30` percentage points on `02_D` and `08_D`), with leaf notches and bends aligning visibly in `01_vnir_native_cube_01D_overlays.png`.
     - Per-group optimal `dc` across those 10 groups varied slightly (`96–123 px`, with curved `01_D leaf2`, `01_G leaf2`, `39_D leaf2` peaking at `113`, `115`, `113`).

2. **SWIR (`420 × 320 × 256`, CSV `col1 = 1..307`):**
   - `col0` maps directly to `cube_row = col0 - 1`.
   - **`col1` (`1..307`) is horizontally flipped relative to the native SWIR `.hyspex` sample axis!**
   - Physical proof: in `SWIR 01_D leaf3`, the physical leaf in `01_D.hyspex` slopes upward from left (`row ~292`) to right (`row ~284`), whereas the unflipped CSV slopes downward (`row 284` to `292`). Flipping the column axis (`cube_col = 320 - col1 + dc` with `dc ∈ [-13, 0]`, e.g., `dc = -13` → `307 - col1` or `dc = 0` → `320 - col1`) restores the exact leaf slope and curvature across all 10 tested SWIR groups:
     - Naive unflipped: `38.99%–82.43%` inside 1260 nm leaf foreground (`08_D: 46.63%`, `12_D: 39.16%`, `33_D: 38.99%`).
     - Flipped (`320 - col1` / `307 - col1`): **`85.62%–91.01%`** (`12_D: 85.62%`, `33_D: 90.23%`, `08_D: 89.32%`).

- **Root cause:** The annotators segmented leaves in the **preview/exported image orientation** (`VNIR JPG = transpose(cube)`, `SWIR JPG = rot90_ccw(cube)`, where `rot90_ccw` flips the `sample` axis!) after cropping the `sample` axis to `781` px (VNIR) and `307` px (SWIR).

See:
- `diagnostics/roi_mapping/audit_2/01_vnir_native_cube_01D_overlays.png`
- `diagnostics/roi_mapping/audit_2/02_swir_native_cube_01D_overlays.png`

---

## 2. Resolution of the 1–3 Pixel Discrepancy (Row Offsets `-2, -1, 0, +1, +2`)

The apparent `1–10 px` vertical discrepancy reported earlier was an artifact of omitting the VNIR `+113 px` column crop offset and SWIR horizontal flip on tilted/curved leaves. Once the column transform is applied (`VNIR: dc=+113`, `SWIR: 307 - col1`), systematic testing of `row_offset ∈ {-2, -1, 0, +1, +2}` relative to `(col0 - 1)` in `01_D` (`coordinate_offset_analysis.csv`) shows **`row_offset = 0` (`cube_row = col0 - 1`) peaks consistently and symmetrically across all three leaves**:

| Sensor | Leaf | `dr = -2` Vis % | `dr = -1` Vis % | **`dr = 0` Vis % (`col0-1`)** | `dr = +1` Vis % (`col0`) | `dr = +2` Vis % | `dr=0` Top / Bot Rim % | `dr=0` Mean Metric (NDVI / SWIR Ratio) |
|---|---|---|---|---|---|---|---|---|
| VNIR | `leaf1` | 93.88% | 96.53% | **97.57%** | 95.75% | 93.11% | 68.76% / 39.56% | 0.5821 (med 0.5941) |
| VNIR | `leaf2` | 90.46% | 94.50% | **96.14%** | 93.59% | 89.57% | 63.12% / 41.49% | 0.5839 (med 0.5976) |
| VNIR | `leaf3` | 89.98% | 94.13% | **96.03%** | 93.57% | 89.41% | 59.15% / 45.84% | 0.5707 (med 0.5806) |
| SWIR | `leaf1` | 73.01% | 80.99% | **84.50%** | 81.88% | 75.59% | 32.90% / 43.97% | 0.3570 (med 0.3647) |
| SWIR | `leaf2` | 65.65% | 77.33% | **82.92%** | 80.64% | 70.10% | 19.54% / 47.88% | 0.3428 (med 0.3644) |
| SWIR | `leaf3` | 66.81% | 78.83% | **85.28%** | 82.00% | 70.41% | 27.36% / 53.75% | 0.3426 (med 0.3536) |

At `dr = +1` (`col0` unshifted), VNIR `top_rim_inside_pct` jumps to `99.74%–100.00%` while `bot_rim_inside_pct` drops to `0.00%`, proving a 1-pixel downward bias (`col0` is 1-based, so `cube_row = col0 - 1` is exact). Confirmed identically across `01_G` and `39_D` in `coordinate_offset_analysis.csv` and `03_offset_boundary_analysis.png`.

**Remaining spatial uncertainty:** While `row = col0 - 1` is resolved, the exact per-image column crop start (`dc ≈ +113` in VNIR, `dc ∈ [-13, 0]` in SWIR) is undocumented in `.hdr` or `Data_description.csv` and varies slightly (`~96–123 px` in VNIR).

---

## 3. Complete 96-Group Dataset Inventory Reconciliation (`dataset_inventory.csv`)

Expected groups per sensor: `48 pots × 2 sides (G, D) = 96`.

| Metric | VNIR (`20210311VNIR`) | SWIR (`20210311SWIR`) | Notes |
|---|---|---|---|
| Expected groups | 96 | 96 | `01_G..48_D` |
| Existing group folders | 92 | 96 | VNIR missing: `18_G, 21_G, 22_G, 23_G` |
| `.hdr` files in own folder | 87 | 95 | Plus 1 misplaced each (`VNIR 31_G/32_G.hdr`, `SWIR 18_G/18_D.hdr`) |
| `.hyspex` files in own folder | 90 | 95 | Plus 1 misplaced each (`VNIR 31_G/32_G.hyspex`, `SWIR 18_G/18_D.hyspex`) |
| Complete `.hdr`/`.hyspex` pairs (own folder) | 87 | 95 | Total pairs on disk: 88 VNIR, 96 SWIR |
| Valid non-zero payloads (own folder) | **79** | **95** | Plus misplaced valid payloads (`VNIR 32_G`, `SWIR 18_D`) → 80 VNIR, 96 SWIR total |
| Zero / partial-zero payloads | **8** | 0 | VNIR: `09_G, 10_G, 13_G, 14_G, 15_G, 16_G, 19_G, 25_G` |
| `.hyspex` missing `.hdr` | **3** | 0 | VNIR: `17_G, 20_G, 26_G` (all 3 are 100% `0x00` bytes) |
| Missing `.jpg` in own folder | 11 | 1 | `SWIR 18_D.jpg` is in `18_G/` |
| Expected leaves at 0 dpi (`VNIR/SWIR_data.csv`) | 270 | 270 | Across 96 pot-sides |
| Valid readable leaf CSVs | 223 | 259 | Plus misplaced `VNIR 31_G/32_G_leaf1.csv` |
| Unreadable null-byte leaf CSVs | **13** | 0 | All 13 are 100% `0x00` bytes on VNIR `G`-side (`10_G`–`26_G`) |
| Missing expected leaf CSVs (vs 0 dpi table) | 38 | 16 |Includes missing folders + dropped leaves |

---

## 4. Forensics of the 8 Problematic VNIR Cubes (`problematic_vnir_groups.csv`)

All 8 problematic VNIR cubes (plus the 3 missing-`.hdr` cubes `17_G, 20_G, 26_G`) have exact nominal file size `609,591,296` bytes (`3,547,136 + 1370 × 1024 × 216 × 2`), yet their `.hdr` states `Number of frames = 1370` and `lines = 1370`. Thus, trailing zero lines are **not** legitimate partial acquisitions — they are corrupted/incomplete archive extractions (`0x00` zero-padded).

| Group | Zero Lines / 1370 | % Zero | Non-Zero Range | Leaf CSV Status | Leaf ROI Intersect Non-Zero | Verdict |
|---|---|---|---|---|---|---|
| `09_G` | 1,326 | 96.79% | `0..43` (white panel only) | `leaf3` valid (`28,002`) | **0.0%** | **Exclude & Re-download** |
| `10_G` | 629 | 45.91% | `0..740` | `leaf1,3` null-byte; `leaf2` missing | **0.0%** | **Exclude & Re-download** |
| `13_G` | 947 | 69.12% | `0..422` | `leaf1,2` valid | **0.0%** | **Exclude & Re-download** |
| `14_G` | 1,019 | 74.38% | `0..350` | `leaf1,2,3` valid | **0.0%** | **Exclude & Re-download** |
| `15_G` | 1,370 | 100.00% | None | `leaf1,2` valid | **0.0%** | **Exclude & Re-download** |
| `16_G` | 1,347 | 98.32% | `0..22` | `leaf2` valid; `leaf1,3` null-byte | **0.0%** | **Exclude & Re-download** |
| `19_G` | 1,370 | 100.00% | None | `leaf2` null-byte | **0.0%** | **Exclude & Re-download** |
| `25_G` | 1,370 | 100.00% | None | `leaf1` null-byte | **0.0%** | **Exclude & Re-download** |

*(Also: `17_G`, `20_G`, `26_G` lack `.hdr` files and their `609,591,296`-byte `.hyspex` files are `0x00` in both the header offset region and all `1,370` pixel lines → **Exclude & Re-download**.)*

See `diagnostics/roi_mapping/audit_2/04_problematic_vnir_cubes.png`.

---

## 5. Missing Headers (`17_G, 20_G, 26_G`) and 13 Null-Byte CSVs

- Exhaustive search across `minor project data/` confirms:
  - No `.zip`/`.tar`/archive files remain in the workspace.
  - Readable VNIR `.hdr` files for `17_G, 20_G, 26_G` do **not** exist anywhere in `minor project data/` (only the SWIR `.hdr`s exist under `20210311SWIR/`).
  - All 13 VNIR leaf CSVs (`10_G_leaf{1,3}`, `16_G_leaf{1,3}`, `17_G_leaf{1,3}`, `19_G_leaf2`, `24_G_leaf{1,2,3}`, `25_G_leaf1`, `26_G_leaf{1,3}`) consist **100% of `0x00` null bytes** (`all_null_bytes = True`), and no readable VNIR copies exist elsewhere on disk.
  - Because `17_G, 20_G, 26_G` `.hyspex` payloads are also 100% `0x00`, all of VNIR `G`-side pots `09–26` must be **re-downloaded from the original Recherche Data Gouv repository (`doi:10.57745/WVP0FJ`)**.

---

## 6. Sensor-Specific JPG Transformation Verification (`05_jpg_band_correlation_verification.png`)

- **VNIR `01_D.jpg` (`1024 × 1370 × 3`):**
  - Header `default bands = {80, 52, 15}` → `625.14 nm, 549.37 nm, 449.25 nm` (1-based).
  - **Exact `cube.transpose(1, 0, 2)`**: `r_all = 0.9688` (per-channel RGB: `[0.9757, 0.9613, 0.9725]`) vs. `rot90_ccw` `r_all = 0.8375`.
- **SWIR `01_D.jpg` (`320 × 420` Grayscale `L`):**
  - Header `default bands = {80, 200, 45}` → `1438.25 nm, 2158.34 nm, 1228.22 nm` (1-based).
  - **Exact `np.rot90(band_45, k=1)` (90° CCW of 1228.2 nm band)**: **`r = 0.9975`** (vs. `transpose` `r = 0.9147`; mean of 3 default bands `rot90_ccw` `r = 0.9813`).
- JPG coordinates remain strictly separate from native `.hyspex` cube coordinates.

---

## 7. Scientific Reliability Assessment

| Component | Conclusion | Justification |
|---|---|---|
| **Native VNIR loading** | **VERIFIED** | Intact BIL `uint16` cubes (`1370 × 1024 × 216`, `216` bands `411.36–993.17 nm`) match `.hdr` specifications and correlate `r = 0.9688` with `01_D.jpg` (`79` valid in own folders + `1` misplaced `32_G`). |
| **Native SWIR loading** | **VERIFIED** | All `96/96` BIL `uint16` cubes (`420 × 320 × 256`, `256` bands `964.18–2494.39 nm`) are intact non-zero payloads correlating `r = 0.9975` with `01_D.jpg`. |
| **VNIR leaf annotation mapping** | **PARTIALLY VERIFIED** | `cube_row = col0 - 1` (`0 px` residual) is verified across all leaves, and a `dc ≈ +113` crop shift raises foreground overlap to `95.8%–97.7%`; however, the exact per-image crop origin (`96–123 px`) is undocumented in metadata. |
| **SWIR leaf annotation mapping** | **PARTIALLY VERIFIED** | `cube_row = col0 - 1` and horizontal flip (`cube_col = 320 - col1 + dc`) are verified (raising overlap from `39%–82%` to `85.6%–91.4%` and matching leaf curvature), but the exact 13-pixel crop shift (`dc ∈ [-13, 0]`) is undocumented. |
| **VNIR dataset completeness** | **FAILED** | `4` missing group folders (`18_G, 21_G, 22_G, 23_G`), `8` zero/partial-zero `.hyspex` cubes, `3` missing `.hdr` + zeroed `.hyspex`, `13` null-byte leaf CSVs, and `1` misplaced group (`32_G` in `31_G/`). |
| **SWIR dataset completeness** | **PARTIALLY VERIFIED** | `96/96` valid `.hdr`/`.hyspex` pairs and `259` valid CSVs (`0` corrupt), but `18_D.{hdr,hyspex,jpg}` is misplaced inside `18_G/` and `16` expected `0 dpi` leaf CSVs are absent. |
| **Leaf-only spectral extraction** | **PARTIALLY VERIFIED** | Reliable **only** on verified non-zero cubes with valid CSVs after applying VNIR `+113` shift / SWIR horizontal flip and intersecting with a spectral foreground/NDVI mask (or 1–2 px interior erosion) to eliminate border pixels and any residual per-image `±10 px` column-crop shift. |

---

## 8. Deliverables Produced (`diagnostics/roi_mapping/audit_2/`)

1. `diagnostics/roi_mapping/audit_2/second_audit_report.md`
2. `diagnostics/roi_mapping/audit_2/dataset_inventory.csv` (`192` expected pot-side rows across VNIR & SWIR)
3. `diagnostics/roi_mapping/audit_2/problematic_vnir_groups.csv` (`8` zero/partial-zero + `3` missing-hdr groups)
4. `diagnostics/roi_mapping/audit_2/coordinate_offset_analysis.csv` (`90` rows across offsets `-2..+2`, naive vs. corrected, `01_D`, `01_G`, `39_D`)
5. `diagnostics/roi_mapping/audit_2/01_vnir_native_cube_01D_overlays.png`
6. `diagnostics/roi_mapping/audit_2/02_swir_native_cube_01D_overlays.png`
7. `diagnostics/roi_mapping/audit_2/03_offset_boundary_analysis.png`
8. `diagnostics/roi_mapping/audit_2/04_problematic_vnir_cubes.png`
9. `diagnostics/roi_mapping/audit_2/05_jpg_band_correlation_verification.png`
10. `diagnostics/roi_mapping/audit_2/00_zoomed_leaf_boundary_outlines.png`
