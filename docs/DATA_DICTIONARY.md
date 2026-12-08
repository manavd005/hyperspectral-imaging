# Data Dictionary

Documents every array convention, file schema, header field, coordinate mapping, and label definition implemented in the codebase and audited in the Wheat Septoria dataset (`doi:10.57745/WVP0FJ`).

---

## 1. Core In-Memory Data Structures

### `HyperspectralCube` (`src/data/cube.py`)
- **`cube`**: 3D `np.ndarray` standardized to `(height, width, bands)` (`lines, samples, bands` for ENVI).
- **`wavelengths`**: Optional 1D `np.ndarray` of shape `(bands,)`, sorted strictly ascending in nanometers (`nm`).
- **`wavelength_unit`**: `"nm"`.
- **`radiometric_status`**: Explicit calibration state string (e.g., `"Unknown"`, `"Raw DN (Digital Numbers; not reflectance)"`, `"Reflectance"`).
- **`metadata`**: Dictionary preserving `acquisition_date`, `data_ignore_value`, `header_offset`, `description_fields`, etc.

### `FeatureMatrix` (`src/features/feature_matrix.py`)
- **`X`**: `np.ndarray` of shape `(n_samples, n_features)`, `float64`, where `n_samples == count(vegetation_mask == True)`.
- **`coordinates`**: `np.ndarray` of shape `(n_samples, 2)` `[row, col]` (`int32`) mapping 1:1 to cube rows/cols.
- **`pixel_indices`**: `np.ndarray` of shape `(n_samples,)` flattened row-major indices `row * width + col`.

---

## 2. ENVI / HySpex Native Specifications (`minor project data/`)

| Property | HySpex VNIR (`VNIR_1024_SN00601`) | HySpex SWIR (`SWIR_320me_SN3518`) |
| :--- | :--- | :--- |
| **Native Cube Shape `(lines, samples, bands)`** | `(1370, 1024, 216)` | `(420, 320, 256)` |
| **Pixel Dtype / ENVI Code / Byte Order** | `uint16` (`<u2`, code `12`, little-endian `0`) | `uint16` (`<u2`, code `12`, little-endian `0`) |
| **Interleave** | `bil` (`(lines, bands, samples)` on disk) | `bil` (`(lines, bands, samples)` on disk) |
| **Binary Header Offset** | `3,547,136` bytes | `1,974,272` bytes (`mct320x256.ccf` + `.set`) |
| **Exact `.hyspex` File Size** | `609,591,296` bytes (`~609.6 MB`) | `70,787,072` bytes (`~70.8 MB`) |
| **Wavelength Span (`wavelength units = nm`)** | `411.360017` – `993.172149 nm` (`216` bands) | `964.181280` – `2494.388419 nm` (`256` bands) |
| **`.hdr` `data ignore value`** | `4095` | `16383` *(Note: cubes contain `0.0` at `16383` and `~0.011%` voxels at `65535`)* |
| **`.hdr` Exposure Metadata** | `Integration time = 6500`, `Frameperiod = 6600` (`2021-03-24`) | `Integration time = 12000`, `Frameperiod = 17400`, `NumberOfAvg = 5`, `Number of background = 200`, `CalibAvailable = 1` |
| **Pixel Pitch (`.hdr` vs Paper `21.5 cm`)** | `0.28 mm` in `.hdr` / `93.4 × 87.6 µm` at `21.5 cm` (Paper) | `0.75 mm` in `.hdr` / `217 µm` at `21.5 cm` (Paper) |
| **`.jpg` Preview Reconstruction (Never Cube!)** | Transpose `(1024, 1370, 3)` RGB (`446, 535, 627 nm`; `r=0.9696`) | `np.rot90(band_994nm[idx=5], k=1)` → `(320, 420)` (`r=0.99934`) |

---

## 3. Metadata CSV Schemas (`dataverse_files/Data annotation/`)

All CSVs are **semicolon-delimited (`;`)** encoded in `latin-1`.

- **`Data_description.csv`** (`279` unique leaf rows):
  - `Pot [1]` (`1..48`): `10×10×10 cm` pot identifier (`24` `EPO_67`, `24` `EPO_68`).
  - `Side [2]` (`G` / `D`): Left (*gauche*) vs Right (*droit*) group of `3` plants per pot.
  - `Leaf [3]` (`1`, `2`, `3`): First ligulated leaf index of the 3 plants on that side.
  - `Genotype [4]`: Durum wheat cultivar `EPO_67` or `EPO_68`.
  - `Treatment [5]`: `Infected` (*Z. tritici* P1a `10^6` spores/mL) or `Non-infected` (water/Tween 20 mock).
  - `Confidence level [6]`: Static visual observer confidence (`1` = high confidence, `2` = low confidence due to overlapping senescence); **undated**.
- **`VNIR_data.csv` & `SWIR_data.csv`**: Expected leaf counts (`1–3`, blank = not imaged due to destructive sampling at `4, 7, 10, 14, 17 dpi`, `'NA'` = technical malfunction) per `(Pot, Side)` across `18` dates (`dpi -1, 0, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20`).

---

## 4. Leaf ROI Coordinate Conventions (`_leaf*.csv`)

- **Raw Format:** Headerless comma-separated integers `(col0, col1)` extracted from MATLAB R2021a reframed images (`1`-based indices):
  - `col0`: vertical line coordinate (`1..1370` VNIR; `1..420` SWIR).
  - `col1`: horizontal pixel coordinate inside cropped inoculation window (`1..781` VNIR; `1..307` SWIR — reported as `420×306` in paper text vs `307` columns on disk).
- **Provisional Native Mapping (`PARTIALLY_VERIFIED` — Never Auto-Promoted to `VERIFIED`):**
  - **VNIR (unflipped):** `cube_row = col0 - 1`, `cube_col = (col1 - 1) + dc`, provisional `dc ∈ [90, 125]` px (empirical fits `~95..120`).
  - **SWIR (horizontally flipped):** `cube_row = col0 - 1`, `cube_col = 320 - col1 + dc`, provisional `dc ∈ [-13, 0]` px.

---

## 5. Standardized Identifiers & Dataset Directory Layout

- **`plant_id`:** `POT{pot:02d}_{side}` (e.g., `POT13_G`)
- **`leaf_id`:** `POT{pot:02d}_{side}_L{leaf}` (e.g., `POT13_G_L1`) — *Note: metadata key only; physical cross-date tracking is unverified.*
- **`source_image_id`:** `{YYYYMMDD}_{SENSOR}_{POT:02d}_{SIDE}` (e.g., `20210324_VNIR_13_G`)

```text
<WHEAT_SEPTORIA_DATA_DIR>/    # default: "minor project data" (excluded from Git)
├── dataverse_files/Data annotation/
│   ├── Data_description.csv
│   ├── VNIR_data.csv
│   └── SWIR_data.csv
├── 20210311VNIR/             # Baseline (-1 dpi) VNIR, 92 groups on disk (82 clean)
├── 20210311SWIR/             # Baseline (-1 dpi) SWIR, 96 groups (93 clean)
├── 20210320SWIR/             # 8 dpi SWIR, 72 groups (72 clean)
├── 20210324SWIR/             # 12 dpi SWIR, 60 groups (60 clean)
├── 20210324VNIR/             # 12 dpi VNIR, 60 groups (60 clean)
└── 20210330SWIR/             # 18 dpi SWIR, 36 groups (36 clean)
```
