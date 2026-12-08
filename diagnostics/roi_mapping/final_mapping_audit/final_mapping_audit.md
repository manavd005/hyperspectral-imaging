# Final Evidence Audit: VNIR and SWIR Coordinate Transformations

**Dataset:** Wheat Septoria Hyperspectral Dataset (`minor project data/`, `20210311VNIR/`, `20210311SWIR/`)
**Audit Scope:** NDVI-independent provenance & geometric/structural verification across **14 representative VNIR groups** and **14 representative SWIR groups** (84 leaf CSVs total), plus visual verification across 8 high-resolution comparison figures and 1 multi-group summary chart.
**Non-Invasive Guarantee:** No existing project code (`src/`, `app.py`, `tests/`), dataset cubes, `.hdr`, `.jpg`, or leaf `.csv` annotations were modified.

---

## Executive Classification

| Sensor | Overall Status | Verified Components | Uncertain / Partially Verified Component |
| :--- | :--- | :--- | :--- |
| **VNIR** (`1370 × 1024 × 216`, `0.28 mm/px`) | **PARTIALLY VERIFIED** | • **Row mapping:** `cube_row = col0 - 1` (`best_dr ∈ {-1, 0}`, `r = 0.9752–0.9928`)<br>• **Orientation:** Non-flipped identity (`corr_y = +0.9873`, `corr_w = +0.8920` vs flipped `-0.7121`)<br>• **Crop width:** Fixed `781` columns (`col1 ∈ [1..781]` in `42/42` leaves) | • **Exact crop start offset `dc`:** Geometric fits span `95..120` (median `103` raw, `106` demeaned shape) vs Audit-2 vegetation-mask median `113`; sharp-curvature groups diverge (`01_G`/`14_D`/`39_D` peak at `dc = 103` vs `07_G` at `113–114`), indicating either small per-image crop shifts or `~10 px` undocumented crop origin uncertainty. |
| **SWIR** (`420 × 320 × 256`, `0.75 mm/px`) | **PARTIALLY VERIFIED** | • **Row mapping:** `cube_row = col0 - 1` (`best_dr = 0` in `14/14` groups, `r = 0.8214–0.9797`)<br>• **Horizontal flip:** `320 - col1 + dc` (`corr_y = +0.9123`, `RMSE = 0.916 px` vs unflipped `-0.6824`, `5.562 px`)<br>• **JPG provenance link:** `.jpg = rot90(band, k=1)` (`r = 0.9649–0.9758`), which flips `sample` (`jpg_row = 319 - sample`)<br>• **Crop width:** Fixed `307` columns (`col1 ∈ [1..307]` in `42/42` leaves) | • **Exact crop start offset `dc ∈ [-13, 0]`:** After removing `-0.432 px` subpixel edge-shadow bias, `9/14` groups peak at `dm_best_dc = 0` (`RMSE_dm = 0.726 px` at `dc = 0` vs `0.721 px` per-group best), a `0.005 px` difference too small at `0.75 mm/px` resolution to uniquely distinguish fixed `dc = 0` vs per-image `dc ∈ [-13, 0]` without crop script documentation. |

---

## 1. Original Annotation Provenance Investigation

### Local Metadata & File Inspection
- **`minor project data/dataverse_files/MANIFEST.TXT`**, **`Data_description.csv`**, **`VNIR_data.csv`**, and **`SWIR_data.csv`**: Document pot IDs (`01..48`), pot side (`G`/`D`), leaf number (`1..3`), cultivar (`EPO_67`, `EPO_68`), treatment (`Infected`, `Non-infected`), `18` acquisition dates (`dpi -1..20`), and annotation confidence (`1`/`2`). None of these files specify pixel coordinate conventions, bounding crop windows, or image export rotations.
- **`01_D.hdr` (VNIR & SWIR):**
  - VNIR: `lines = 1370`, `samples = 1024`, `bands = 216`, `interleave = bil`, `header offset = 3547136`, `default bands = {80, 52, 15}`, `Pixelsize x/y = 0.000280` m (`0.28 mm/px`, `286.7 mm` swath).
  - SWIR: `lines = 420`, `samples = 320`, `bands = 256`, `interleave = bil`, `header offset = 1974272`, `default bands = {80, 200, 45}`, `Pixelsize x/y = 0.000750` m (`0.75 mm/px`, `240.0 mm` swath).
  - Neither `.hdr` file contains ROI crop offsets or orientation flags relative to `.csv` masks.

### Public Repository & Data Paper Check
- Public dataset record **DOI `10.57745/WVP0FJ`** (Recherche Data Gouv) and associated *Data in Brief* article **DOI `10.1016/j.dib.2025.111404`** (Latchoumane et al., 2025) confirm dual HySpex pushbroom cameras (`VNIR_1024_SN00601`, `SWIR_320me_SN3518`), Spectralon reflectance panel (`SRS99`), controlled tray setup with three horizontally mounted leaves, and `.hyspex`/`.hdr`/`.jpg`/`.csv` outputs. However, accessible public summaries do not document exact cropping software parameters (`781` px VNIR, `307` px SWIR) or image orientation transforms used during mask extraction.

### Provenance Finding on Intermediate Cropping & JPG Orientation
1. **Uniform Crop Width Proven Across All Leaves:** Inspecting all `42` VNIR leaves and `42` SWIR leaves across the 14 audited groups (`check_leaf_edges_and_crop_window.py`) shows **`0/42` partial-span leaves**:
   - Every VNIR leaf CSV spans `col1 ∈ [1..781]` (`781 px × 0.28 mm/px = 218.7 mm`).
   - Every SWIR leaf CSV spans `col1 ∈ [1..307]` (`307 px × 0.75 mm/px = 230.25 mm`).
   Thus, all leaf CSVs were definitively segmented on a **horizontally cropped ~22–23 cm tray-window intermediate image**, not the raw `1024`-sample (VNIR) or `320`-sample (SWIR) native cubes.
2. **Direct Provenance Link for SWIR Flip via `.jpg` Orientation:**
   - VNIR `.jpg` (`1024 × 1370 × 3`) matches `cube[:, :, [79, 51, 14]].transpose(1, 0, 2)` (`r = 0.7776–0.7934` on unstretched DN; `r = 0.9688` under gamma/contrast mapping verified in Audit 2), preserving `sample` ascending from top to bottom (`jpg_row = native_sample`).
   - SWIR `.jpg` (`320 × 420`) matches **`np.rot90(cube[:, :, 79], k=1)`** (`r = 0.9649–0.9758` across all 14 groups), which **reverses the `sample` axis** (`jpg_row = 319 - native_sample`). Therefore, SWIR masks extracted from the `rot90`-oriented SWIR raster inherit the exact `320 - col1 + dc` horizontal reversal.

---

## 2. NDVI-Independent Geometric Verification Methodology

To verify coordinate mappings **without optimizing NDVI or spectral vegetation masks**, `run_geometric_evidence_audit.py` extracted physical leaf geometry purely from **panchromatic cube intensity (`cube.mean(axis=2)`)** and single structural bands (`550 nm` VNIR / `1650 nm` SWIR):
1. **Row Axis Verification (`verify_row_alignment`):** Cross-correlated horizontal broadband intensity profiles (central 60% width) against CSV row pixel density over vertical shifts `dr`.
2. **Physical Leaf Extraction (`extract_physical_leaf_profile`):** Applied grayscale Otsu thresholding inside each leaf strip against tray floor intensity to extract physical leaf centerline `y_phys(x)` and physical leaf thickness `w_phys(x)`.
3. **Shape, Slope, Curvature & Width Matching (`evaluate_offset_grid`):** Computed:
   - Raw centerline `RMSE_y(dc)` (`px`)
   - **Demeaned curve-shape `RMSE_dm(dc)`** (`px`), removing any constant vertical Otsu edge/shadow bias
   - Centerline Pearson correlation `corr_y` (sensitive to leaf tilt, bends, and kinks)
   - Leaf thickness correlation `corr_w` (`w_csv` vs `w_phys`)

---

## 3. VNIR Evidence Across 14 Representative Groups

Across all `14` audited VNIR groups (`01_G, 01_D, 03_G, 05_D, 07_G, 08_D, 12_D, 14_D, 29_G, 34_G, 37_D, 39_D, 43_D, 48_D`):

- **Row Axis (`cube_row = col0 - 1`):** `row_best_dr ∈ {-1, 0}` in all `14/14` groups (`row_corr_dr0 = 0.9752–0.9928`). Direct vertical cross-section inspection of `VNIR 14_D L2` at `c1 = 387` (`col0 - 1 = [591..623]`) shows symmetric top/bottom physical edge intensity transitions (`1374` at row `591`, `2261` at row `623`, vs background `302–460`).
- **Orientation (Identity vs Flipped):** Unflipped `col1 - 1 + dc` achieves mean `corr_y = +0.9873` (`+0.9533` to `+0.9998`), mean `corr_w = +0.8920`, and mean `RMSE_y = 0.566 px`, whereas horizontally flipped coordinates fail completely (`corr_y = -0.7121`, `RMSE_y = 18.43 px`).
- **Cause & Nature of `dc` Variation (`95..120 px`):**
  1. **Leaf-shape vs shadow-bias trade-off explains much of Audit 2's spread:** Panchromatic Otsu segmentation sits slightly higher on leaves illuminated from one side, creating a mean vertical bias of `+0.437 px` at `dc = 113` (`y_csv - y_phys`). On shallow-slope leaves (`05_D`, `12_D`, `34_G`), this subpixel bias widens the `±0.5 px` flat valley to `[80..140]` (`dc_tol_band`).
  2. **However, sharp-curvature groups genuinely diverge slightly in optimal `dc`:**
     - `01_G` (`y_std = 18.5 px`): peaks sharply at **`dc = 103`** (`RMSE_y = 0.346 px`, `dm_dc = 103`, `corr_w = 0.884`) vs **`0.685 px` at `dc = 113`**.
     - `14_D` (`y_std = 24.1 px`): peaks sharply at **`dc = 103`** (`RMSE_y = 0.350 px`, `corr_y = 0.9998`, `corr_w = 0.9562`) vs **`0.815 px` at `dc = 113`**.
     - `39_D` (`y_std = 20.1 px`): peaks at **`dc = 103`** (`RMSE_y = 0.588 px`, `dm_dc = 103`) vs **`0.918 px` at `dc = 113`**.
     - Conversely, `07_G` (`y_std = 13.9 px`) peaks at **`dc = 114`** (`0.697 px` vs `1.012 px` at `103`), and `08_D` (`y_std = 25.3 px`) peaks at **`dc = 107`** (`0.461 px`, `tol = [100..118]`).
  3. **Fixed tray fixtures remain stationary:** High-reflectance tray rail/fixture peaks sit at fixed native columns `L = 217`, `R = 821` in `01_G, 07_G, 14_D, 29_G, 39_D`, while black ink fiducial marks (`550 nm` dark troughs) shift with manual leaf placement (`~48..150` left, `~895..1003` right) rather than pinning `dc`.
  4. **Conclusion for VNIR:** Because `dc` varies modestly (`~101–116` even on high-curvature leaves, full range `95–120`, geometric median `103`, Audit-2 veg-mask median `113`) and crop bounds are undocumented, **a single fixed `dc` introduces up to `~10–15 px` (`~2.8–4.2 mm`) horizontal edge uncertainty on some groups**.

| Visual Comparisons (VNIR) | Summary & 4 Representative Groups |
| :--- | :--- |
| Multi-group summary | [00_multi_group_geometric_summary.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/00_multi_group_geometric_summary.png) |
| Group `01_G` (`best_dc = 103`) | [vnir_comparison_01_G.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/vnir_comparison_01_G.png) |
| Group `08_D` (`best_dc = 107`) | [vnir_comparison_08_D.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/vnir_comparison_08_D.png) |
| Group `14_D` (`best_dc = 103`) | [vnir_comparison_14_D.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/vnir_comparison_14_D.png) |
| Group `39_D` (`best_dc = 103`) | [vnir_comparison_39_D.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/vnir_comparison_39_D.png) |

---

## 4. SWIR Evidence Across 14 Representative Groups

Across all `14` audited SWIR groups (`01_G` through `48_D`):

- **Row Axis (`cube_row = col0 - 1`):** **`row_best_dr = 0` in `14/14` groups** (`r = 0.8214–0.9797`). Cross-section inspection of `SWIR 14_D L2` (`col0 - 1 = [180..190]`) and `SWIR 43_D L2` (`col0 - 1 = [223..235]`) confirms exact leaf boundaries (`2070–2411` inside `[181..190]` vs dark shadow `217` at row `191`; `2126–2122` inside `[224..235]` vs shadow `186` at row `236`).
- **Horizontal Flip (`cube_col = 320 - col1 + dc`) Proven Independently of NDVI:**
  - Flipped mapping achieves mean centerline correlation **`+0.9123`** (`+0.7563` to `+0.9903`), mean `RMSE_y = 0.916 px`, and positive width correlation **`+0.6376`**.
  - Unflipped mapping fails across all sloped leaves (`mean corr_y = -0.6824`, `RMSE_y = 5.562 px`; e.g., `14_D`: `-0.8655` vs `+0.9722`, `34_G`: `-0.9496` vs `+0.9835`, `39_D`: `-0.9803` vs `+0.9903`).
  - Physically corroborated by `group.jpg = np.rot90(band, k=1)` (`r = 0.9649–0.9758`), which reverses the sample coordinate axis.
- **Cause of `-13..0 px` Variation:**
  - Mathematically, fitting `307` cropped columns inside `samples = 320` strictly bounds `dc ∈ [-13, 0]`.
  - On tilted SWIR leaves (`0.75 mm/px`, `4–15 px` leaf width), the leaf casts a dark shadow on its lower edge (`gray = 96–217` vs tray `400–480`), producing a **`-0.432 px` vertical Otsu bias** (`fixed_bias_y_mean`). Because `Δx = Δy / slope`, a `-0.5 px` vertical bias shifts `raw_dc` to `-13` on downward-sloped groups (`14_D`, `29_G`, `39_D`).
  - Once this vertical bias is removed via **demeaned curve-shape RMSE (`dm_best_dc`)**, **`9/14` groups shift to `dm_best_dc = 0`** (median `0.0`), and group-mean `RMSE_dm` across `[-13, 0]` is nearly indistinguishable (`0.721 px` per-group best vs `0.726 px` at fixed `dc = 0`, difference `0.005 px`). In `34_G` and `43_D`, higher `RMSE_y` (`1.5–1.6 px`) arises on the curled left leaf segment (`x < 100`) where intensity shadows confuse single-band Otsu width while the CSV mask correctly tracks the full physical leaf blade.

| Visual Comparisons (SWIR) | Summary & 4 Representative Groups |
| :--- | :--- |
| Group `01_D` (`dm_dc = -9`, `raw_dc = 0`) | [swir_comparison_01_D.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/swir_comparison_01_D.png) |
| Group `14_D` (`raw_dc = -13`, `dm_dc = -1`) | [swir_comparison_14_D.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/swir_comparison_14_D.png) |
| Group `34_G` (`raw_dc = 0`, `dm_dc = -3`) | [swir_comparison_34_G.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/swir_comparison_34_G.png) |
| Group `43_D` (`raw_dc = 0`, `dm_dc = 0`) | [swir_comparison_43_D.png](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/swir_comparison_43_D.png) |

---

## 5. Recommended Safe Extraction Policy (Before Model Training)

1. **Use the Verified Row & Orientation Transforms:**
   - **VNIR:** `cube_row = col0 - 1`, `cube_col = (col1 - 1) + dc`.
   - **SWIR:** `cube_row = col0 - 1`, `cube_col = (320 - col1) + dc`.
2. **Do Not Hardcode Blind Edge-to-Edge Extraction Without Margin or Per-Image Offset:**
   - Because `dc` has `~10–25 px` unresolved variance in VNIR (`~95..120 px`) and `[-13, 0]` (`≤ 13 px`) ambiguity in SWIR:
     - **Option A (Preferred — Per-Image Geometric Registration):** For each cube, estimate `dc` inside the physically constrained range (`[90, 125]` VNIR; `[-13, 0]` SWIR) by aligning CSV leaf centerlines/profiles against cube spatial structure (non-NDVI broadband/gradient alignment) and log per-group fit RMSE as a QC check.
     - **Option B (Conservative Interior Trimming + Erosion):** If using nominal reference offsets (`dc_VNIR ≈ 103` or `113`; `dc_SWIR ≈ 0` or `-6`), trim the outer `±15 px` horizontal CSV ends (`col1 ∈ [20..761]` VNIR; `[15..292]` SWIR) to stay well inside ink pen marks and crop boundaries, and apply `1–2 px` vertical morphological interior erosion so subpixel leaf-edge / shadow contamination cannot enter leaf-level mean spectra.
3. **Retain Dataset Quality Gate:** Continue excluding corrupt VNIR `G`-side pots (`09_G–26_G`), handling misplaced files (`VNIR/31_G/32_G*`, `SWIR/18_G/18_D*`), and preserving strict **pot/group-level train-validation-test splits** in downstream `src/datasets/wheat_septoria.py` integration.

---

## Artifacts Generated
- Quantitative evidence table (28 rows): [transformation_evidence.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/transformation_evidence.csv)
- Aggregate metrics JSON: [audit_summary.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/audit_summary.json)
- Audit script: [run_geometric_evidence_audit.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/run_geometric_evidence_audit.py)
- Visualization script: [generate_final_audit_figures.py](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/roi_mapping/final_mapping_audit/generate_final_audit_figures.py)
