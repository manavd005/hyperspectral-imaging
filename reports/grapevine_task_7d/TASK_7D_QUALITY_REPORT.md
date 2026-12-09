# Task 7D — Grapevine Hyperspectral Data Quality Assessment Report

**Dataset DOI:** `10.57745/WW7TY7`  
**Analysis Date (UTC):** `2026-12-08T19:33:42Z`  
**Scope:** Data quality & exploratory inspection only (`8` officially downloaded cubes in `datasets/grapevine_poc/`, loaded sequentially via `verify_and_load_grapevine_reflectance_cube(..., use_memmap=False)`). Zero normalization, clipping, smoothing, interpolation, ML training, or statistical hypothesis testing performed.

---

## 1. Reproducibility & Artifacts Generated

- **Inspection Module:** [grapevine_quality.py](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/src/datasets/grapevine_quality.py)
- **CLI Runner:** [assess_grapevine_quality.py](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/scripts/assess_grapevine_quality.py)
- **Unit Tests:** [test_grapevine_quality.py](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/tests/test_grapevine_quality.py)
- **Generated Data Tables & Metadata:**
  - [cube_quality_summary.csv](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/cube_quality_summary.csv)
  - [per_band_statistics.csv](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/per_band_statistics.csv) (`1,632` rows = `8 × 204` bands)
  - [gt_one_band_details.csv](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/gt_one_band_details.csv)
  - [per_sample_index_statistics.csv](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/per_sample_index_statistics.csv) (`48` rows = `8 × 6` indices)
  - [analysis_metadata.json](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/analysis_metadata.json)

---

## 2. Dataset Integrity & Pre-Analysis Cube Verification (`8/8` Verified)

Every cube passed mandatory `VERIFIED_OFFICIAL_MD5` authentication (`213,909,504` B binary + `2,007` B header), shape `(512, 512, 204)` (`53,477,376` elements/cube), `float32` (`<f4`), `BIL` interleave, `"SPECIM IQ"` sensor ID, exact `204`-band non-uniform wavelength grid `[397.32, 1003.58] nm`, `radiometric_status = "Reflectance"`, and `read_only = True` (`flags.writeable == False`):

| Sample (`imageID`) | Variety | Plot Location | Supplied Biological Label | Finite / NaN / Inf | Min Reflectance | Median | Mean | Max Reflectance | Exact Zero % | Values > 1.0 (%) | Dualex (`Chl`/`Flav`/`NBI`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2020-09-10_003` (`Fdga1`) | `Gamay` | `Couffouleux` | `flavescence dorée` | `53,477,376` / `0` / `0` | `0.0048` | `0.1281` | `0.2111` | `1.1800` | `0.00%` | `0.6622%` (`354,113`) | `13.059` / `3.736` / `3.50` |
| `2020-09-10_013` (`Okga1`) | `Gamay` | `Couffouleux` | `healthy` | `53,477,376` / `0` / `0` | `0.0054` | `0.1285` | `0.1906` | `1.1231` | `0.00%` | `0.5546%` (`296,608`) | `32.476` / `3.079` / `10.55` |
| `2020-09-10_018` (`Noga1`) | `Gamay` | `Couffouleux` | `water stress` | `53,477,376` / `0` / `0` | `0.0044` | `0.1254` | `0.1936` | `1.0893` | `0.00%` | `0.4910%` (`262,560`) | `18.601` / `3.532` / `5.27` |
| `2020-09-10_028` (`Fdfe1`) | `Fer` | `Couffouleux` | `flavescence dorée` | `53,477,376` / `0` / `0` | `0.0046` | `0.1227` | `0.1652` | `1.0877` | `0.00%` | `0.5267%` (`281,672`) | `19.318` / `3.782` / `5.11` |
| `2020-09-10_038` (`Okfe1`) | `Fer` | `Couffouleux` | `healthy` | `53,477,376` / `0` / `0` | `0.0050` | `0.1251` | `0.1722` | `1.0984` | `0.00%` | `0.5889%` (`314,920`) | `34.279` / `3.349` / `10.23` |
| `2020-09-10_043` (`Nofe1`) | `Fer` | `Couffouleux` | `water stress` | `53,477,376` / `0` / `0` | `0.0048` | `0.1234` | `0.1635` | `1.0857` | `0.00%` | `0.5178%` (`276,915`) | `15.841` / `3.905` / `4.06` |
| `2020-09-10_075` (`Fdga11`) | `Gamay` | `Rabastens` | `flavescence dorée` | `53,477,376` / `0` / `0` | `0.0032` | `0.1259` | `0.1711` | `1.2069` | `0.00%` | `0.6337%` (`338,891`) | `14.129` / `3.685` / `3.83` |
| `2020-09-10_084` (`Okga6`) | `Gamay` | `Rabastens` | `healthy` | `53,477,376` / `0` / `0` | `0.0053` | `0.1272` | `0.1778` | `1.2059` | `0.00%` | `0.3998%` (`213,813`) | `32.440` / `3.644` / `8.90` |

- **Zero anomalies across all 8 cubes for:** `NaN` (`0`), `±Inf` (`0`), negative reflectance (`0`), and exact zero values (`0`).
- `assess_cube_quality()` reports `is_analysis_ready = True`, `error_count = 0`, `warning_count = 1` (`SUSPICIOUSLY_NOISY_BANDS` on spectral edges) for every cube.

---

## 3. Per-Band Spectral Quality & Flagged Edge Regions (Review Only; No Auto-Removal)

- **Highest spatial/scene variance bands (`mean_std` across 8 cubes):** NIR edge bands `978.88–1000.49 nm` (`bands 195–202`, `mean std ≈ 0.2233–0.2261`), driven both by strong vegetation-vs-background NIR contrast and end-of-detector noise.
- **Lowest spatial variance bands (`mean_std` across 8 cubes):** Blue/violet bands `397.32–417.52 nm` (`bands 0–7`, `mean std ≈ 0.0832–0.0842`), where leaf and dark tray reflectance are both low (`~0.09–0.15`).
- **Highest estimated spatial noise (`noise_score`):**
  - Upper NIR boundary (`bands 196–203`, `981.96–1003.58 nm`): `mean noise_score` rises monotonically from `0.0120` to `0.0178`, accompanied by an abrupt downward roll-off in mean reflectance at band `203` (`1003.58 nm`: `mean = 0.2981` vs `0.3247` at `1000.49 nm`).
  - Lower UV/blue boundary (`bands 0–2`, `397.32–403.09 nm`): slight upward mean reflectance hook (`0.1504` at `397.32 nm` vs `0.1280` at `403.09 nm`) with elevated `noise_score = 0.0109` at band `0`.
- **Recommendation for Review (Not Removed Here):** Mark bands `< 406 nm` (`bands 0–2`) and `>= 985 nm` (`bands 197–203`) as suspected low-SNR sensor-edge regions for downstream review, especially before derivative/spectral-shape calculations.

---

## 4. Investigation of Reflectance Values Above `1.0`

Every cube contains `0.400%–0.662%` total elements `> 1.0` across all `204` bands, driven by **two distinct physical scene features** revealed directly by spatial heatmaps ([06](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/06_spatial_mean_reflectance_heatmaps.png), [07](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/07_spatial_gt_one_fraction_heatmaps.png), [04](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/04_per_band_gt_one_fraction.png)):

1. **In-Scene White Calibration Puck (All 8 Cubes):**
   - Every image contains an in-scene circular white Spectralon reference puck positioned on the left (`rows ~206–266`, `cols ~36–125`, `~1,850–1,950` pixels).
   - In `Nofe1`, **`100%`** of pixels with `R > 1.0` belong to a **single contiguous 4-connected component** (`1,939` pixels, `0` isolated single pixels, bounding box `[206, 72, 261, 115]`). Similarly in `Noga1`, `Fdfe1`, `Okfe1`, `Okga1`, `> 1.0` pixels are overwhelmingly concentrated on this reference puck (`max ≈ 1.04–1.05` across VIS bands `578–694 nm`).
2. **Localized NIR Specular Reflection on Curled/Glossy Leaf Surfaces (`Fdga1`, `Fdga11`, `Okga6`):**
   - In `Fdga1` (`6,485` pixels `2.47%`), `Fdga11` (`9,767` pixels `3.73%`), and `Okga6` (`4,937` pixels `1.88%`), `> 1.0` fractions surge sharply above `740 nm`, peaking near `994.31–1000.49 nm`:
     - `Fdga11`: band `202` (`1000.49 nm`) = `3.284%` pixels `> 1.0`, `p99 = 1.0678`, `max = 1.2069` (folded/rolled leaf ridges).
     - `Fdga1`: band `200` (`994.31 nm`) = `1.892%`, `p99 = 1.0411`, `max = 1.1781` (upper blade specular sheen).
     - `Okga6`: band `200` (`994.31 nm`) = `1.225%`, `p99 = 1.0137`, `max = 1.2055`.

**Hypotheses (Clearly Separated from Observed Measurements):**
- **Puck values slightly above `1.0`:** Likely reflect small spatial illumination gradients across the tray (`Arrilite 750 Plus ±50°`) or reflectance-factor difference relative to the simultaneous `WHITEREF` calibration strip; **not** raw detector saturation (`uint16` detector saturation was not reached, since VIS/NIR curves remain smooth).
- **Curled-leaf NIR `1.01–1.21` patches:** Likely caused by anisotropic BRDF / specular glare on tilted/curved glossy adaxial leaf surfaces coupled with end-of-band NIR detector noise near `1000 nm`. These values are physically real BRDF/calibration overshoot and were **not** clipped.

---

## 5. Spatial Quality Findings

- **Scene Composition (`512 × 512`):** The detached grapevine leaf covers only **~12–30%** of image pixels across the 8 scenes. Roughly **70–85%** of pixels are the dark background tray (`mean ≈ 0.12`, causing global `p25–p75` across unmasked cubes like `Fdfe1`, `Okfe1`, `Nofe1`, `Okga1`, `Fdga11`, `Okga6` to stay near `0.08–0.19`), plus a cast leaf shadow and the `~0.7%` circular white reference puck (`mean ≈ 1.04–1.05`).
- **Dead/Zero Pixels:** `0` dead (`all-zero` or `mean < 0.01`) pixels in any cube (`pixel_mean_min` ranges `0.0143–0.0192`).
- **Border vs. Interior Contrast:** Outer `16 px` border has consistently clean uniform background reflectance (`0.1219–0.1250`), well below interior means (`0.1692–0.2233`), confirming clean tray centering and zero edge frame clipping of the leaves.
- **Implication:** Unmasked whole-image summaries heavily mix background tray + white puck + leaf; future Task 7E exploratory analysis must apply documented canopy segmentation **and** explicitly mask out the circular white reference puck (`R ≈ 1.0`).

---

## 6. Generated Visualizations (`reports/grapevine_task_7d/figures/`)

1. [01_mean_spectra_all_samples.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/01_mean_spectra_all_samples.png) — Mean spectrum vs. actual wavelength
2. [02_median_spectra_all_samples.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/02_median_spectra_all_samples.png) — Median spectrum vs. actual wavelength
3. [03_mean_iqr_spectra_grid.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/03_mean_iqr_spectra_grid.png) — Per-cube Mean ± 25th–75th percentile band
4. [04_per_band_gt_one_fraction.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/04_per_band_gt_one_fraction.png) — Per-band % `> 1.0`
5. [05_per_band_zero_fraction.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/05_per_band_zero_fraction.png) — Per-band % exact zero (`0.00%` everywhere)
6. [06_spatial_mean_reflectance_heatmaps.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/06_spatial_mean_reflectance_heatmaps.png) — Spatial pixel mean maps
7. [07_spatial_gt_one_fraction_heatmaps.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/07_spatial_gt_one_fraction_heatmaps.png) — Spatial fraction `> 1.0` maps
8. [08_spatial_zero_fraction_heatmaps.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/08_spatial_zero_fraction_heatmaps.png) — Spatial zero-band maps
9. [09_spatial_spectral_std_heatmaps.png](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/reports/grapevine_task_7d/figures/09_spatial_spectral_std_heatmaps.png) — Spatial spectral std maps

---

## 7. Vegetation-Index Feasibility & Full-Scene Descriptive Statistics

Computed via `calculate_index_suite(..., tolerance_nm=20.0)` ([indices.py](file:///C:/Users/MIlav/Desktop/hyperspectral-imaging-git/src/vegetation/indices.py)) over all finite pixels (`100.0%` valid across available indices):

| Index | Formula | Selected Band(s) & `λ` (`Δ nm`) | Status (`±20.0 nm` Suite Tol.) | Unmasked Whole-Image Median Range Across 8 Cubes |
| :--- | :--- | :--- | :---: | :--- |
| `NDVI` | `(NIR - RED) / (NIR + RED)` | `91` (`663.81`, `1.19`), `136` (`798.77`, `1.23`) | `Available` | `0.2929` (`Okfe1`) – `0.3270` (`Noga1`) |
| `NDRE` | `(NIR - RED_EDGE) / (NIR + RED_EDGE)` | `105` (`705.57`, `0.57`), `136` (`798.77`, `1.23`) | `Available` | `0.2185` (`Fdga1`) – `0.2500` (`Okga1`) |
| `GNDVI` | `(NIR - GREEN) / (NIR + GREEN)` | `52` (`548.55`, `1.45`), `136` (`798.77`, `1.23`) | `Available` | `0.3273` (`Okfe1`) – `0.3553` (`Noga1`) |
| `SAVI` | `((NIR - RED) / (NIR + RED + 0.5)) * 1.5` | `91` (`663.81`, `1.19`), `136` (`798.77`, `1.23`) | `Available` | `0.1426` (`Okfe1`) – `0.1498` (`Fdga1`) |
| `PRI` | `(R531 - R570) / (R531 + R570)` | `46` (`530.96`, `0.04`), `59` (`569.12`, `0.88`) | `Available` | `-0.0030` (`Noga1`) – `0.0086` (`Okga6`) |
| `NDWI` | Gao (1996) `(NIR - SWIR) / (NIR + SWIR)` | `136` (`798.77`, `1.23`), `203` (`1003.58`, **`236.42` > tol.**) | **`Unavailable`** | `0.0%` valid (`1240 nm` absent; not substituted) |

---

## 8. Cross-Sample Descriptive Comparison & Scientific Limitations

- Because unmasked `512 × 512` frames are `~70–85%` dark background plate (`NDVI ≈ 0.25–0.32`), full-scene medians track leaf area more strongly than pigment chemistry (`p95` NDVI reaches `0.77–0.86` over leaf canopy pixels). Visually in `01_mean_spectra_all_samples.png`, healthy samples (`Okga1`, `Okfe1`, `Okga6`) exhibit a visible `~550 nm` green peak while symptomatic `Gamay` (`Fdga1`, `Noga1`) rises near `~635 nm`—strictly descriptive observations without statistical significance testing, disease diagnosis, or pixel-level label attribution.
- **Confounded POC Design:** `n = 1` cube per `(plot_location, variety, symptom)` stratum, no `water stress` or `Fer` samples at `Rabastens`, no `vine_plant_id`, no pixel lesion masks, and folded morphology in `Fdga11`. Cannot support disease classification or cultivar/site generalization.

---

## 9. Readiness Decision for Next Stage (Task 7E Exploratory Leaf-Level Spectral Analysis)

> **Decision: `CONDITIONAL GO` for Descriptive Leaf-Level Spectral Analysis (Task 7E)**
>
> - **Quality verdict:** Zero corrupted/missing frames, `0` `NaN`/`Inf`/zero/negative elements, clean `0.004–1.207` calibrated Specim IQ `float32` reflectance, `8/8` `VERIFIED_OFFICIAL_MD5` passes.
> - **Two mandatory guardrails before computing leaf-level descriptive statistics in Task 7E:**
>   1. Segment out both the `~70–85%` background tray **and** the bright circular in-scene white reference puck (`cols < ~140`, `R ≈ 1.0`, high visible brightness + low NDVI) so puck calibration pixels never contaminate canopy spectra.
>   2. Flag edge bands `< 406 nm` (`bands 0–2`) and `>= 985 nm` (`bands 197–203`) as low-SNR sensor boundaries in sensitivity notes, and note localized BRDF glare (`R > 1.0`) on curled leaves (`Fdga11`, `Fdga1`).
> - **Supervised ML / Disease Classification:** Remains strictly **`NO-GO`** on this `8`-cube sample.
