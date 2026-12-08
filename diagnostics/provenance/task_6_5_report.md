# Task 6.5 — Original Dataset Provenance, Calibration Documentation and Experimental Protocol Investigation

**Objective:** Trace authoritative provenance in the original *Data in Brief* article (**PMC11919375**, DOI [`10.1016/j.dib.2025.111404`](https://doi.org/10.1016/j.dib.2025.111404)), the **Recherche Data Gouv / Data INRAE** repository (DOI [`10.57745/WVP0FJ`](https://doi.org/10.57745/WVP0FJ)), HySpex/ENVI binary metadata, and local files to determine what is resolved versus missing across coordinate mapping, radiometric calibration, physical leaf tracking, and disease ground truth.

**Strict Guardrails Preserved:** Zero new downloads or extractions, zero edits to original dataset files, zero promotion of `PARTIALLY_VERIFIED` mappings to `VERIFIED`, zero invented calibration curves, zero labelled pixel exports, and no ML/HybridSN training.

---

## 1. Authoritative Sources Investigated

1. **Primary Data Paper:** Latchoumane, L., Ecarnot, M., Bendoula, R., Roger, J.-M., Mas-Garcia, S., Villesseche, H., Tavernier, F., Ryckewaert, M., Gorretta, N., Roumet, P., & Ballini, E. (2025). *Early detection of Zymoseptoria tritici infection on wheat leaves using hyperspectral imaging data*. **Data in Brief**, Vol. 59, Article `111404`.  
   - DOI: [`10.1016/j.dib.2025.111404`](https://doi.org/10.1016/j.dib.2025.111404) | PubMed Central: [`PMC11919375`](https://pmc.ncbi.nlm.nih.gov/articles/PMC11919375/) | HAL Archive: [`hal-04959064`](https://hal.science/hal-04959064)
2. **Official Dataset Repository:** **Entrepôt Recherche Data Gouv / Data INRAE**, *"Early detection of septoria infection on wheat leaves using hyperspectral imaging data"*.  
   - DOI: [`10.57745/WVP0FJ`](https://doi.org/10.57745/WVP0FJ) | URL: [`https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ`](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ) | License: Etalab Open License 2.0
3. **Local Metadata & Raw Headers:** `dataverse_files/MANIFEST.TXT`, `Data_description.csv`, `VNIR_data.csv`, `SWIR_data.csv`, [dataverse_metadata_raw.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/acquisition/dataverse_metadata_raw.json), ENVI `.hdr` & `.hyspex` binary headers across `20210311VNIR` and `20210311/20/24/30SWIR`.

---

## 2. Coordinate Transformation Provenance ([coordinate_provenance.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/provenance/coordinate_provenance.csv))

### Documented Facts
- **Cropping Performed in MATLAB R2021a (`PMC11919375`, Experimental Design / Data Processing):**
  > *"Images were reframed in order to focus on the inoculated area only, resulting in images of dimension **1370×781 pixels** and **420×306 pixels** for VNIR and SWIR images respectively."*  
  All HSI cropping, pixel extraction, and multivariate analysis were carried out in **MATLAB® R2021a**.
- **CSV Coordinate Convention (`PMC11919375`, Data Description):** Leaf pixel positions extracted from the reframed rasters were saved to individual `_leaf*.csv` tables where column 1 (`col0`) is the vertical pixel coordinate and column 2 (`col1`) is the horizontal pixel coordinate (**1-based** under MATLAB indexing, confirming `cube_row = col0 - 1`).
- **Why Both Previews & Spatial Widths Differ (`PMC11919375` + Local Verification):**
  - The inoculated zone was an **8 cm brushed region** bounded by **explicitly drawn ink marks** (`final_mapping_audit.md` detected ink fiducials at left/right edges). Using the paper's working-distance pixel pitch at `21.5 cm` (`93.4 µm` VNIR, `217 µm` SWIR), `781 px` VNIR (`~7.3 cm`) and `307 px` SWIR (`~6.7 cm`) cleanly represent that cropped inoculation window.
  - **Exact `.jpg` Preview Provenance Verified Locally:** `PMC11919375` states VNIR RGB previews used **446 nm (B), 535 nm (G), 627 nm (R)** (matches `transpose(1,0,2)` at `r = 0.9696`), whereas SWIR monochrome previews used **994 nm** — which matches **`np.rot90(band[idx=5, 994.185 nm], k=1)` at `r = 0.99934`**! That 90° rotation directly flips the horizontal SWIR `sample` axis (`320 - col1 + dc`).
  - **2021-04-01 (`20 dpi`) VNIR Archive Anomaly Explained:** `PMC11919375` Data Description notes that final-date VNIR captures had resolution **`2740 × 2048`** instead of `1370 × 1024`, explaining the `61.8 GB` split `20210401_part1/part2.zip` observed in Task 6.3A.

### Documented Gaps & Discrepancies (Why `PARTIALLY_VERIFIED` Must Remain)
- **306 vs 307 Discrepancy:** `PMC11919375` reports `420 × 306` px for SWIR, yet every SWIR `_leaf*.csv` on disk spans `col1 ∈ [1..307]` (**`307` columns**), likely reflecting 1-based inclusive MATLAB slicing (`x1 : x1 + 306`).
- **Missing MATLAB Cropping Script & Anchor Offsets (`dc`):** Neither `10.57745/WVP0FJ` nor `PMC11919375` provides the MATLAB `.m` scripts or per-image crop start columns (`dc ~ 95..120` VNIR; `dc ∈ [-13, 0]` SWIR). Therefore, existing mappings remain strictly **`PARTIALLY_VERIFIED`**.

---

## 3. Radiometric Calibration Provenance ([calibration_provenance.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/provenance/calibration_provenance.csv))

| Parameter / Artifact | Authoritative Evidence & Meaning |
| :--- | :--- |
| **Dark Current $I_d(\lambda)$ & `Number of background = 200`** | **Documented in `PMC11919375`:** *"The raw hyperspectral `.hyspex` files directly contain data with the corrected intensity of the dark current applied."* Consistent with `.hdr` `Number of background = 200` averaged by HySpex shutter frames at capture. No separate dark cubes exist locally. |
| **`CalibAvailable = 1` & `mct320x256.ccf` / `.set`** | HySpex ENVI header metadata indicating internal detector array calibration files (`mct320x256.ccf` bad-pixel/array config + lens profile `SWIR_320me_SN3518_30cm_1x_2016-10-14T145358.set`) embedded inside the `1,974,272 B` binary header. **Does NOT mean `.hyspex` values are radiance or reflectance** — exported cubes remain `uint16` dark-subtracted Raw DN. |
| **Exposure Settings Across Dates** | Identical across all `263` SWIR `.hdr` headers (`Integration time = 12000`, `Frameperiod = 17400`, `NumberOfAvg = 5`, `Aperture = 0.010000`). Rules out exposure changes as the cause of Task 6.4's `~2.5%` inter-date Raw DN drift. |
| **In-Scene `Spectralon SRS99` $I_0(\lambda)$** | **Documented in `PMC11919375`:** Samples lay on black support material beside a certified **Spectralon® SRS99** target imaged in every capture for line-by-line normalization $R(\lambda) = \frac{I(\lambda) - I_d(\lambda)}{I_0(\lambda) - I_d(\lambda)}$. Corroborates the uniform top bright strip (`rows 0..~61`) found in all `261` clean SWIR cubes. |
| **Missing Reflectance Curves, Scripts & `65535` Flags** | `10.57745/WVP0FJ` ships dark-subtracted Raw DN `.hyspex` files rather than $R(\lambda)$ cubes, and omits the SRS99 reflectance certificate $R_{\text{panel}}(\lambda)$, documented panel ROI bounds, MATLAB conversion code, and documentation for `~0.011%` `65535` detector flags (vs `.hdr` `data ignore value = 16383`). |

---

## 4. Experimental Protocol & Physical Leaf Tracking ([experimental_protocol_findings.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/provenance/experimental_protocol_findings.csv))

- **Pot, Side (`G`/`D`), and Plant Architecture (`PMC11919375`):** `48` pots (`10×10×10 cm`; `24` `EPO_67`, `24` `EPO_68`; `12` Infected vs `12` Non-infected per genotype), each housing **six plants arranged as two opposing groups of three** (`G` = *gauche*/left, `D` = *droit*/right). Measurements imaged the **first ligulated leaf** of each of the 3 plants (`L1`, `L2`, `L3`) non-destructively.
- **Why Pot/Group Counts Decline Over Time (`96 → 72 → 60 → 36`):** `PMC11919375` explicitly documents **destructive leaf sampling at `4, 7, 10, 14, and 17 dpi`** for biomolecular/pathological confirmation of *Z. tritici* infection (explaining why `Pots 01..12` stop after `7 dpi` and `D`-sides drop sequentially before `18 dpi`).
- **Physical Leaf Tracking Gap (`L1/L2/L3`):** Neither `PMC11919375` nor `Data_description.csv` documents permanent individual leaf tags across dates. Given Task 6.4's `35.3 px` median tray shift, `17` non-monotonic scans, `POT21_G` `L1/L2` rank swap, and `POT33_G_L2` omission/reappearance, **physical leaf identity across dates remains unverified**.
- **Documented `-1 dpi` Metadata Error (`Pot 13`, `Pot 25`):** Retained untouched (not silently corrected): `SWIR_data.csv` reverses `G` and `D` leaf counts at `-1 dpi` for Pot 13 (`G=1, D=2`) and Pot 25 (`G=3, D=2`) relative to both `VNIR_data.csv` and actual `_leaf*.csv` files in `20210311SWIR/` (`13_G=2, 13_D=1`; `25_G=2, 25_D=3`), with matching discrepancies at `4`/`7 dpi` on Pots 13 and 20.
- **Model Naming & Pixel Pitch Discrepancy (`PMC11919375` vs `.hdr`):** `PMC11919375` summary tables mention HySpex `VNIR-1800` / `SWIR-384` and `93.4/87.6 µm` (VNIR) / `217 µm` (SWIR) pixel pitch at `21.5 cm` lens-to-leaf distance, whereas all local `.hdr` / `.hyspex` headers record `VNIR_1024_SN00601` (`1024` samples, `.set` default `280 µm`) and `SWIR_320me_SN3518` (`320` samples, `.set` default `750 µm`).

---

## 5. Disease Ground-Truth Provenance

- **What Exists:** Pot-side **inoculation treatment assignment** (*Z. tritici* P1a `10^6 spores/mL` vs water/Tween 20 control; 3-day plastic-bag humidity incubation), static **visual `Confidence level`** (`1` = high, `2` = low) in `Data_description.csv`, and paper-level observations in `PMC11919375` noting **visual necrosis starting around `7 dpi`** followed by pycnidia (illustrated in paper Figures 4–5) plus destructive biomolecular confirmation on `4, 7, 10, 14, 17 dpi`.
- **Why `Confidence level` Covers Controls Too:** `PMC11919375` **Limitations** explicitly states that growth-chamber lighting accelerated **early leaf senescence**, which overlapped and could be **confused with Septoria leaf blotch (Lb) symptoms**, prompting the binary confidence rating (`1`/`2`).
- **What Is Missing:** **Zero per-date, per-leaf symptom onset dates, severity scores (% necrotic area, pycnidia counts), qPCR validation tables, or pixel-level lesion masks** are distributed in `10.57745/WVP0FJ`. Static `Infected` labels must not be equated with confirmed symptomatic tissue on every post-inoculation date.

---

## 6. Missing Source Material Inventory & Readiness Update

- See [missing_evidence.csv](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/provenance/missing_evidence.csv) (`10` categorized items) and [author_questions.md](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/provenance/author_questions.md) (`11` technical questions across crop offsets, leaf tags, calibration, severity ground truth, and `G/D` table swaps — **not sent**).
- **Updated Readiness Assessment (`A–G`):** Because MATLAB cropping offsets (`dc`), physical leaf-tag protocols, `SRS99` reflectance curves, and dated symptom/severity tables are absent from both `10.57745/WVP0FJ` and `PMC11919375`, **all seven readiness categories retain their strict Task 6.4 verdicts** (`A: CONDITIONALLY READY` at pot/pot-side level; `E: CONDITIONALLY READY` for acquisition-level Raw DN QC; `B, C, D, F, G: NOT READY`; overall decision remains **`NO-GO`** for supervised leaf/pixel ML).
- Detailed summary JSON: [audit_summary.json](file:///Users/mac/Desktop/Hyperspectral%20imaging/diagnostics/provenance/audit_summary.json).
