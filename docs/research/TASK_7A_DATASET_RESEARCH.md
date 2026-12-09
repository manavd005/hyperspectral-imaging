# Task 7A — Alternative Agricultural Hyperspectral Dataset Research & Audit

**Date:** 2026-12-08  
**Project:** HyperCrop Health Intelligence (`hyperspectral-imaging`)  
**Checkpoint Audited Against:** `ac70059c9e987e2879a620409c1274b70fb5ae8e` (`main`)  
**Scope:** Strictly read-only metadata, documentation, and peer-reviewed paper audit (zero dataset archives downloaded; zero source/code modifications).

---

## 1. Executive Summary

Because the current Wheat Septoria dataset (`doi:10.57745/WVP0FJ`) remains **`NO-GO`** for supervised disease ML (missing MATLAB crop offsets, `0/276` verified cross-date physical leaf IDs, uncalibrated Raw DN cubes with `~2.5%` white-reference drift, and zero per-date severity or pixel lesion labels), **9 agricultural hyperspectral datasets** were audited (all **7** initial candidates plus **2** additional Zenodo candidates discovered during search, alongside Eschikon as a multispectral reference anchor).

### Key Findings

1. **Four initial candidates fail hard suitability gates immediately:**
   - **Tomato Alternaria (`10.71782/data/modvmz`)** and **Tomato Botrytis (`10.71782/data/mpctzc`)** are **example-only public deposits**: although `metadata.tab` lists `1,000` and `904` acquisitions respectively, each `readme.md` explicitly states that **only 3 example cubes** are uploaded publicly and the full dataset is *"available upon request"*; additionally, `metadata.tab` contains zero severity scores or pixel masks.
   - **Apple Scab (`10.1016/j.dib.2017.12.043`)** used **only 2 apple seedlings total** (`1` inoculated, `1` control) and its *Data in Brief* / PMC record (`PMC5752091`) contains **no downloadable hyperspectral data repository link**.
   - **Poplar Anthracnose & Black Spot (`10.17632/vtvzfj4dr3.1`)** returns **`404 Not Found`** on both Mendeley Data and DataCite APIs, and the associated *Forests* (2024) paper (`10.3390/f15081309`) confirms the data is **point-spectroscopy only** (ASD FieldSpec 3, `2,151` bands, not imaging cubes) and **not publicly available** (*"available from the corresponding author on reasonable request"*).

2. **Two candidates are valid datasets but off-domain or non-spatial:**
   - **Cabbage & Eggplant Nitrogen (`10.17632/cww6zkdcmb.1`)** provides genuine calibrated ENVI cubes (`2.97 GB` `.rar`), **but measures N fertilization treatments (`Low/Med/High`) rather than crop disease**, consists of a single combined field-scene acquisition with high spatial leakage risk, and documents **persistent solar glint**.
   - **Potato Water-Deficit & Nematode Stress (`10.5281/zenodo.14267877`)** has exemplary pot-level ground truth (`70` pots, cyst counts, `Rf`, photosynthesis), **but distributes only `877 KB` of 1D plant-averaged CSV spectra (`210` rows) and zero spatial hyperspectral cubes**.

3. **Three genuine spatial hyperspectral cube datasets emerge as viable candidates:**
   - **#1 — Grapevine Hyperspectral Leaf Dataset (`10.57745/WW7TY7`) — Score: `83 / 100` (Best Overall & Best for Small POC):** `204` individually downloadable Specim IQ ENVI `float32` `BIL` reflectance cubes (`512 × 512 × 204`, `397.32–1003.58 nm`), Labsphere `SRS-40-010` calibrated under controlled halogen lighting, `12` biotic/abiotic symptom classes + Dualex Chl/Flav/NBI, `CC BY 4.0`. Main caveats: leaf/image-level labels only (no pixel lesion masks) and missing `vine_plant_id` column.
   - **#2 — Apple Fire Blight Hyperspectral Dataset (`10.57745/R6AMN3`) — Score: `76 / 100`:** Genuine Specim IQ ENVI `.hdr`/`.dat` cubes (`512 × 512 × 204`) with **pixel-level symptomatic `[row, col]` CSV coordinates**, water-stress control group, orchard field subset, and a `1.11 GB` `Simplified Data Sample.zip`. Main caveats: small biological plant counts (`45` plants total, only `3` inoculated in July 2022) with repeated daily scans requiring strict plant-level grouping, and `52.00 GB` total packaged in 4 large zips.
   - **#3 — UAV Potato Virus Y (PVY) Detection (`10.5281/zenodo.15417759` / `15420135`) — Score: `72 / 100`:** Field UAV Resonon Pika L cubes (`2000 × 900 × 224/281` bands, `400–1000 nm`) with ELISA/RT-PCR validated field design and CVAT pixel-level polygon/RLE masks (`CC BY 4.0`). Main caveats: packaged as two monolithic `27.2 GB` zips (`54.4 GB` total) with **no small sample files** and outdoor illumination variability.

---

## 2. Dataset Comparison & Modality Classification Tables

### 2.1 Overall Candidate Comparison

| # | Dataset & DOI | Crop & Target Condition | Modality & Format | Sensor & Spectral Range | Public Cubes / Spectra | Calibration Status | Annotations & Granularity | Public Access & Size | Score |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :-: |
| **5** | **Grapevine Leaf (`10.57745/WW7TY7`)** | Grapevine (`7` varieties): *Flavescence dorée*, wood diseases, leafhoppers, water stress, healthy (`12` classes) | Genuine HSI cubes (ENVI `.hdr` + `.dat` `BIL` `float32` + `.raw`) | Specim IQ (`397.32–1003.58 nm`, `204` bands, `512×512`) | `204` reflectance + `204` raw cubes (`2,889` files) | **Calibrated reflectance** (`SRS-40-010` + dark ref, lab halogen) | Expert phytopathology leaf-level labels + Dualex Chl/Flav/NBI; **no pixel masks** | Public, file-by-file (`66.50 GB` total; `~214 MB`/cube), `CC BY 4.0` | **83** |
| **1** | **Apple Fire Blight (`10.57745/R6AMN3`)** | Apple: *Erwinia amylovora*, water stress, healthy (lab + orchard) | Genuine HSI cubes (ENVI `.hdr` + `.dat` + `.png` + `.csv`) | Specim IQ (`397–966 nm`, `204` bands, `512×512`) | `~320+` cubes across `45` plants (exact count inside zips `UNKNOWN`) | **Camera reflectance** (`SRS50` Spectralon; lab halogen / outdoor orchard) | Inoculation/visual status + **pixel-level `[row, col]` CSV coordinates** (partial gaps) | Public, `4` zips (`52.00 GB` total; `1.11 GB` sample zip), `Etalab 2.0` | **76** |
| **8** | **UAV Potato PVY (`10.5281/zenodo.15417759` / `15420135`)** | Potato: Potato Virus Y (susceptible, infected, healthy, resistant) | Genuine HSI cubes (ENVI `.hdr` + raw/normalized + CVAT XML) | Resonon Pika L (`400–1000 nm`, `281` raw / `224` clean bands, `2000×900`) | `≥31–43` UAV flight cubes (exact count inside zip `UNKNOWN`) | Downwelling irradiance sensor + normalized archive | ELISA/RT-PCR validated plot design + **pixel polygon/RLE masks** | Public, `2` monolithic zips (`54.40 GB`; **no sample**), `CC BY 4.0` | **72** |
| **7** | **Cabbage & Eggplant N (`10.17632/cww6zkdcmb.1`)** | Cabbage & Eggplant: **Nitrogen fertilizer levels** (`Low/Med/High`) — non-disease | Genuine HSI cubes (ENVI `.hdr` radiance + reflectance + GT) | Headwall A-Series (`400–1000 nm`, `~3 nm`, terrestrial push-broom) | `1` combined scene (`3` files inside `.rar`; `2` crop subsets separate) | Radiance + `BaSO4` reflectance + SavGol (**solar glint noted**) | **Plot/subplot-level** N-treatment raster (`1..6`); no disease | Public `.rar` (`2.97 GB`; **no sample**), `CC BY 4.0` | **58** |
| **9** | **Potato Drought & Nematode (`10.5281/zenodo.14267877`)** | Potato: *G. pallida* / *G. rostochiensis* + drought stress | **Spectral-only CSV** (`signatures_vnir.csv`, `signatures_swir.csv`) | HySpex `VNIR-1600` (`400–988 nm`, `160` b) + `SWIR-384` (`950–2500 nm`, `288` b) | `0` public cubes; `210` plant-averaged spectra (`70` pots × `3` dates) | Calibrated reflectance (`20%` SphereOptics panel, `428` clean bands) | **Pot-level** treatment + cyst counts + `Rf` + LI-6400XT physiology | Public `data.zip` (`877 KB`), `CC BY 4.0` | **58** |
| **2** | **Tomato Alternaria (`10.71782/data/modvmz`)** | Tomato (`Encore`): *Alternaria protenta* vs. control | **Example-only cubes** (`3` `.npz` `float16` + `3` raw `.zip`) + `metadata.tab` | Specim IQ (`512×512×204`, natural greenhouse sunlight) | **`3` public cubes** (`1,000` rows in `metadata.tab`; `997` private) | In-frame white ref; `float16` `.npz` | `metadata.tab` has **only IDs/date/weather** (no severity or masks) | Partial (`636 MB` sample); full data **on request**, `CC BY 4.0` | **47** |
| **3** | **Tomato Botrytis (`10.71782/data/mpctzc`)** | Tomato (`Encore F1`): *Botrytis cinerea* / *pseudocinerea* vs. control | **Example-only cubes** (`3` `.npz` `float16` + `3` raw `.zip`) + `metadata.tab` | Specim IQ (`512×512×204`, natural greenhouse sunlight) | **`3` public cubes** (`904` rows in `metadata.tab`; `901` private) | In-frame white ref; `float16` `.npz` | `metadata.tab` has **only IDs/date/weather** (no severity or masks) | Partial (`605 MB` sample); full data **on request**, `CC BY 4.0` | **47** |
| **4** | **Apple Scab (`10.1016/j.dib.2017.12.043`)** | Apple (`Golden Delicious`): *Venturia inaequalis* vs. healthy | Described as HySpex cubes in paper; **no downloadable data link** | HySpex `SWIR-320m-e` (`960–2490 nm`, `256` bands, `320` px wide) | **`0` publicly downloadable cubes** (`16` spot means in Fig. 1) | `99%` Spectralon + halogen (paper only; unverified) | **`n = 2` plants total** (`1` infected, `1` control); expert spot check day 11 | **Not publicly downloadable** (`PMC5752091` has PDF only) | **32** |
| **6** | **Poplar Anthracnose (`10.17632/vtvzfj4dr3.1`)** | Poplar: Black spot, early/late anthracnose, healthy | **Spectral-only & Dead DOI** (`404` on Mendeley/DataCite) | ASD FieldSpec 3 (`350–2500 nm`, `2,151` bands, non-imaging) | **`0` public files** (`404`; paper says "on request") | Reflectance (`5` scans/leaf averaged per paper) | `4` classes, `4` leaves/tree (tree count `UNKNOWN`) | **Inaccessible (`404`)**; data restricted by authors | **30** |

### 2.2 Modality & Completeness Classification

| Category | Datasets | Notes |
| :--- | :--- | :--- |
| **Genuine Hyperspectral Image Cubes (Full Public Repository)** | - Grapevine Leaf (`10.57745/WW7TY7`)<br>- Apple Fire Blight (`10.57745/R6AMN3`)<br>- UAV Potato PVY (`10.5281/zenodo.15417759` / `15420135`)<br>- Cabbage & Eggplant N (`10.17632/cww6zkdcmb.1`) | True `(H, W, B)` spatial-spectral cubes publicly downloadable; Apple Scab (`10.1016/j.dib.2017.12.043`) used HSI cubes in its paper but provides no public data files. |
| **Spectral-Only Datasets (No Spatial Cubes)** | - Potato Drought & Nematode (`10.5281/zenodo.14267877`)<br>- Poplar Anthracnose & Black Spot (`10.17632/vtvzfj4dr3.1` / `10.3390/f15081309`) | Zenodo `14267877` averages pixels into 1D CSV vectors; Poplar uses a non-imaging ASD FieldSpec 3 point spectroradiometer (`404` link). |
| **Multispectral / Multimodal Reference (Not HSI Cubes)** | - Eschikon Plant Stress (`10.3929/ethz-c-000788562`, already stubbed in `src/datasets/eschikon.py`) | RGB + IR stereo + discrete multispectral + `.mat` point clouds (included here solely as a non-HSI comparison anchor). |
| **Datasets with Only Sample / Example Cubes Public** | - Tomato Alternaria (`10.71782/data/modvmz` — `3 / 1,000` cubes)<br>- Tomato Botrytis (`10.71782/data/mpctzc` — `3 / 904` cubes) | `readme.md` explicitly states full cubes are withheld due to storage limits and available only upon private request. |

---

## 3. Individual Candidate Audits

### Candidate 1: Apple Fire Blight Hyperspectral Dataset (`10.57745/R6AMN3`)

- **A. Dataset Identity**
  - **Title:** *Visible - Near infrared hyperspectral dataset of healthy and infected apple tree leaves images for the monitoring of apple fire blight*
  - **DOI:** [`10.57745/R6AMN3`](https://doi.org/10.57745/R6AMN3) (Companion *Data in Brief* paper, Oct 2023: [`10.1016/j.dib.2023.109532`](https://doi.org/10.1016/j.dib.2023.109532), `PMC10477057`)
  - **Authors & Institutions:** Belal Gaci, Florent Abdelghafour, Maxime Ryckewaert, Silvia Mas-Garcia, Marine Louargant, Florence Verpont, Yohana Laloum, Aude Moronvalle, Ryad Bendoula, Jean-Michel Roger (**CTIFL & INRAE**, France)
  - **Publication Year:** Dataset `2023-06-22`; Paper `2023-10`
  - **Download Page:** [Recherche Data Gouv (`doi:10.57745/R6AMN3`)](https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/R6AMN3)
  - **License:** `Etalab 2.0` (`https://spdx.org/licenses/etalab-2.0.html`)
- **B. Sensor & Spectral Information**
  - **Sensor:** Specim IQ (Specim Spectral Imaging Ltd., Finland)
  - **Spectral Range & Bands:** `397–966 nm` reported in paper (`400–1000 nm` nominal Specim IQ), `204` bands, `~3 nm` resolution
  - **Spatial Dimensions:** `512 × 512` pixels
  - **Platform:** Laboratory / confined greenhouse (March 2021 at `50 cm`; July 2022 at `25 cm`, two `575 W` halogen lamps at `45°`) + field orchard (May 2022, natural sunlight, black panel)
  - **Wavelength Metadata:** Per-image ENVI `.hdr` file (`UNKNOWN` whether all `.hdr` files carry identical wavelength vectors without extracting zips)
- **C. Data Format & Completeness**
  - **Format:** Per-plant/date folder with `.HDR`, `.DAT` (ENVI cube), `.PNG` (RGB preview), and `.CSV` (two-column `[Y_row, X_col]` coordinates of symptomatic pixels)
  - **Counts:** `45` total plants across 3 campaigns:
    - March 2021 (lab, *Chantecler*): `13` plants (`7` inoculated, `6` control) across days `1–15`
    - July 2022 (in-paper summary mentions "July 2021", section 2.2/3.2 states "July 2022", lab, *Gala*): `17` plants (`3` inoculated—plant 2 has `5` leaves `2.1–2.5`, plant 3 leaf dropped day 14—`6` control, `8` water stress), `153` acquisitions in Table 2 across days `2–23`
    - May 2022 (orchard, *Rosy Glow*): `15` trees (`9` symptomatic, `6` non-symptomatic, single day; `.csv` provided for `8/9` symptomatic)
    - Exact total cube count inside all zips: `UNKNOWN` without inspecting the 4 zips (March/July/May/Sample)
  - **Total Size & Access:** `51.999 GB` across `4` publicly downloadable `.zip` files (`data_July2022.zip` `30.61 GB`, `Data _March2021.zip` `18.67 GB`, `Data_May 2022.zip` `1.61 GB`, `Simplified Data Sample.zip` `1.11 GB`). No registration required.
- **D. Radiometric Quality**
  - Paper states: *"All images were automatically corrected for reflectance by the camera"* using a Spectralon `SRS50` reference panel placed near the scene.
  - **Unknowns:** Exact numeric `data type` / `interleave` inside `.hdr`/`.dat`, whether `DARKREF`/`WHITEREF` raw cubes are included, and whether any bad bands exist at `~400/966 nm` are `UNKNOWN` until `Simplified Data Sample.zip` is inspected.
- **E. Ground Truth & Annotations**
  - **Classes:** Inoculated/symptomatic fire blight (*Erwinia amylovora* `CFBP3472` via knife incision), healthy control, and **non-disease water-stress control** (`8` plants in July 2022).
  - **Annotation Granularity:** Plant/leaf acquisition folder labels **plus pixel-level symptomatic `[Y, X]` `.csv` coordinates** on inoculated/symptomatic acquisitions once symptoms appeared (`day 5–7+`).
  - **Limitations:** Paper notes *"although some plants showed symptoms, it was difficult to locate the symptomatic pixels on the inoculated leaves. Consequently, the position of these pixels is not provided"* (missing `.csv`s on some March 2021 acquisitions and `1/9` May 2022 orchard tree). May 2022 orchard trees relied on visual symptoms without documented PCR confirmation. Pre-symptomatic days (`1–4`/`1–6`) lack pixel lesion masks.
- **F. Experimental Independence & Leakage Risks**
  - **Biological Plants:** `45` independent plants (`13 + 17 + 15`), with `plant_id` subfolders enabling strict **plant-level** splitting!
  - **Leakage Risks:** Severe temporal repetition (`9–15` days per plant) plus multi-leaf scans from a single plant (`2.1–2.5` on July 2022 Plant 2). Random image-level or pixel-level splitting would leak heavily; **strict plant-level grouping is mandatory**, which leaves very few inoculated biological replicates (`n = 3` in July 2022 water-stress comparison!).
- **G. Practical Suitability**
  - **Compatibility:** ENVI `.hdr` + `.dat` matches `src/data/envi_loader.py` design (exact `interleave`/`data type` inside zips to be verified). `1.11 GB` `Simplified Data Sample.zip` enables an immediate low-storage Windows POC before committing to `52 GB`.

---

### Candidate 2: Tomato Alternaria Hyperspectral Dataset (`10.71782/data/modvmz`)

- **A. Dataset Identity:** *Hyperspectral imaging (HS) of tomato leaves inoculated with Alternaria protenta* | DOI: [`10.71782/data/modvmz`](https://doi.org/10.71782/data/modvmz) | Vitalijs Komasilovs, Maksims Filipovics, Olvija Komasilova (**Latvia University of Life Sciences and Technologies**) | Published `2026-02-16` (companion paper `10.3390/agriculture16192138`) | DataverseLV | `CC BY 4.0`.
- **B. Sensor & Spectral:** Specim IQ (`512 × 512 × 204`, `397–1003 nm` Specim IQ range; RGB extracted at `598.60, 548.55, 449.35 nm`), greenhouse natural sunlight (`13–48 mm` distance [likely cm typo in readme vs Botrytis `12–42 cm`], `15–100 s` integration time), black background plate.
- **C. Data Format & Completeness (CRITICAL BLOCKER):**
  - `metadata.tab` lists **`1,000` acquisitions** (`5` trials, `13` plant groups: `028/I..V`, `065/I..V`, `K/I..III`).
  - **HOWEVER, only `3` example `.npz` (`float16`, `(512,512,204)`) and `3` `raw/*.zip` files (`1797`, `1827`, `1855`) are uploaded (`0.636 GB` total with `rgb.zip`).** `readme.md` explicitly warns: *"Due to limited storage space, only few examples... are uploaded to the Dataverse platform. Full dataset is available upon request."*
- **D. Radiometric Quality:** In-frame white reference + `DARKREF`/`WHITEREF` raw files in raw examples; calibrated cubes quantized to `float16` `.npz`; **captured under variable natural greenhouse sunlight** (`Cloudy 100%` to `Sunny 100%`, integration `15–100`).
- **E. Ground Truth & Annotations:** Greenhouse inoculation with two *Alternaria protenta* isolates (`028/*`, `065/*`) vs control (`K/*`), cv. *Encore*. **`metadata.tab` contains zero symptom onset dates, zero disease severity scores, zero pixel masks, and zero lab confirmation records.**
- **F. Experimental Independence:** `trial + plant + leaf + part` uniquely identifies leaf parts across dates (`46` dates, `13` plant identifiers), enabling group splitting **if** the full dataset were obtained—**useless publicly with only `3` cubes**.
- **G. Practical Suitability:** Rejected for primary use because `99.7%` of cubes (`997/1000`) are absent from the public repository and `.npz` requires a custom loader.

---

### Candidate 3: Tomato Botrytis Hyperspectral Dataset (`10.71782/data/mpctzc`)

- **A. Dataset Identity:** *Hyperspectral imaging (HS) of tomato leaves inoculated with Botrytis cinerea and Botrytis pseudocinerea* | DOI: [`10.71782/data/mpctzc`](https://doi.org/10.71782/data/mpctzc) | Vitalijs Komasilovs, Maksims Filipovics, Olvija Komasilova (**LBTU**) | Published `2026-09-08` | DataverseLV | `CC BY 4.0`.
- **B. Sensor & Spectral:** Specim IQ (`512 × 512 × 204`), greenhouse natural sunlight (`12–42 cm`, `15–325 ms`), black background plate.
- **C. Data Format & Completeness (CRITICAL BLOCKER):**
  - `metadata.tab` lists **`904` acquisitions** (`5` replicates × `4` samples/replicate across `B. cin.`, `B. pseudo`, `K` control; replicate 5 incomplete).
  - **Only `3` example `.npz` + `3` `raw/*.zip` cubes (`2436`, `2973`, `3079`, `0.605 GB` total with `rgb.zip`) are publicly uploaded**; `readme.md` repeats *"Full dataset is available upon request."*
- **D. Radiometric Quality:** In-frame white reference; `float16` calibrated `.npz`; variable natural sunlight (`13` weather strings).
- **E. Ground Truth & Annotations:** Inoculated *Botrytis cinerea*, *Botrytis pseudocinerea*, and control (`K`) on cv. *Encore F1* leaves and stems (`ST`). **`metadata.tab` provides zero severity scores, zero symptom onset dates, and zero pixel masks.**
- **F. Experimental Independence:** Multi-date tracking via `(replicate, pathogen, sample, part)` across `34` dates (`UNKNOWN` exact independent plant count because `sample` `1..4` repeats per replicate/pathogen), blocked publicly by having only `3 / 904` cubes.
- **G. Practical Suitability:** Rejected for primary use because `99.67%` of cubes (`901/904`) are not publicly downloadable.

---

### Candidate 4: Apple Scab Hyperspectral Dataset (`10.1016/j.dib.2017.12.043`)

- **A. Dataset Identity:** *Near infrared hyperspectral dataset of healthy and infected apple tree leaves images for the early detection of apple scab disease* | DOI: [`10.1016/j.dib.2017.12.043`](https://doi.org/10.1016/j.dib.2017.12.043) (`PMC5752091`) | Maroua Nouri, Nathalie Gorretta, Pierre Vaysse, Michel Giraud, Christian Germain, Barna Keresztes, Jean-Michel Roger (**INRAE/ITAP & CTIFL**, France) | Published `2017-12` / `2018-02` (*Data in Brief*) | Paper `CC BY 4.0`; **no public data repository**.
- **B. Sensor & Spectral:** HySpex `SWIR-320m-e` (`960–2490 nm`, `256` bands, `6 nm` sampling, `320` px width, `0.287 mm` step), laboratory halogen illumination.
- **C. Data Format & Completeness (CRITICAL BLOCKER):** `PMC5752091` XML and Crossref metadata contain **no repository link, no `.hdr`/`.hyspex` files, and only `mmc1.pdf` (Transparency document)**. Dataset storage size and raw download availability: **Not publicly downloadable**.
- **D. Radiometric Quality:** Paper describes line-by-line `99%` Spectralon calibration + MATLAB R2017a geometric registration to day 6; cannot be verified directly without data files.
- **E. Ground Truth & Annotations:** Spray-inoculated *Venturia inaequalis* vs. water-sprayed control (`Golden Delicious Reinders`), days `2–11` (missing days `7–8`); `8` infected spots + `8` healthy spots extracted at day 11 after magnifying-glass inspection.
- **F. Experimental Independence (FATAL DESIGN FLAW):** Paper Section 2.1 explicitly states: ***"Two apple seedlings were grown in pots... One of the plant seedlings was inoculated... The other plant was kept healthy."*** With **`n = 1` plant per class**, biological replication is zero and any ML split leaks plant identity (`100%` confounded).
- **G. Practical Suitability:** Rejected completely (no public data + `n = 2` plants).

---

### Candidate 5: Grapevine Hyperspectral Leaf Dataset (`10.57745/WW7TY7`)

- **A. Dataset Identity**
  - **Title:** *Hyperspectral images of grape leaves including healthy leaves and leaves with biotic and abiotic symptoms*
  - **DOI:** [`10.57745/WW7TY7`](https://doi.org/10.57745/WW7TY7) (Companion *Scientific Data* paper, Oct 2023: [`10.1038/s41597-023-02642-w`](https://doi.org/10.1038/s41597-023-02642-w), `PMC10603033`)
  - **Authors & Institutions:** Maxime Ryckewaert, Daphné Héran, Jean-Philippe Trani, Sílvia Mas-García, Carole Feilhes, Fanny Prezman, Eric Serrano, Ryad Bendoula (**INRAE ITAP & IFV**, France)
  - **Publication Year:** Dataset `2023` (collected Sept–Oct 2020); Paper `2023-10-26`
  - **Download Page:** [Recherche Data Gouv (`doi:10.57745/WW7TY7`)](https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/WW7TY7)
  - **License:** `CC BY 4.0` (verified in `README.txt` and *Scientific Data* Crossref record)
- **B. Sensor & Spectral Information**
  - **Sensor:** Specim IQ (`SPECIM IQ` verified in `REFLECTANCE_2020-09-10_003.hdr`)
  - **Spectral Range & Bands:** `397.32–1003.58 nm` (`204` bands, `~2.9–3.1 nm` sampling, `7 nm` FWHM reported in paper)
  - **Spatial Dimensions:** `512 × 512` pixels (verified in `.hdr`: `samples = 512`, `lines = 512`, `bands = 204`, `data type = 4` [`float32`], `interleave = BIL`, `byte order = 0`)
  - **Platform:** Controlled laboratory (Arrilite 750 Plus halogen lamps at fixed `-50°` / `+50°` angles; `4` acquisition dates `10/09/2020`–`02/10/2020`)
  - **Wavelength Metadata:** Embedded per-image inside every `REFLECTANCE_*.hdr` (`wavelength = {397.32, ..., 1003.58}`)
- **C. Data Format & Completeness**
  - **Format:** Standard ENVI (`REFLECTANCE_*.hdr` + `REFLECTANCE_*.dat` `213.91 MB` each; raw `capture/*.hdr` + `*.raw` `106.95 MB` + `WHITEREF`/`DARKREF`; `metadata/*.xml`; `.png` RGB; semicolon-delimited `description-2.tab`; `description_variables.csv`; `readHSI.py`)
  - **Counts:** `204` individual leaf folders (`2,889` files total; `description-2.tab` has `204` rows; paper text mentions "205" in one summary and "204" across Tables 1–3)
  - **Total Size & Access:** `66.497 GB` total (`~43.6 GB` if downloading only the `204` calibrated `REFLECTANCE_*.dat`/`.hdr` pairs). **Every file is individually downloadable via HTTP without registration**—no monolithic archive download required!
- **D. Radiometric Quality**
  - **Calibrated Reflectance:** $R(\lambda) = (I(\lambda) - I_d(\lambda)) / (I_0(\lambda) - I_d(\lambda))$ using per-acquisition dark current + certified **Labsphere `SRS-40-010`** Spectralon standard, preserved as native `float32` ENVI cubes.
  - **Artefacts / Limitations:** `latitude/longitude = 0.0` in `.hdr`; no documented bad bands, though edge SNR near `400/1000 nm` should be inspected via `assess_cube_quality()`.
- **E. Ground Truth & Annotations**
  - **Classes (`12` symptom labels across `7` *Vitis vinifera* varieties):**
    - `flavescence dorée` (`80`), `healthy` (`40`), `green leafhopper` (`20`), `buffalo treehopper` (`17`), `wood diseases` (`17`), `water stress` (`13`), `senescence` (`7`/`8`), `damaged` (`5`), `mildew` (`2`), `deficiency` (`1`), `chlorosis` (`1`), `discoloration` (`1`)
  - **Confirmation & Aux Labels:** Each leaf and source vine was diagnosed by a **phytopathology expert** (natural vineyard infections collected across `5` locations in Southern France), plus quantitative **Dualex 311 scientific+** measurements per leaf (`Chl`, `Flav`, `NBI`). Note: paper cautions healthy leaves may exhibit minor mechanical/insect wounds, and molecular PCR confirmation per leaf is not reported.
  - **Granularity:** **Leaf-level / image-level labels + foliar chemistry regression targets (`Chl`, `Flav`, `NBI`)**. **No pixel-level lesion masks exist** (paper explicitly notes *"difficulty of providing masks for each symptom"*). Supports whole-leaf classification (after canopy background masking) and biochemical trait regression, **not** pixel-level lesion segmentation.
- **F. Experimental Independence & Leakage Risks**
  - **Biological Independence:** `204` unique `imageID` / `directoryName` leaf acquisitions across `7` varieties and `5` plot locations (`Couffouleux` `50`, `DEVT` `50`, `Rabastens` `47`, `LISLE SUR TARN` `34`, `Terral` `23`), imaged once per leaf (`0` multi-date repeated scans of the same detached leaf).
  - **Leakage Risk (`UNKNOWN vine_plant_id`):** `description-2.tab` does **not** contain a vine/plant ID column, so multiple leaves in a `(plotLocation, variety, symptom, collectionDate)` stratum may originate from the same vine or neighbouring vines. Conservative splitting should group or stratify by `(plotLocation, variety, collectionDate)` (or leave-one-variety-out / leave-one-location-out) rather than splitting pixels!
- **G. Practical Suitability**
  - **100% compatible out-of-the-box** with `src/data/envi_loader.py` (`load_envi_cube`), `src/preprocessing/`, `src/vegetation/` (`397–1003 nm` supports `NDVI`, `NDRE`, `GNDVI`, `SAVI`, and `PRI`!), `src/features/`, and `src/datasets/splitting.py`. Enables an effortless **`~1–2 GB` (`5–10` cubes)** POC download!

---

### Candidate 6: Poplar Anthracnose & Black Spot Spectral Dataset (`10.17632/vtvzfj4dr3.1`)

- **A. Identity:** DOI [`10.17632/vtvzfj4dr3.1`](https://doi.org/10.17632/vtvzfj4dr3.1) -> `https://data.mendeley.com/datasets/vtvzfj4dr3/1`; associated paper *Forests* (2024): *"Detection Model and Spectral Disease Indices for Poplar (Populus L.) Anthracnose Based on Hyperspectral Reflectance"* ([`10.3390/f15081309`](https://doi.org/10.3390/f15081309)), Zhicheng Jia, Qifeng Duan, Yue Wang, Ke Wu, Hongzhe Jiang.
- **B. Sensor & Spectral:** **ASD FieldSpec 3** non-imaging point spectroradiometer (`350–2500 nm`, `2,151` bands; `5` scans averaged per leaf). **NOT spatial hyperspectral image cubes.**
- **C. Completeness & Access (CRITICAL BLOCKER):** `public-api/datasets/vtvzfj4dr3` and `api.datacite.org/dois/10.17632/vtvzfj4dr3.1` both return **`404 Not Found`**; Mendeley web URL loads generic `FAQ` fallback. Paper Data Availability Statement explicitly declares raw data is **not publicly available** (*"available from the corresponding author on reasonable request"*).
- **D–G. Summary:** Dead repository link + spectral-only (`0` spatial cubes) + `UNKNOWN` tree sample count/calibration artifacts -> **Rejected**.

---

### Candidate 7: Cabbage & Eggplant Nitrogen Hyperspectral Dataset (`10.17632/cww6zkdcmb.1`)

- **A. Identity:** *Cabbage_Eggplant_combined_Hyperspectral_dataset* | DOI: [`10.17632/cww6zkdcmb.1`](https://doi.org/10.17632/cww6zkdcmb.1) (companion *Data in Brief* 2024, `PMC11259918`) | Manohar Changalagari (`Manohar Kumar C.V.S.S.`), Rama Rao Nidamanuri, M. Vamshi Krishna, Usha Rani Nelakuditi (**IIST & UAS Bengaluru**, India) | Published `2024-02-14` | Mendeley Data | `CC BY 4.0`.
- **B. Sensor & Spectral:** **Headwall Photonics A-Series** terrestrial push-broom on rotating stage (`400–1000 nm`, `~3 nm` / `~167` bands reported in secondary summaries, `3 mm` GSD; exact `.hdr` dims/band count inside `.rar` `UNKNOWN`).
- **C. Data Format & Completeness:** Single `2.966 GB` `.rar` (`Cabbage_Eggplant_Crops.rar`) containing `3` ENVI files: `*_Radiance_Data.hdr`, `*_Reflectance_Data.hdr`, `*_N2_Concentration_GT.hdr` (two single-crop `.rar`s reside on separate Mendeley datasets). Publicly downloadable without registration; no small sample file.
- **D. Radiometric Quality:** Radiance + `BaSO4` white-panel reflectance + Savitzky-Golay smoothing; **paper explicitly warns of persistent solar glint** radiometric distortion.
- **E. Ground Truth & Annotations:** **Nitrogen fertilizer rate treatments (`Low`, `Medium`, `High`: 50%/100%/150% of 60 kg N/ha cabbage / 50 kg N/ha eggplant)** mapped as `6` classes (`Cabbage_Low/Med/High`, `Eggplant_Low/Med/High`). **Not a plant disease dataset**, and no measured leaf N % is reported.
- **F. Experimental Independence:** Field design had `12 m × 18 m` plots with `6 m × 12 m` subplots (`4` reps), captured in **one combined terrestrial panoramic scene**—splitting pixels randomly causes severe spatial leakage; splitting must respect subplot boundaries (`UNKNOWN` whether all `4` reps appear separably in the GT raster without extracting `.rar`).
- **G. Practical Suitability:** Valid ENVI nutrient/crop-mapping benchmark, but unsuitable as a replacement for a plant **disease** dataset.

---

### Additional Candidate 8: UAV Potato Virus Y (PVY) Detection (`10.5281/zenodo.15417759` & `15420135`)

- **A. Identity:** *Normalized Data* ([`10.5281/zenodo.15417759`](https://doi.org/10.5281/zenodo.15417759)) + *Raw Data* ([`10.5281/zenodo.15420135`](https://doi.org/10.5281/zenodo.15420135)) for *Unmanned Aerial Vehicle-Based Hyperspectral Imaging for Potato Virus Y Detection: Machine Learning Insights* (*Remote Sensing*, 2025, [`10.3390/rs17101735`](https://doi.org/10.3390/rs17101735)) | Siddat B. Nesar, Paul W. Nugent, Nina K. Zidack, Bradley M. Whitaker (**Montana State University**) | `2025-05-14` | Zenodo + GitHub (`BMW-lab-MSU/pvy_detection`) | `CC BY 4.0`.
- **B. Sensor & Spectral:** **Resonon Pika L** on Vision Aerial Vector Hexacopter UAV (`387–1023 nm` / `400–1000 nm`, `281–300` raw bands, `224` clean bands after edge removal `[10:175, 185:244]` in `utils.py`, `2.7 nm` FWHM), `2000 × 900` pixels per image cube.
- **C. Data Format & Completeness:** ENVI `.hdr` + raw/normalized cubes + `annotations.xml` (CVAT). Packaged as **two monolithic zips**: `NormalizedDataArchive.zip` (`27.233 GB`) and `RawDataArchive.zip` (`27.172 GB`) = **`54.405 GB` total**, no registration, **zero small sample files**. Exact image count inside archives `UNKNOWN` (`label_correction()` in `utils.py` lists `31` IDs `0..30`, while MATLAB script mentions image `43`).
- **D. Radiometric Quality:** Downwelling irradiance sensor + dual-antenna GPS/IMU + normalized reflectance archive; edge bands documented as noisy and explicitly sliced out in code.
- **E. Ground Truth & Annotations:** Field design (`5` blocks × `4` rows × `4` plots × `20` plants/plot; susceptible vs. resistant) backed by **ELISA / RT-PCR** diagnostics, with **CVAT pixel-level polygon + RLE masks** (`potato_block`, `resistant`, `pvy_negative`, `pvy_positive`, `unknown`). Note `utils.py` applies per-image `flip_axis` corrections to align masks.
- **F. Experimental Independence:** `5` field blocks allow block-level splitting if block-to-image mapping is recovered; note that the authors' `load_data.py` uses `random.shuffle` across images (which would require replacement with block-aware splitting in HyperCrop).
- **G. Practical Suitability:** Strongest **field-scale pixel-masked disease** candidate, but **poor for a small POC** because `27.2 GB` must be downloaded before inspecting even one cube, and `2000 × 900 × 224` cubes require heavy RAM/disk.

---

### Additional Candidate 9: Potato Water-Deficit & Nematode Stress (`10.5281/zenodo.14267877`)

- **A. Identity:** *Hyperspectral imaging dataset of potato plants exposed to water-deficient and nematode induced stress* | DOI: [`10.5281/zenodo.14267877`](https://doi.org/10.5281/zenodo.14267877) | Janez Lapajne, Nik Susič, Andrej Vončina, Uroš Žibrat (**Agricultural Institute of Slovenia**) | `2024-12-03` | Zenodo | `CC BY 4.0`.
- **B. Sensor & Spectral:** Acquired with HySpex `VNIR-1600` (`400–988 nm`, `160` bands) + `SWIR-384` (`950–2500 nm`, `288` bands) in a dark room (`3 m`, calibrated halogen, `20%` SphereOptics gray panel), trimmed to `428` bands (`5` edge channels removed).
- **C. Data Format & Completeness (MODAL LIMITATION):** `data.zip` (`877,155` bytes) contains **only plant-averaged CSV spectral signatures** (`signatures_vnir.csv`, `signatures_swir.csv`, `210` rows = `70` plants × `3` sessions `DAI 10/40/70`), `labels.csv`, `measurements.xlsx`, and `bands.json`. **Zero spatial hyperspectral cubes are published.**
- **D–G. Summary:** Exemplary biological ground truth (`70` randomized pots, `G. pallida` / `G. rostochiensis` cyst counts, Reproduction Factor `Rf`, LI-6400XT gas exchange, drought control), **but spectral-only (`0` image cubes)**—cannot exercise `src/data/envi_loader.py`, `src/vegetation/masking.py`, or image-based feature pipelines without changing project scope from HSI cubes to 1D tabular spectra.

---

## 4. Evidence & Official Source URLs

- **Grapevine (`WW7TY7`):** [Recherche Data Gouv](https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/WW7TY7) | [DataCite Metadata](https://api.datacite.org/dois/10.57745/WW7TY7) | [*Scientific Data* Paper (`10.1038/s41597-023-02642-w`)](https://doi.org/10.1038/s41597-023-02642-w) | [PMC10603033](https://pmc.ncbi.nlm.nih.gov/articles/PMC10603033/) (verified files: `README.txt`, `description-2.tab`, `description_variables.csv`, `readHSI.py`, `REFLECTANCE_2020-09-10_003.hdr`)
- **Apple Fire Blight (`R6AMN3`):** [Recherche Data Gouv](https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/R6AMN3) | [*Data in Brief* Paper (`10.1016/j.dib.2023.109532`)](https://doi.org/10.1016/j.dib.2023.109532) | [PMC10477057](https://pmc.ncbi.nlm.nih.gov/articles/PMC10477057/)
- **UAV Potato PVY:** [Zenodo Normalized (`10.5281/zenodo.15417759`)](https://doi.org/10.5281/zenodo.15417759) | [Zenodo Raw (`10.5281/zenodo.15420135`)](https://doi.org/10.5281/zenodo.15420135) | [*Remote Sensing* Paper (`10.3390/rs17101735`)](https://doi.org/10.3390/rs17101735) | [GitHub `BMW-lab-MSU/pvy_detection`](https://github.com/BMW-lab-MSU/pvy_detection)
- **Cabbage & Eggplant N:** [Mendeley Data (`10.17632/cww6zkdcmb.1`)](https://data.mendeley.com/datasets/cww6zkdcmb/1) | [Mendeley Public API](https://data.mendeley.com/public-api/datasets/cww6zkdcmb) | [PMC11259918 (*Data in Brief* 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11259918/)
- **Potato Drought & Nematode:** [Zenodo (`10.5281/zenodo.14267877`)](https://doi.org/10.5281/zenodo.14267877)
- **Tomato Alternaria (`MODVMZ`):** [DataverseLV (`10.71782/data/modvmz`)](https://dv.dataverse.lv/citation?persistentId=doi:10.71782/DATA/MODVMZ) | [*Agriculture* Paper (`10.3390/agriculture16192138`)](https://doi.org/10.3390/agriculture16192138) (verified `readme.md` + `metadata.tab`)
- **Tomato Botrytis (`MPCTZC`):** [DataverseLV (`10.71782/data/mpctzc`)](https://dv.dataverse.lv/citation?persistentId=doi:10.71782/DATA/MPCTZC) (verified `readme.md` + `metadata.tab`)
- **Apple Scab:** [*Data in Brief* Paper (`10.1016/j.dib.2017.12.043`)](https://doi.org/10.1016/j.dib.2017.12.043) | [PMC5752091](https://pmc.ncbi.nlm.nih.gov/articles/PMC5752091/)
- **Poplar Anthracnose:** [Mendeley DOI (`10.17632/vtvzfj4dr3.1` -> `404`)](https://data.mendeley.com/datasets/vtvzfj4dr3/1) | [*Forests* Paper (`10.3390/f15081309`)](https://doi.org/10.3390/f15081309)

---

## 5. Known Risks & Missing Information

1. **No single candidate has both large multi-plant biological replication AND pixel-level lesion masks AND lightweight file-by-file download:**
   - `WW7TY7` (Grapevine) has `204` individually downloadable calibrated cubes and `12` classes + Dualex traits, **but lacks pixel lesion masks and explicit `vine_plant_id`**.
   - `R6AMN3` (Apple Fire Blight) has pixel `[row, col]` coordinates and explicit `plant_id`s, **but has only `45` plants total (`n=3` inoculated in July 2022) with repeated daily scans**.
   - `PVY` (Zenodo `15417759`/`15420135`) has field plots + ELISA/PCR context + pixel polygons, **but requires downloading `27.2 GB` before inspecting a single cube**.
2. **Unverified internal archive details (because zero `.zip`/`.rar` files were downloaded):**
   - Exact ENVI `data type` / `interleave` / band count inside `R6AMN3` zips, `Cabbage_Eggplant_Crops.rar`, and `PVY` zips.
   - Exact number of cubes inside `Simplified Data Sample.zip` (`1.11 GB`) for `R6AMN3`, and exact image count + block-to-image mapping inside `PVY` zips.
   - Whether `WW7TY7` contains duplicate leaves from the same grapevine plant (`vine_plant_id` absent in `description-2.tab`).

---

## 6. Scoring Breakdown & Justification (`/ 100`)

| Candidate | Ground Truth (`/30`) | HSI Quality & Calib. (`/20`) | Exp. Design & Indep. (`/20`) | Completeness & Access (`/15`) | Storage & Practicality (`/10`) | License & Repro. (`/5`) | **Total (`/100`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5. Grapevine Leaf (`10.57745/WW7TY7`)** | 23 | 19 | 14 | 14 | 8 | 5 | **83** |
| **1. Apple Fire Blight (`10.57745/R6AMN3`)** | 22 | 17 | 12 | 13 | 7 | 5 | **76** |
| **8. UAV Potato PVY (`zenodo.15417759`)** | 23 | 15 | 13 | 11 | 5 | 5 | **72** |
| **7. Cabbage & Eggplant N (`cww6zkdcmb.1`)** | 13 | 14 | 9 | 11 | 7 | 4 | **58** |
| **9. Potato Nematode (`zenodo.14267877`)** | 24 | 12 | 16 | 3 | 1 | 2 | **58** |
| **2. Tomato Alternaria (`modvmz`)** | 10 | 13 | 11 | 3 | 6 | 4 | **47** |
| **3. Tomato Botrytis (`mpctzc`)** | 10 | 13 | 11 | 3 | 6 | 4 | **47** |
| **4. Apple Scab (`j.dib.2017.12.043`)** | 11 | 14 | 2 | 1 | 2 | 2 | **32** |
| **6. Poplar Anthracnose (`vtvzfj4dr3.1`)** | 12 | 10 | 6 | 0 | 1 | 1 | **30** |

*Scoring Notes:* Spectral-only datasets (`#9`, `#6`) are penalized on HSI Spatial Quality, Completeness (missing cubes), and Practicality so they cannot rank alongside genuine `(H, W, B)` HSI cube datasets. `WW7TY7` loses `7` points on Ground Truth for lacking pixel lesion masks and PCR confirmation, and `6` points on Independence for lacking an explicit `vine_plant_id`. `R6AMN3` loses `8` points on Independence because repeated scans across `15–23` days reduce effective biological sample size to `45` plants (`n=3` inoculated in July 2022).

---

## 7. Top Three Candidates

1. **Rank #1 — Grapevine Hyperspectral Leaf Dataset (`10.57745/WW7TY7`) [`83/100`]:** Best calibrated (`SRS-40-010`, lab halogen, `float32` ENVI `BIL`), multi-class biotic + abiotic stress + Dualex chemistry (`Chl`, `Flav`, `NBI`), `CC BY 4.0`, and **file-by-file individual cube downloads** directly compatible with `src/data/envi_loader.py`.
2. **Rank #2 — Apple Fire Blight Hyperspectral Dataset (`10.57745/R6AMN3`) [`76/100`]:** Best **pixel-level symptom coordinate** disease dataset (`[row, col]` CSVs + water-stress control + orchard subset + `1.11 GB` sample zip), provided strict `plant_id` grouping is enforced to avoid temporal/leaf leakage.
3. **Rank #3 — UAV Potato Virus Y (`10.5281/zenodo.15417759` / `15420135`) [`72/100`]:** Best **field-scale UAV** pixel-masked disease dataset (ELISA/RT-PCR validated plots + CVAT polygons), suited for larger-storage environments rather than a lightweight POC.

---

## 8. Recommended Candidate for a Small Proof of Concept

**Primary POC Recommendation: Grapevine Hyperspectral Leaf Dataset (`10.57745/WW7TY7`)**

- **Why:** Unlike every other top candidate (`R6AMN3`, `PVY`, `Cabbage/Eggplant`), `WW7TY7` exposes all `204` samples as **individual files** on Recherche Data Gouv (`CC BY 4.0`). A researcher can download **`description-2.tab` (`19.7 KB`) + `6–10` calibrated `REFLECTANCE_*.hdr`/`.dat` pairs (`~1.3–2.1 GB` total)** covering `Flavescence dorée`, `Healthy`, and `Water stress` across `2–3` varieties, and load them **immediately** with our existing `load_envi_cube()` (`512 × 512 × 204`, `float32`, `BIL`, `397.32–1003.58 nm`).
- **Secondary POC Option (if pixel-level lesion localization is prioritized):** `Simplified Data Sample.zip` (`1.11 GB`) from **Apple Fire Blight (`10.57745/R6AMN3`)**, after verifying its internal ENVI `.hdr` format and `[row, col]` `.csv` alignment.

---

## 9. Reasons for Rejecting Weaker Candidates

- **Tomato Alternaria (`modvmz`) & Tomato Botrytis (`mpctzc`):** Disqualified because `99.7%` of cubes are withheld (`3/1000` and `3/904` public examples only), `metadata.tab` lacks severity/symptom/mask annotations, and natural sunlight imaging varies widely (`15–100 s` / `15–325 ms`).
- **Apple Scab (`10.1016/j.dib.2017.12.043`):** Disqualified due to **`n = 2` biological plants (`1` infected, `1` healthy)**—preventing any leakage-free biological split—and **no public data download**.
- **Poplar Anthracnose (`10.17632/vtvzfj4dr3.1`):** Disqualified due to **dead `404` repository link**, author-restricted data availability, and **spectral-only** non-imaging ASD FieldSpec 3 point measurements.
- **Potato Drought & Nematode (`10.5281/zenodo.14267877`):** Disqualified as a primary HSI cube replacement because it publishes **only `877 KB` of 1D plant-averaged CSV spectra (`0` spatial cubes)**.
- **Cabbage & Eggplant N (`10.17632/cww6zkdcmb.1`):** Deprioritized because it studies **nitrogen fertilizer levels rather than plant disease**, contains a single combined terrestrial scene with spatial leakage risk, and documents **persistent solar glint**.

---

## 10. Questions That Must Be Answered Before Downloading

1. **For Grapevine (`10.57745/WW7TY7`):**
   - Do multiple leaves in `description-2.tab` come from the same physical grapevine plant within a `(plotLocation, variety, collectionDate)` group? If `vine_plant_id` is absent, is **leave-one-plotLocation-out** or **leave-one-variety-out** CV sufficient to guarantee biological independence?
   - Does the project objective accept **leaf-level classification (`Flavescence dorée` vs `Healthy` vs `Water stress`) + Dualex chlorophyll/flavonol regression** instead of pixel-level lesion segmentation?
2. **For Apple Fire Blight (`10.57745/R6AMN3`):**
   - Which campaigns, plant IDs, ENVI `data type`/`interleave`, and `.csv` pixel masks are actually inside `Simplified Data Sample.zip` (`1.11 GB`)?
   - Are `45` total plants (only `3` inoculated in July 2022) sufficient for statistically valid plant-level cross-validation?
3. **For UAV Potato PVY (`10.5281/zenodo.15417759` / `15420135`):**
   - How many total flight cubes exist inside the `27.2 GB` archive, and how do image IDs map to the `5` experimental field blocks so `random.shuffle` in `BMW-lab-MSU`'s script can be replaced with block-level splitting?

---

## Task 7A-R1 — Grapevine Dataset Verification

**Re-Audit Date:** 2026-12-08  
**Target Dataset:** Grapevine Hyperspectral Leaf Dataset (`doi:10.57745/WW7TY7`)  
**Primary Sources Verified:** Recherche Data Gouv file API (`2,889` file entries), `schema.org` & `OAI_ORE` repository exports, `README.txt` (`2022-12-12`), `description-2.tab` (`204` rows), `description_variables.csv`, `readHSI.py`, `REFLECTANCE_2020-09-10_003.hdr`, `REFLECTANCE_2020-10-02_034.hdr`, `2020-09-10_003.hdr`, `WHITEREF_2020-09-10_003.hdr`, `metadata/2020-09-10_003.xml`, `manifest.xml`, and *Scientific Data* paper (`10.1038/s41597-023-02642-w` / `PMC10603033`).

> **Final Decision:** **`CONDITIONAL GO`** (for a bounded `8`-cube, leaf-level software & exploratory POC only — **not** pixel-level lesion segmentation, **not** PCR-confirmed pathogen diagnosis, and **not** an independent plant-level generalization benchmark unless location/variety grouping constraints are enforced).

---

### 1. Verified Actual File Inventory

All **`2,889` files** (`66,496,554,530` bytes = **`66.497 GB`**) are hosted individually on Recherche Data Gouv (no monolithic `.zip` archive). Every single file is individually downloadable via HTTP (`/api/access/datafile/<id>`).

| File Category / Pattern | Count | Format | Individual Size | Total Size | Availability |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `Dataset/Data/<dir>/results/REFLECTANCE_<dir>.dat` | `204` | ENVI binary (`float32`, `BIL`) | `213,909,504 B` (`213.91 MB`) | `43.638 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/results/REFLECTANCE_<dir>.hdr` | `204` | ENVI ASCII header | `2,007 B` | `0.0004 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/capture/<dir>.raw` | `204` | ENVI raw capture (`uint16`, `BIL`) | `106,954,752 B` (`106.95 MB`) | `21.819 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/capture/<dir>.hdr` | `204` | ENVI ASCII header | `2,813 B` | `0.0006 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/capture/DARKREF_<dir>.raw` + `.hdr` | `204` + `204` | ENVI dark ref (`uint16`, `512×1×204`) | `208,896 B` + `2,811 B` | `0.043 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/capture/WHITEREF_<dir>.raw` + `.hdr` | `204` + `204` | ENVI white ref (`uint16`, `512×1×204`) | `208,896 B` + `2,006 B` | `0.043 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/**/*.png` (`5` PNGs/folder) | `1,020` | PNG previews (`REFLECTANCE`, `RGBSCENE`, etc.) | `~0.25–1.90 MB` | `0.951 GB` | Individual HTTP download |
| `Dataset/Data/<dir>/metadata/<dir>.xml` + `manifest.xml` | `204` + `4` | XML acquisition metadata | `1,232–1,496 B` | `<0.001 GB` | Individual HTTP download |
| `.validated` (`2020-09-10_003`..`006` only) | `4` | Empty marker file | `0 B` | `0 GB` | Individual HTTP download |
| `Dataset/description-2.tab`, `description_variables.csv`, `README.txt`, `Code/readHSI.py`, `Code/Fig/*.pdf` | `25` | Metadata tables, README, Python script, PDFs | `804 B–314 KB` | `0.002 GB` | Individual HTTP download |

- **Actual Cube Count:** **`408` spatial hyperspectral cubes** (`204` calibrated `REFLECTANCE_*.dat` + `.hdr` pairs and `204` raw `capture/*.raw` + `.hdr` pairs) across **`204` unique folders** (`2020-09-10_003` to `2020-10-02_034`). The `204` folders match the `204` rows of `description-2.tab` 1:1 (`0` missing or extra folders).
- **Resolution of `205` vs. `204` Discrepancy:**
  - *Scientific Data* (`PMC10603033`) Table 1 sums to **`205`** (`Chardonnay`: `24 infected + 11 healthy = 35`) and Table 2 sums to **`205`** (`Senescence = 8`), and one overview sentence cites `205`.
  - In contrast, the paper's Abstract/Methods (`"two hundred and four"`), Paper Table 3 (`Chardonnay`: `12 Flavescence dorée + 11 Healthy + 6 Wood diseases + 1 Senescence + 4 Green leafhopper = 34`; `Senescence` sum = `7`; total = `204`), `README.txt` (`204`), `description-2.tab` (`204` rows), and `Dataset/Data/` (`204` folders) all contain **`204`** actual leaves. **One senescent Chardonnay leaf (`1` of `205`) is absent from Table 3, `description-2.tab`, and the uploaded repository.**
  - Additionally, Paper Table 1 counts `Loin de l'œil`'s `5` `'damaged'` leaves as `'healthy'` (`20 infected + 5 healthy`), whereas Table 3 and `description-2.tab` show **`0` `'healthy'` controls** for `Loin de l'œil` (`'damaged': 5`).
- **Selective POC Download:** Yes — `5–10` individual `REFLECTANCE_*.hdr`/`.dat` pairs (`~1.07–2.14 GB`) can be downloaded directly without touching any multi-gigabyte zip.

---

### 2. Corrected License

- **Official Recherche Data Gouv Repository Record (`schema.org` & `OAI_ORE` exports for `doi:10.57745/WW7TY7`):** **`https://spdx.org/licenses/etalab-2.0.html`** — **Etalab Open License 2.0 (Licence Ouverte 2.0)**, which is compatible with **CC BY 2.0**.
- **Internal `README.txt` (`2022-12-12`) & *Scientific Data* Crossref Record (`10.1038/s41597-023-02642-w`):** cite **`CC BY 4.0`** (`https://creativecommons.org/licenses/by/4.0/`).
- **Correction:** The earlier Task 7A summary listed `CC BY 4.0` from `README.txt` and the paper alone. Because the live repository metadata on Recherche Data Gouv enforces **Etalab Open License 2.0** (`etalab-2.0`, compatible with `CC BY 2.0`), downstream use must treat **`Etalab Open License 2.0`** as the governing repository license while retaining proper attribution for both `Etalab 2.0` and the `Scientific Data` paper.

---

### 3. Sensor & Radiometric Calibration Evidence

Verified directly across `REFLECTANCE_2020-09-10_003.hdr`, `REFLECTANCE_2020-10-02_034.hdr`, `capture/2020-09-10_003.hdr`, `WHITEREF_2020-09-10_003.hdr`, `metadata/2020-09-10_003.xml`, `README.txt`, and `PMC10603033`:

- **Sensor Model:** `SPECIM IQ` (serial `190-1100228`, sensor ID `XSB73260720`, firmware `2017.08.03.2`).
- **Spatial & Spectral Dimensions:** `512` lines × `512` samples × `204` bands (`397.32 nm` to `1003.58 nm`, `~2.9–3.1 nm` sampling; `7 nm` FWHM reported in paper; `wavelength units` omitted in `.hdr` -> `nm` verified via `readHSI.py` and spectral range).
- **Binary Layout:**
  - `REFLECTANCE_*.dat`: `data type = 4` (`<f4`, 32-bit float), `interleave = BIL`, `byte order = 0` (little-endian), `header offset = 0` (`512 × 512 × 204 × 4 = 213,909,504` bytes exact match across all `204` files).
  - `capture/*.raw`: `data type = 12` (`<u2`, `uint16`), `interleave = BIL` (`106,954,752` bytes exact match).
- **Calibration Evidence (Verified, Not Inferred from Filename):**
  - Laboratory controlled illumination via halogen lamps (`Arrilite 750 Plus`) at fixed `-50°` / `+50°` incidence angles.
  - Per-acquisition simultaneous white/dark reference capture (`metadata/2020-09-10_003.xml`: `WR_mode = Simultaneous`, `calibration_check = ok`, `save_reflectance_data = true`) using a certified **Labsphere `SRS-40-010`** Spectralon panel (`README.txt` & `PMC10603033`).
  - Both raw `capture/*.raw`, `DARKREF_*.raw`, `WHITEREF_*.raw` **and** calibrated reflectance `REFLECTANCE_*.dat` ($R(\lambda) = (I(\lambda) - I_d(\lambda))/(I_0(\lambda) - I_d(\lambda))$) are archived for every sample.
  - *Unknown until cube download:* Exact min/max numeric range and edge-band (`<410 nm` / `>980 nm`) SNR across multiple dates (`tint` / `fps` settings in `.hdr` across all `204` headers not yet scanned).

---

### 4. Biological Label Limitations

Every row in `description-2.tab` (`204` leaves) carries **leaf-level** categorical symptom labels (`12` classes) and **Dualex 311 scientific+** optical traits (`Chl`, `Flav`, `NBI`; `0` missing values):

| Evidence Tier | Categories in `description-2.tab` (Count) | Scientific Interpretation & Limitations |
| :--- | :--- | :--- |
| **Foliar Symptoms / Damage Observed on Measured Leaf** | `green leafhopper` (`20`), `buffalo treehopper` (`17`), `mildew` (`2`), `damaged` (`5`) | Direct foliar feeding/fungal/mechanical damage visible on the sampled leaf, diagnosed visually by a phytopathology expert; `mildew` has only `n=2`. |
| **Systemic / Organ-Associated Disease (Vine Diagnosis)** | `flavescence dorée` (`80`), `wood diseases` (`17`) | Paper (`PMC10603033`) notes leaves came from diseases *"showing clear symptoms of biotic or abiotic stress on other organs"* (e.g., trunk/wood diseases) and expert vine/leaf diagnosis without per-leaf PCR confirmation reported. Leaf-level labels **do not** prove every pixel on the leaf is symptomatic. |
| **General / Nonspecific Physiological Stress** | `water stress` (`13`), `senescence` (`7`), `deficiency` (`1`), `chlorosis` (`1`), `discoloration` (`1`) | Abiotic or nonspecific physiological symptoms; `deficiency`/`chlorosis`/`discoloration` have `n=1` each and cannot be modeled as standalone classes. |
| **Healthy Controls** | `healthy` (`40`) | Asserted symptom-free by expert, though paper notes healthy samples can carry slight mechanical/chemical/insect marks. **Absent for `Loin de l'œil` (`0` healthy controls)**. |

- **No Disease Severity Scores:** Zero ordinal or percentage severity ratings exist (`Chl`, `Flav`, `NBI` are biochemical traits, not disease severity).
- **No Pixel-Level Lesion Masks:** Zero lesion polygons or pixel CSVs exist (`PMC10603033` explicitly notes *"difficulty of providing masks for each symptom"*). Leaf labels must **never** be promoted to pixel lesion masks.

---

### 5. Grouping & Leakage Risks

- **No Repeated Multi-Date Scans of the Same Leaf:** `204` unique `imageID`s and `directoryName`s; leaves were detached (`collectionDate` `10/09`, `11/09`, `14/09`, `01/10/2020`) and imaged once in the lab (`acquisitionDate` `10/09`, `11/09`, `14/09`, `02/10/2020`).
- **Missing Vine/Plant Identifier (`UNKNOWN`):** `description-2.tab` provides `plotLocation` (`5` sites), `variety` (`7`), `collectionDate` (`4`), and `symptom` (`12`), **but no `vine_id` / `plant_id`**. Multiple leaves collected on the same date at the same `plotLocation` and `variety` may come from the **same grapevine plant** (`UNKNOWN`).
- **Mandatory Splitting Guardrail:**
  1. Never split individual pixels from one `512×512` leaf cube across train/test.
  2. Because independent vine IDs are `UNKNOWN`, **do not claim an independent plant-level generalization test** unless splits group by **`(plotLocation, variety, collectionDate)`** (e.g., leave-one-`plotLocation`-out or leave-one-`variety`-out) — and even across sites, variety/date imbalance (`Chardonnay` only at `LISLE SUR TARN` on `01/10–02/10`; `Loin de l'œil` missing healthy controls) creates strong site-variety confounding.

---

### 6. Existing Loader & Pipeline Compatibility (`No Code Changes`)

Inspected [`src/data/envi_loader.py`](../../src/data/envi_loader.py), [`src/data/cube.py`](../../src/data/cube.py), [`src/preprocessing/pipeline.py`](../../src/preprocessing/pipeline.py), and [`src/preprocessing/normalization.py`](../../src/preprocessing/normalization.py):

- **File Format, Interleave, Dtype & Dimensions (`Supported`):** `load_envi_cube("REFLECTANCE_*.dat", hdr_path="REFLECTANCE_*.hdr")` natively parses `samples=512`, `lines=512`, `bands=204`, `data type=4` (`<f4` `float32`), `interleave="bil"`, `byte order=0`, `header offset=0`, and all `204` wavelengths (`397.32–1003.58 nm`). Zero format conversion is required.
- **Missing `.hdr` Fields (`Handled Cleanly`):** `wavelength units` is absent in `.hdr` and defaults to `"nm"`; `data ignore value` is absent (`None`); `acquisition start time` is absent (`None`, present in `metadata/*.xml`, which also notes `datacube_angle = -90` requiring visual orientation verification during POC).
- **Radiometric Preservation Caveat (`Important Limitation in Current Code`):**
  - `load_envi_cube()` line 452 **hardcodes** `radiometric_status="Raw DN (Digital Numbers; not reflectance)"`. Calling `load_envi_cube()` unmodified on `REFLECTANCE_*.dat` will load the `float32` reflectance array accurately, **but tag it as `"Raw DN"`**.
  - `PreprocessingPipeline` overrides `radiometric_status` from `PreprocessingConfig.radiometric_status` (defaulting to `RadiometricStatus.UNKNOWN`), so a downstream caller can pass `RadiometricStatus.REFLECTANCE` with `NormalizationMethod.NONE` to preserve calibrated reflectance semantics; applying `MIN_MAX` / `STANDARDIZATION` / `L2_VECTOR` appropriately flags `is_radiometric_reflectance = False` in `ops_applied`.

---

### 7. POC Feasibility & Recommended Scope

A lightweight **`8`-cube (`~1.71 GB`) POC** is **feasible** using direct HTTP downloads of `description-2.tab` (`19.7 KB`) + `8` `REFLECTANCE_*.hdr`/`.dat` pairs (`213.91 MB` each):

- **Candidate `8`-Cube Subset (Controlled Multi-Site / Multi-Variety Balanced Selection):**
  - `Couffouleux` (`10/09/2020`) — `Gamay`: `2020-09-10_003` (`flavescence dorée`), `2020-09-10_013` (`healthy`), `2020-09-10_018` (`water stress`)
  - `Couffouleux` (`10/09/2020`) — `Fer`: `2020-09-10_028` (`flavescence dorée`), `2020-09-10_038` (`healthy`), `2020-09-10_043` (`water stress`)
  - `Rabastens` (`10/09/2020`) — `Gamay`: `2020-09-10_075` (`flavescence dorée`), `2020-09-10_084` (`healthy`)
- **Scientific Question the POC Can Legitimately Answer:**
  1. Can HyperCrop's `load_envi_cube()`, `PreprocessingPipeline`, NDVI canopy masking (`create_vegetation_mask()`), vegetation indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`), and `FeatureMatrix` ingest real `512 × 512 × 204` calibrated Specim IQ `float32` cubes cleanly and separate whole-leaf canopy spectra from the background plate?
  2. Across `8` cubes, do leaf-level optical summaries/indices correlate with ground-truth Dualex `Chl`/`Flav`/`NBI` and show exploratory separation across `healthy`, `water stress`, and expert-diagnosed `flavescence dorée` leaves **when evaluated strictly at leaf/plot-group granularity** (without pixel-level leakage, without claiming pixel lesion localization, and without claiming independent vine generalization)?

---

### 8. Final Decision: **`CONDITIONAL GO`**

- **Proceed with a small `8`-cube (`~1.71 GB`) technical & exploratory POC only**, gated on:
  1. Recording the governing **`Etalab Open License 2.0`** alongside `README.txt`'s `CC BY 4.0` notice.
  2. Explicitly documenting that `load_envi_cube()` currently tags ENVI inputs as `"Raw DN"` until a reflectance-aware flag is authorized in a future engineering task.
  3. Restricting POC claims to **leaf-level spectral/biochemical (`Chl`/`Flav`/`NBI`) and broad symptom/stress exploratory checks**, never pixel lesion segmentation or PCR-confirmed disease diagnosis.

---

## Task 7B — Grapevine POC Preparation & Radiometric-Safety Audit

**Preparation Date:** 2026-12-08  
**Scope:** Preparation only — zero dataset cubes downloaded, zero ML models trained, checkpoint `ac70059c9e987e2879a620409c1274b70fb5ae8e` preserved cleanly.

---

### 1. Radiometric-Status Audit & Safe Architecture Fix

Inspected `src/data/envi_loader.py`, `src/data/cube.py`, `src/preprocessing/pipeline.py`, `src/preprocessing/normalization.py`, and `src/preprocessing/quality.py`:

- **Behavior Before Task 7B:**
  - `HyperspectralCube` (`src/data/cube.py`) defaults `radiometric_status = "Unknown"`.
  - `load_envi_cube()` (`src/data/envi_loader.py` line 452) unconditionally hardcoded `radiometric_status="Raw DN (Digital Numbers; not reflectance)"` for all ENVI files—meaning Wheat Septoria `.hyspex` (`uint16`) cubes were tagged accurately, while calibrated Grapevine Specim IQ `REFLECTANCE_*.dat` (`float32`) cubes would have been silently mislabeled as `Raw DN`.
  - `PreprocessingPipeline.run()` (`src/preprocessing/pipeline.py`) overwrote `current_cube.radiometric_status` with `cfg.radiometric_status.value` (defaulting to `RadiometricStatus.UNKNOWN` unless the caller explicitly passed `RadiometricStatus.REFLECTANCE`).
  - `normalize_cube()` (`src/preprocessing/normalization.py`) skips rescaling under `NormalizationMethod.NONE` and, when scaling is enabled, records `is_radiometric_reflectance: False` in `metadata["normalization"]`.
- **Safe Behavior After Task 7B:**
  1. `load_envi_cube()` now accepts optional `radiometric_status: Optional[str] = None` and `radiometric_provenance: Optional[Dict[str, Any]] = None`. When omitted (`None`), it **preserves exact existing default behavior** (`"Raw DN (Digital Numbers; not reflectance)"`, `radiometric_status_source="default_envi_raw_dn"`), keeping Wheat Septoria (`load_record_cube()`, `wheat_septoria_reconstruct.py`, and all existing tests) untouched. It **never** infers reflectance from filenames (even `REFLECTANCE_*.dat`).
  2. New narrowly scoped [`src/datasets/grapevine.py`](../../src/datasets/grapevine.py) defines `GrapevineRadiometricConfig` and `verify_and_load_grapevine_reflectance_cube()`, which verifies `REFLECTANCE_` filename prefix, `(512, 512, 204)` dimensions, `data_type = 4` (`float32`), `interleave = "bil"`, `byte_order = 0`, and `405–995 nm` spectral coverage **before** supplying `radiometric_status="Reflectance"` and traceable `radiometric_provenance` (`dataset_doi`, `Labsphere Spectralon SRS-40-010`, calibration formula) to `load_envi_cube()`. Raw `uint16` captures (`data type = 12`) and arbitrary `.dat` files are explicitly rejected.
  3. `build_grapevine_poc_preprocessing_config()` configures `NormalizationMethod.NONE` and `RadiometricStatus.REFLECTANCE`, preserving calibrated reflectance values bit-for-bit.

---

### 2. Proposed 8-Cube Grapevine Technical Sample Manifest

Defined programmatically in `GRAPEVINE_POC_SAMPLE_MANIFEST` ([`src/datasets/grapevine.py`](../../src/datasets/grapevine.py)) using verified entries from `description-2.tab` and Recherche Data Gouv (`ww7ty7_files.json`):

> **Statistical Scope Notice:** This `8`-cube manifest (`1.711 GB` total) is strictly a **technical pipeline verification sample** (`is_technical_poc_sample=True`, `is_statistically_valid_ml_dataset=False`), **not** a statistically valid ML training dataset.

| Folder (`directoryName`) | `imageID` | Filename (`file_id`) | Variety | Symptom | Plot Location | Collection / Acq. Date | Size (Bytes) | Calib. Refs (`DARKREF` / `WHITEREF` / `raw`) | Dualex (`Chl` / `Flav` / `NBI`) | Biological Group Key |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `2020-09-10_003` | `Fdga1` | `REFLECTANCE_2020-09-10_003.dat` (`153217`) | `Gamay` | `flavescence dorée` | `Couffouleux` | `2020-09-10` | `213,909,504` | All present | `13.059` / `3.736` / `3.50` | `Couffouleux\|Gamay\|2020-09-10` |
| `2020-09-10_013` | `Okga1` | `REFLECTANCE_2020-09-10_013.dat` (`153374`) | `Gamay` | `healthy` | `Couffouleux` | `2020-09-10` | `213,909,504` | All present | `32.476` / `3.079` / `10.55` | `Couffouleux\|Gamay\|2020-09-10` |
| `2020-09-10_018` | `Noga1` | `REFLECTANCE_2020-09-10_018.dat` (`153582`) | `Gamay` | `water stress` | `Couffouleux` | `2020-09-10` | `213,909,504` | All present | `18.601` / `3.532` / `5.27` | `Couffouleux\|Gamay\|2020-09-10` |
| `2020-09-10_028` | `Fdfe1` | `REFLECTANCE_2020-09-10_028.dat` (`153473`) | `Fer` | `flavescence dorée` | `Couffouleux` | `2020-09-10` | `213,909,504` | All present | `19.318` / `3.782` / `5.11` | `Couffouleux\|Fer\|2020-09-10` |
| `2020-09-10_038` | `Okfe1` | `REFLECTANCE_2020-09-10_038.dat` (`153740`) | `Fer` | `healthy` | `Couffouleux` | `2020-09-10` | `213,909,504` | All present | `34.279` / `3.349` / `10.23` | `Couffouleux\|Fer\|2020-09-10` |
| `2020-09-10_043` | `Nofe1` | `REFLECTANCE_2020-09-10_043.dat` (`153810`) | `Fer` | `water stress` | `Couffouleux` | `2020-09-10` | `213,909,504` | All present | `15.841` / `3.905` / `4.06` | `Couffouleux\|Fer\|2020-09-10` |
| `2020-09-10_075` | `Fdga11` | `REFLECTANCE_2020-09-10_075.dat` (`154285`) | `Gamay` | `flavescence dorée` | `Rabastens` | `2020-09-10` | `213,909,504` | All present | `14.129` / `3.685` / `3.83` | `Rabastens\|Gamay\|2020-09-10` |
| `2020-09-10_084` | `Okga6` | `REFLECTANCE_2020-09-10_084.dat` (`154498`) | `Gamay` | `healthy` | `Rabastens` | `2020-09-10` | `213,909,504` | All present | `32.440` / `3.644` / `8.90` | `Rabastens\|Gamay\|2020-09-10` |

- **Missing / Ambiguous Fields Across All 8 Entries:**
  - `vine_plant_id`: **`UNKNOWN`** (`None`) — not recorded in `description-2.tab`; leaves sharing a `(plotLocation, variety, collectionDate)` stratum may share a source vine.
  - `pixel_masks`: Absent (`False`).
  - `severity_scores`: Absent (`False`).
  - `pcr_confirmed`: Unreported / unconfirmed per leaf (`False`; expert visual diagnosis only).
  - Companion `REFLECTANCE_<dir>.hdr` files (`2,007 B` each, file IDs `153218, 153375, 153583, 153474, 153741, 153811, 154286, 154499`) are paired 1:1 with the `.dat` cubes.

---

### 3. Spectral Index Feasibility (`397.32–1003.58 nm`, 204 Bands)

Evaluated directly on the parsed `SPECIM IQ` wavelength vector from `REFLECTANCE_2020-09-10_003.hdr` using `calculate_index_suite()` (`src/vegetation/indices.py`):

| Index | Status | Formula | Required Targets & Suite Tolerance | Selected Nearest Bands (Index) | Wavelength Diff (`|Δλ|`) |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **NDVI** | **AVAILABLE** | `(NIR - RED) / (NIR + RED)` | `RED = 665.0 nm`, `NIR = 800.0 nm` (`±20.0 nm`) | `RED = 663.81 nm` (`91`), `NIR = 798.77 nm` (`136`) | `1.19 nm`, `1.23 nm` |
| **NDRE** | **AVAILABLE** | `(NIR - RED_EDGE) / (NIR + RED_EDGE)` | `RED_EDGE = 705.0 nm`, `NIR = 800.0 nm` (`±20.0 nm`) | `RED_EDGE = 705.57 nm` (`105`), `NIR = 798.77 nm` (`136`) | `0.57 nm`, `1.23 nm` |
| **GNDVI** | **AVAILABLE** | `(NIR - GREEN) / (NIR + GREEN)` | `GREEN = 550.0 nm`, `NIR = 800.0 nm` (`±20.0 nm`) | `GREEN = 548.55 nm` (`52`), `NIR = 798.77 nm` (`136`) | `1.45 nm`, `1.23 nm` |
| **SAVI** | **AVAILABLE** | `((NIR - RED) / (NIR + RED + 0.5)) * 1.5` | `RED = 665.0 nm`, `NIR = 800.0 nm` (`±20.0 nm`) | `RED = 663.81 nm` (`91`), `NIR = 798.77 nm` (`136`) | `1.19 nm`, `1.23 nm` |
| **PRI** | **AVAILABLE** | `(R531 - R570) / (R531 + R570)` | `R531 = 531.0 nm`, `R570 = 570.0 nm` (`±12.0 nm` standalone / `±20.0 nm` suite) | `R531 = 530.96 nm` (`46`), `R570 = 569.12 nm` (`59`) | `0.04 nm`, `0.88 nm` |
| **NDWI** | **UNAVAILABLE** | `(NIR - SWIR) / (NIR + SWIR)` | `NIR = 800.0 nm`, `SWIR = 1240.0 nm` (`±30.0 nm` standalone / `±20.0 nm` suite) | `NIR = 798.77 nm` (`136`), nearest `SWIR` candidate = `1003.58 nm` (`203`) | `1.23 nm`, **`236.42 nm` (rejected)** |

---

### 4. Defined 8-Step Exploratory POC Workflow (No ML Training)

1. **Load Verified Reflectance Cube:** Call `verify_and_load_grapevine_reflectance_cube()` for each downloaded `REFLECTANCE_*.dat`/`.hdr` pair (`radiometric_status="Reflectance"` + `radiometric_provenance`).
2. **Preserve Original Reflectance:** Run `PreprocessingPipeline(build_grapevine_poc_preprocessing_config()).run(cube)` with `NormalizationMethod.NONE` and run `assess_cube_quality()` to inspect edge SNR (`<410 nm`, `>980 nm`) without mutating reflectance scale.
3. **Generate RGB Composite:** Render visual preview from `.hdr` `default bands = {70, 53, 19}` (`598.60`, `548.55`, `449.35 nm`) solely for visual inspection and orientation check (`datacube_angle = -90` in `metadata/*.xml`).
4. **Create Leaf / Background Mask:** Apply `create_vegetation_mask()` (`NDVI` + morphological cleanup) to isolate leaf canopy pixels from the background plate.
5. **Extract Valid Leaf-Pixel Spectra:** Call `extract_vegetation_pixels()` to collect masked leaf spectra `(N_leaf, 204)` without background contamination.
6. **Calculate Supported Indices Only:** Compute `NDVI`, `NDRE`, `GNDVI`, `SAVI`, and `PRI` over masked leaf pixels (`NDWI` remains explicitly `UNAVAILABLE`).
7. **Compare Leaf Summaries vs. Dualex Traits:** Aggregate leaf-level mean/median spectra and supported index summaries per `imageID` and inspect exploratory correlation against Dualex `Chl`, `Flav`, and `NBI`.
8. **Compare Exploratory Symptom Patterns:** Inspect leaf-level spectral and index distributions across `healthy`, `water stress`, and `flavescence dorée` (`Gamay` & `Fer`; `Couffouleux` & `Rabastens`) without training classifiers, predicting disease severity, or leaking leaf pixels across splits.

---

## Task 7B-R1 Audit Findings & Task 7B-R2 Validation Fixes

**Completion Date:** 2026-12-08  
**Scope:** Resolved all 4 radiometric/manifest validation defects identified in Task 7B-R1 without downloading dataset cubes, modifying generic ENVI defaults, altering Wheat Septoria behavior, or modifying local checkpoint `ac70059`.

### 1. Defects Identified in Task 7B-R1

1. **Non-finite and non-monotonic wavelengths accepted:** `verify_and_load_grapevine_reflectance_cube()` checked only `len == 204` and `min()/max()`, allowing `NaN`, `Inf`, descending, or duplicate wavelengths to pass.
2. **Wavelength units not enforced:** `parse_envi_header()` normalized omitted `wavelength units` silently to `"nm"`, and the Grapevine loader did not distinguish explicit `.hdr` units (rejecting e.g. `"um"`) from dataset-provenanced omitted units.
3. **Full spectral grid unvalidated:** Reliance solely on `min`/`max` allowed shifted/synthetic linear (`np.linspace`) wavelength grids (`max |real - linspace| = 5.3367 nm`) to pass.
4. **Arbitrary renamed `REFLECTANCE_*.dat` promoted:** The loader did not enforce membership in `GRAPEVINE_POC_SAMPLE_MANIFEST`, expected `<directory_name>/results/` path, manifest binary size (`213,909,504` bytes), parsed `hdr.sensor_id == "SPECIM IQ"`, official Dataverse file IDs, or optional MD5 checksum verification.

### 2. Corrections Implemented (Task 7B-R2)

- **`src/data/envi_loader.py`:**
  - Added `wavelength_units_explicit: Optional[str] = None` to `EnviHeader` (and `raw_metadata["wavelength_units_explicit"]`) while keeping `wavelength_units: str = "nm"` default intact for generic ENVI and Wheat Septoria callers.
  - Added deterministic `try ... finally` closure of temporary `np.memmap._mmap` handles in `inspect_envi_binary()` and `load_envi_cube(..., use_memmap=False)`.
- **`src/datasets/grapevine.py`:**
  - Embedded the exact 204-band non-uniform Specim IQ wavelength grid (`SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM`, `397.32–1003.58 nm`) extracted from `REFLECTANCE_2020-09-10_003.hdr` (`file_id=153218`, MD5 `7e9fe596a897d9986c435046cbb214a1`) and verified official Dataverse MD5 checksums for all 8 `.dat` and `.hdr` manifest entries (`ww7ty7_files.json`).
  - Replaced `min`/`max`-only checks in `verify_and_load_grapevine_reflectance_cube()` with `_validate_wavelengths()` enforcing `len == 204`, `np.isfinite`, strict ascending order (`np.diff(wls) > 0`), explicit `wavelength units == "nm"` or documented dataset provenance (`allow_missing_wavelength_units` + `missing_wavelength_units_provenance`), and elementwise alignment against `SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM` (`atol=0.02 nm`).
  - Added `_resolve_manifest_entry()` enforcing exact 8-entry POC manifest membership, `.hdr`/`.dat` pairing, `<directory_name>/results/` directory layout, exact `dat_bytes == 213_909_504`, `(512, 512, 204)` `float32` `BIL` `byte_order=0`, parsed `hdr.sensor_id == "SPECIM IQ"`, optional `dat_file_id`/`hdr_file_id` validation, and optional streamed MD5 verification (`verify_checksum=True`).
- **`tests/test_grapevine_poc_radiometric.py`:**
  - Replaced `np.linspace()` with `REAL_SPECIM_IQ_204_WLS` (non-uniformity > `5.0 nm` vs `linspace` verified) and added negative tests, real `512x512x204` byte-parity checks, and Windows `use_memmap=True` cleanup tests.

### 3. Remaining Provenance & Windows Memory-Map Limitations

- **Checksum enforcement mode:** Official Recherche Data Gouv MD5 checksums (`dat_md5` and `hdr_md5`) are recorded for all 8 POC entries and enforced when `verify_checksum=True`; default `verify_checksum=False` records `"checksum_verified": False` in `radiometric_provenance` (allowing offline synthetic layout validation without downloading 213 MB artifacts).
- **Windows `np.memmap` handle lifetime:** `HyperspectralCube` does not yet define an explicit `.close()` or context-manager cleanup method. When `use_memmap=True`, the underlying Windows file mapping stays open until all Python references to the cube and `PreprocessingResult.original_cube` are released (`del ...; gc.collect()`). By contrast, `use_memmap=False` closes all temporary memmap handles immediately before `load_envi_cube()` returns. A broader `HyperspectralCube.close()` API addition was deferred pending explicit review.
- **Biological & ML constraints unchanged:** The 8-cube manifest remains strictly a technical POC (`is_statistically_valid_ml_dataset=False`); `vine_plant_id`, pixel lesion masks, and severity scores remain absent, and supervised disease classification remains `NO-GO`.

### 4. Exact Verification Evidence

- **Focused Grapevine & Wheat Septoria suite:** `15 passed, 0 failed, 0 skipped` (`tests/test_grapevine_poc_radiometric.py`: `10` tests; `tests/test_wheat_septoria_integration.py`: `5` tests).
- **Full `pytest -ra` suite:** `149 collected, 149 passed, 0 failed, 0 skipped, 10 warnings`.

---

## Task 7B-R3 — Mandatory Official Dataset File Authentication

**Hardening Date:** 2026-12-08  
**Objective:** Close the provenance authentication gap so a Grapevine cube can only receive verified `Reflectance` status after mandatory streamed authentication against publisher-provided Recherche Data Gouv MD5 checksums and official file IDs.

### 1. Official Dataverse Checksum & File-ID Evidence (`doi:10.57745/WW7TY7`)

Verified directly from official Recherche Data Gouv Dataverse metadata (`ww7ty7_files.json`): all `8` `.dat` cubes (`0/8` missing) and all `8` `.hdr` files publish `MD5` checksums.

| Directory | `imageID` | `.dat` File ID | `.dat` Bytes | Official `.dat` MD5 (`MD5`) | `.hdr` File ID | `.hdr` Bytes | Official `.hdr` MD5 (`MD5`) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `2020-09-10_003` | `Fdga1` | `153217` | `213,909,504` | `f4c84548a5245700a84a41a1ad68982d` | `153218` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_013` | `Okga1` | `153374` | `213,909,504` | `367888dc8c8a3ebc925019948e1561be` | `153375` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_018` | `Noga1` | `153582` | `213,909,504` | `8f2fd8f0612fa24cdfe1b17686a0ef04` | `153583` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_028` | `Fdfe1` | `153473` | `213,909,504` | `410279e2d80b6cc14a988127fab0942b` | `153474` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_038` | `Okfe1` | `153740` | `213,909,504` | `e7144ae54a2fbff91b5580f5be4f46cf` | `153741` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_043` | `Nofe1` | `153810` | `213,909,504` | `41327e7739196d14545ea14ff7aa2f6e` | `153811` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_075` | `Fdga11` | `154285` | `213,909,504` | `7f27b76612307d29c8fff7a4075ea690` | `154286` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |
| `2020-09-10_084` | `Okga6` | `154498` | `213,909,504` | `be6bddcf061628d2132bb7e40480b968` | `154499` | `2,007` | `7e9fe596a897d9986c435046cbb214a1` |

- **Unauthenticated Manifest Entries:** `0/8` entries lack official publisher MD5s or Dataverse file IDs (`0` unauthenticated entries in the 8-cube POC manifest; any manifest entry lacking valid IDs/MD5s fails closed).

### 2. Metadata Validation vs. Binary-Content Authentication

- **Metadata validation** (header dimensions, `float32`, `BIL`, `SPECIM IQ` sensor ID, 204-band wavelength grid, and byte size) confirms *structural compatibility* but cannot prove a `.dat` binary came from the publisher—a corrupted or synthesized 204 MB file with valid headers could still mimic size and shape.
- **Binary-content authentication** streams both `.hdr` and `.dat` in `1 MiB` chunks through `hashlib.md5()` and verifies exact cryptographic equivalence against publisher-provided `dat_md5` and `hdr_md5` tied to `GRAPEVINE_POC_SAMPLE_MANIFEST`, blocking single-byte tampering, missing checksums/IDs, or bypass flags.

### 3. Mandatory Authentication & Distinction Architecture

- **Removed bypass:** Deleted `verify_checksum` from `verify_and_load_grapevine_reflectance_cube()` (`src/datasets/grapevine.py`). Omitting `dat_file_id` or `hdr_file_id` never skips file-ID or MD5 authentication; valid official digests and file IDs on the manifest entry are mandatory (`fail closed`).
- **Path & Substitution Guards:** `_validate_safe_paths()` rejects `'..'` traversal components, rejects symlinks, canonicalizes via `.resolve(strict=True)`, and enforces `dataset_root` containment when provided. Open read descriptors (`hdr_fh`, `bin_fh`) remain open across streamed hashing and `load_envi_cube()`, comparing pre/post `(st_dev, st_ino, st_size, st_mtime_ns)` fingerprints (`_stat_fingerprint`).
- **Status Separation:** `RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE` (`"Reflectance"`) is emitted exclusively after `VERIFIED_OFFICIAL_MD5` authentication (recording `checksum_algorithm`, `expected_*_checksum`, `actual_*_checksum`, `checksum_verified=True`). Unauthenticated ENVI cubes remain `"Raw DN"` via `load_envi_cube()` or explicit `RADIOMETRIC_STATUS_UNVERIFIED_CANDIDATE` (`"Unverified candidate data (not authenticated as reflectance)"`, `checksum_verified=False`) via `load_grapevine_unverified_candidate_cube()`.

### 4. Remaining Limitations

1. **Path-reopen TOCTOU architectural limit:** Because `load_envi_cube()` in `src/data/envi_loader.py` opens `np.memmap()` from a filesystem path rather than mapping a pre-authenticated OS file descriptor (`mmap.mmap(fd, ...)`), keeping `bin_fh` open and verifying pre/post `_stat_fingerprint` detects normal replacements/renames but cannot eliminate a sub-millisecond OS race or post-load modification on `use_memmap=True` without refactoring `src/data/envi_loader.py` to load directly from an open fd.
2. **Upstream hash algorithm:** Recherche Data Gouv (`doi:10.57745/WW7TY7`) publishes `MD5` checksums rather than `SHA-256`; no local SHA-256 digest is substituted as publisher provenance.
3. **`HyperspectralCube` handle cleanup:** `use_memmap=True` maps stay open on Windows until references to `cube` and `PreprocessingResult.original_cube` are released (`del ...; gc.collect()`).

---

## Task 7B-R4 — Final File Integrity & Loading Consistency Architecture

**Audit Date:** 2026-12-08  
**Scope:** Closed the Task 7B-R3 verification-to-loading TOCTOU gap without altering generic ENVI defaults (`load_envi_cube()`), altering Wheat Septoria behavior, breaking `HyperspectralCube`, or downloading dataset cubes.

### 1. Previous TOCTOU Gap Closed

In Task 7B-R3, `verify_and_load_grapevine_reflectance_cube()` verified `hdr_fh` and `bin_fh` via open handles, but subsequently called `load_envi_cube(real_bin, hdr_path=real_hdr)`, which re-parsed `.hdr` by path and opened `np.memmap(bin_path)` by path twice (`inspect_envi_binary()` + `load_envi_cube()`).

### 2. Final Verification & FD-Backed Loading Architecture

- **Single header read & parse (`parse_envi_header_text`):** `real_hdr` is opened once (`hdr_fh`), its raw bytes are read once into `hdr_raw_bytes`, validated/parsed directly from `hdr_raw_bytes`, verified against `entry.hdr_bytes` and `entry.hdr_md5`, and passed directly as the in-memory `EnviHeader` object—`.hdr` is never re-read from disk.
- **Single binary handle auth & mapping (`load_envi_cube_from_handle`):** `real_bin` is opened once (`bin_fh`), checked via `os.fstat(bin_fh.fileno())`, streamed in `1 MiB` chunks for `entry.dat_md5`, and mapped via `np.memmap(bin_fh, ..., mode="r")` directly over the already-verified file descriptor `bin_fh.fileno()`. Pre- and post-load `_stat_fingerprint` checks provide defense-in-depth detection against concurrent disk modification/replacement while closing any temporary mmap handle on failure.
- **Exact authenticated bytes & read-only enforcement:** Both `use_memmap=True` (`mode="r"`, `mmap.ACCESS_READ`) and verified `use_memmap=False` (`ram_copy_readonly`) enforce `cube.cube.flags.writeable == False`, preventing silent source or pixel mutation through `HyperspectralCube.cube`.

### 3. Remaining Limitations & Trust Model Distinction

1. **OS page-cache visibility under `use_memmap=True`:** Because file-backed read-only memory maps share the OS page cache, concurrent external writes made directly to the `.dat` file on disk *after* mapping remain observable through `use_memmap=True` if host permissions permit external modification. Using `use_memmap=False` isolates the authenticated pixels in an immutable RAM array unaffected by post-load disk edits.
2. **Windows `use_memmap=True` handle lifetime:** `HyperspectralCube` has no explicit `.close()` method; callers holding a memmap-backed cube or `PreprocessingResult.original_cube` must release references (`del ...; gc.collect()`) before unlinking `.dat` on Windows (`use_memmap=False` closes all temporary handles before returning).
3. **Publisher MD5 Integrity vs. Malicious Cryptographic Adversaries:** Verification uses publisher-supplied `MD5` digests from Recherche Data Gouv (`doi:10.57745/WW7TY7`), which protect strongly against accidental corruption, truncation, mismatched dataset files, and naive tampering, **but** MD5 is not collision-resistant against a motivated chosen-prefix adversary, and post-load local disk integrity remains governed by OS filesystem permissions.

---

## Task 7B-R5 — Immutable Authenticated Snapshot Architecture

**Hardening Date:** 2026-12-08  
**Scope:** Eliminates R4's post-mapping source-file modification exposure under `use_memmap=True` by isolating the loaded cube strictly onto a private, read-only, single-stream authenticated snapshot rather than mapping the original source file.

### 1. Remaining R4 Limitation Addressed

In Task 7B-R4, `load_envi_cube_from_handle()` mapped `bin_fh.fileno()` directly on the original `.dat` file when `use_memmap=True`. Although `cube.cube.flags.writeable` was `False`, OS file-backed `mmap` shares the page cache with the underlying source file, so concurrent external writes to the original `.dat` on disk could still be seen by the active `use_memmap=True` cube.

### 2. R5 Snapshot Architecture (`src/datasets/grapevine.py`)

1. **Header isolation (`hdr_raw_bytes`):** `.hdr` is opened once, read once into an in-memory `bytes` buffer, validated for shape/sensor/wavelengths, verified against official `entry.hdr_bytes` (`2,007`) and `entry.hdr_md5`, and parsed into `EnviHeader` via `parse_envi_header_text()`. The header path is never re-opened.
2. **Private binary snapshot (`_stream_handle_to_snapshot_md5`):** `real_bin` is opened once, checked for `entry.dat_bytes` (`213,909,504`), and streamed in `1 MiB` chunks into an exclusive temporary file created inside a `0o700` temp directory via `os.open(..., os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)` while computing the MD5 digest of the streamed payload.
3. **Authenticate before opening snapshot:** After closing `real_bin`, `streamed_dat_bytes` and `actual_dat_md5` are verified against the manifest (`entry.dat_bytes`, `entry.dat_md5`). The snapshot permissions are tightened to read-only (`0o444` / Windows `FILE_ATTRIBUTE_READONLY`), reopened read-only (`snap_ro_fh`), and passed to `load_envi_cube_from_handle(snap_ro_fh, hdr=hdr, binary_path=snap_path, read_only=True)`—so the loader never consumes the original `real_bin` pathname.
4. **Sequential cleanup & lifetime (`_cleanup_snapshot_artifacts` & `close_grapevine_snapshot`):**
   - For `use_memmap=False`: the snapshot is copied into a read-only RAM `ndarray` (`flags.writeable == False`) and deleted in `finally:` before returning (`0` temp disk bytes retained).
   - For `use_memmap=True`: `weakref.finalize(cube, _cleanup_snapshot_artifacts, ...)` and `close_grapevine_snapshot(cube)` close the Windows/POSIX `mmap` view, clear the read-only attribute, and remove the snapshot directory on explicit close, garbage collection, or any exception.

### 3. Memory, Temporary Disk & OS Limitations

- **8-Cube Sequential Footprint (`~1.71 GB` total dataset):** Cubes are processed **one at a time**. Peak temporary disk overhead is **`1` cube (`204 MiB`)** (zero retention under `use_memmap=False`, immediate release via `close_grapevine_snapshot(cube)` under `use_memmap=True`). Peak RAM per cube during `PreprocessingPipeline(build_grapevine_poc_preprocessing_config()).run(cube)` stays bounded (`~1 MiB` stream buffer + `~204–410 MiB` array working copy), rather than `1.71 GB`.
- **Actual OS Permissions Guarantees (Honest Boundaries):** `0o700`/`0o600`/`0o444` (and Windows `FILE_ATTRIBUTE_READONLY`) block accidental writes through standard write opens and separate unprivileged users on POSIX, **but do not guarantee absolute OS-level immutability** against processes running under the same user account or Administrator/root privileges that can call `chmod` and modify temp files. For small POC workloads, `use_memmap=False` copies the verified snapshot into a read-only RAM buffer decoupled from any subsequent filesystem state.
- **Publisher MD5 Trust Model:** Publisher `MD5` digests from Recherche Data Gouv (`doi:10.57745/WW7TY7`) detect transfer/storage corruption and accidental substitution (`0/8` entries unverified), not chosen-prefix collision attacks by an adversary able to rewrite upstream artifacts.




