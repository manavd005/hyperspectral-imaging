# Final Minor Project Report — Figure & Table Index

**Project:** HyperCrop Health Intelligence (*Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping*)  
**Deliverables:** [`FINAL_MINOR_PROJECT_REPORT.pdf`](FINAL_MINOR_PROJECT_REPORT.pdf) (`26` pages) | [`FINAL_MINOR_PROJECT_REPORT.docx`](FINAL_MINOR_PROJECT_REPORT.docx)

---

## 1. Figures (`13 / 13` Embedded and Verified)

| Figure | Source Image File | Report Section | PDF Page | Caption Summary |
| :---: | :--- | :--- | :---: | :--- |
| **Fig. 1** | [`diagrams/fig1_system_architecture.png`](diagrams/fig1_system_architecture.png) | Ch. 13 Architecture | `11` | Modular architecture across `src/`, `datasets/grapevine_poc/`, `scripts/`, `app.py`, and verification layers. |
| **Fig. 2** | [`diagrams/fig2_end_to_end_workflow.png`](diagrams/fig2_end_to_end_workflow.png) | Ch. 13 Architecture | `12` | End-to-end processing & scientific safeguard pipeline (MD5 snapshot -> 204-band QC -> dual masks -> indices -> Streamlit & 7F prep). |
| **Fig. 3** | [`diagrams/fig3_segmentation_precedence.png`](diagrams/fig3_segmentation_precedence.png) | Ch. 17 Inclusive Mask | `16` | 7-class mutually-exclusive pixel precedence combining conservative core (`7E+R3`) with multi-cue inclusive extension (`7E-R2`). |
| **Fig. 4** | [`../final_application/screenshots/Fdga1_single_01_overview_4views.png`](../final_application/screenshots/Fdga1_single_01_overview_4views.png) | Ch. 19 Streamlit UI | `20` | `Fdga1` Section B Overview (`app.py`): Visible RGB (`663.8/548.5/449.4 nm`), CIR (`798.8/663.8/548.5 nm`), Conservative (`26.34%`), Inclusive (`26.44%`). |
| **Fig. 5** | [`../final_application/screenshots/Fdga1_single_02_comparison_3views.png`](../final_application/screenshots/Fdga1_single_02_comparison_3views.png) | Ch. 19 Streamlit UI | `20` | `Fdga1` Section B Conservative vs. Inclusive Comparison (`+266` recovered px, magenta specular glare overlay on RGB). |
| **Fig. 6** | [`../final_application/screenshots/Noga1_single_01_overview_4views.png`](../final_application/screenshots/Noga1_single_01_overview_4views.png) | Ch. 19 Streamlit UI | `20` | Sample-switched `Noga1` Section B Overview demonstrating red anthocyanin blotch censoring in conservative vs. `+3,006 px` inclusive recovery. |
| **Fig. 7** | [`../final_application/screenshots/Noga1_single_02_comparison_3views.png`](../final_application/screenshots/Noga1_single_02_comparison_3views.png) | Ch. 19 Streamlit UI | `21` | `Noga1` Section B Comparison highlighting cyan recovered tissue (`1,154` holes + `1,852` lobes) and purple internal leaf-fold shadows (`710 px`). |
| **Fig. 8** | [`../final_application/screenshots/Fdga1_single_03_vegetation_indices_5.png`](../final_application/screenshots/Fdga1_single_03_vegetation_indices_5.png) | Ch. 19 Streamlit UI | `21` | `Fdga1` Section C 5 Vegetation Indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`; `NDWI` 1240 nm omitted). |
| **Fig. 9** | [`../final_application/screenshots/Noga1_single_03_vegetation_indices_5.png`](../final_application/screenshots/Noga1_single_03_vegetation_indices_5.png) | Ch. 19 Streamlit UI | `21` | `Noga1` Section C 5 Vegetation Indices confirming pigment and red-edge contrast across the water-stressed blade. |
| **Fig. 10** | [`../final_application/screenshots/Fdga1_single_04_selection_location_rgb.png`](../final_application/screenshots/Fdga1_single_04_selection_location_rgb.png) | Ch. 19 Streamlit UI | `22` | `Fdga1` Section D Single-Pixel crosshair at `(col=256, row=256)` on Visible RGB. |
| **Fig. 11** | [`../final_application/screenshots/Fdga1_single_05_spectral_curve.png`](../final_application/screenshots/Fdga1_single_05_spectral_curve.png) | Ch. 19 Streamlit UI | `22` | `Fdga1` Section D Single-Pixel 204-band reflectance curve (`397.32–1003.58 nm`) with low-SNR edge highlighting (`<406 nm`, `>=985 nm`). |
| **Fig. 12** | [`../final_application/screenshots/Fdga1_roi_04_selection_location_rgb.png`](../final_application/screenshots/Fdga1_roi_04_selection_location_rgb.png) | Ch. 19 Streamlit UI | `23` | `Fdga1` Section D Rectangular ROI selection box (`cols [180, 230)`, `rows [180, 230)`, `2,500 px`) on Visible RGB. |
| **Fig. 13** | [`../final_application/screenshots/Fdga1_roi_05_spectral_curve.png`](../final_application/screenshots/Fdga1_roi_05_spectral_curve.png) | Ch. 19 Streamlit UI | `23` | `Fdga1` Section D Rectangular ROI mean reflectance curve and 25th–75th percentile IQR band across `2,500 px`. |

---

## 2. Tables (`11 / 11` Data Tables Verified)

| Table | Report Section | PDF Page | Title |
| :---: | :--- | :---: | :--- |
| **Table 1** | Ch. 11 Dataset Description | `9` | Approved 8-Sample Grapevine Hyperspectral POC Inventory (`DOI: 10.57745/WW7TY7`, Acquired `2020-09-10`) |
| **Table 2** | Ch. 12 Tech Stack | `10` | System Requirements and Verified Runtime Software Stack (`macOS`, `Python 3.13.1`) |
| **Table 3** | Ch. 13 Architecture | `12` | Implemented Repository Modules and Responsibilities |
| **Table 4** | Ch. 14 Preprocessing & QC | `13` | Task 7D Whole-Scene Radiometric Quality Summary Across All 8 Grapevine Cubes |
| **Table 5** | Ch. 15 Vegetation Indices | `14` | Spectral Vegetation Index Specification and Specim IQ Wavelength Selection (`±20.0 nm` Tolerance) |
| **Table 6** | Ch. 16 Conservative Mask | `15` | Conservative 5-Class Mask (`Task 7E + Task 7E-R2-R3 Finite Guard`) Summary Across All 8 Cubes |
| **Table 7** | Ch. 16 Conservative Mask | `16` | Specular Glare Assessment and NIR Mean Sensitivity (`candidate_leaf_all` vs. `Excl. Glare`) |
| **Table 8** | Ch. 17 Inclusive Mask | `17` | Inclusive 7-Class Mask (`Task 7E-R2`) Extension, Internal Shadow, and 8-Connectivity Breakdown |
| **Table 9** | Ch. 18 Spectral Observations | `18` | Leaf-Level Spectral Reflectance (`798.77 nm`) and Vegetation Index Means (`Conservative → Inclusive`) |
| **Table 10** | Ch. 18 Spectral Observations | `19` | Manual Polygon Annotation Protocol Preparation & Hardening Milestones (`Tasks 7F – 7F-R4`) |
| **Table 11** | Ch. 20 Testing & Results | `24` | Automated Software Regression Suite and All-8-Sample `AppTest` Verification Results |
