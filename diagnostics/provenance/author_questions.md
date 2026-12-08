# Author Clarification Question List — Wheat Septoria Dataset (`doi:10.57745/WVP0FJ` / *Data in Brief* 111404)

*Prepared for review only — DO NOT SEND externally.*

### 1. Crop Offsets & Annotation Coordinate Systems
1. In *Data in Brief* (`10.1016/j.dib.2025.111404`), reframed image dimensions are stated as **`1370 × 781`** (VNIR) and **`420 × 306`** (SWIR) generated in **MATLAB R2021a**, whereas all distributed SWIR `_leaf*.csv` files span `col1 ∈ [1, 307]` (**`307`** columns). Did MATLAB crop an inclusive index window `x_start : x_start + 306` (`307` pixels), and could you share the MATLAB cropping/reframing script or the per-image start/end column indices (`dc`) relative to native `.hyspex` dimensions (`1024` VNIR, `320` SWIR)?
2. For SWIR, `.jpg` previews (`320 × 420`) match `rot90(band_994nm, k=1)` (`r = 0.99934`), which reverses the horizontal `sample` axis (`320 - col1 + dc`). Were `_leaf*.csv` coordinates extracted directly from the rotated `994 nm` matrix / rotated reflectance cube rather than raw `.hyspex` orientation?
3. What segmentation method (e.g., threshold/Otsu/NDVI/manual mask) produced `_leaf*.csv`, and were ink inoculation boundary marks excluded or partially included?

### 2. Physical Leaf Identity & Longitudinal Tracking (`L1`, `L2`, `L3`)
4. Were individual plants/leaves on a given pot side (`G` or `D`) physically tagged so that `leaf1`, `leaf2`, `leaf3` identify the **exact same biological leaf** across all acquisition dates (`-1` to `20 dpi`), or were the leaves present on a given day indexed arbitrarily / top-to-bottom at each imaging session? (Several pot-sides show leaf-order rank reversals across dates, e.g. `POT21_G` at `18 dpi`, or leaf omissions like `POT33_G_L2` absent at `8 dpi` yet present at `12` and `18 dpi`.)
5. How was the destructive biomolecular sampling schedule (`4, 7, 10, 14, 17 dpi`) allocated across Pots `01..48` (`G` vs `D` sides)?

### 3. Calibration Procedure, HySpex `.hyspex` Files & Reference Data
6. Since the published paper reports dark current correction $I_d(\lambda)$ is already applied inside raw `.hyspex` files (`Number of background = 200`), can you confirm whether any non-linearity / radiometric gain (`mct320x256.ccf` / RE) correction was applied before `.hyspex` export, or whether `R(lambda) = DN_raw / DN_SRS99` was computed directly in MATLAB using pixel rows of the in-scene Spectralon `SRS99` panel?
7. What are the documented Spectralon `SRS99` panel reflectance calibration factors $R_{\text{panel}}(\lambda)$ and the intended bounding row/column coordinates used to extract $I_0(\lambda)$ from each cube?
8. In SWIR `.hdr` files, `data ignore value = 16383`, yet actual cubes contain `0` voxels at `16383` and `~0.011%` voxels at `65535`. Does `65535` represent bad/dead detector pixels or ADC saturation?
9. ENVI `.hdr` headers report camera IDs `VNIR_1024_SN00601` (`Pixelsize = 280 um`) and `SWIR_320me_SN3518` (`Pixelsize = 750 um`), whereas the *Data in Brief* text mentions `93.4/87.6 um` (VNIR) and `217 um` (SWIR) pixel sizes as well as `VNIR-1800`/`SWIR-384` in places. Can you confirm the true physical ground-sampling distance at the `21.5 cm` imaging distance?

### 4. Disease Severity & Visual Symptom Ground Truth
10. `Data_description.csv` provides a single static `Confidence level` (`1` or `2`) per `(Pot, Side, Leaf)` without date granularity, and both `Infected` (`14`) and `Non-infected` (`19`) leaves carry `Confidence level = 2`. Are date-by-date visual symptom onset dates (chlorosis, necrosis from `7 dpi`, pycnidia), percentage severity ratings, or biomolecular confirmation scores (`qPCR`/microscopy) available as a supplementary table?

### 5. Metadata Count Discrepancies (`SWIR_data.csv` vs `VNIR_data.csv`)
11. At `-1 dpi`, `SWIR_data.csv` records `Pot 13: G=1, D=2` and `Pot 25: G=3, D=2`, whereas `VNIR_data.csv` AND actual `_leaf*.csv` files inside `20210311SWIR/` both have `Pot 13: G=2, D=1` and `Pot 25: G=2, D=3` (similar `G/D` count inversions also appear at `4 dpi` and `7 dpi` on `Pot 13` and `Pot 20`). Can you confirm whether the `G` and `D` counts in `SWIR_data.csv` / `VNIR_data.csv` were inadvertently transposed for those entries?
