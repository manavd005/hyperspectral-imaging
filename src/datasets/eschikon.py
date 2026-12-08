"""
Eschikon Plant Stress Phenotyping Dataset Adapter & Audit (TASK 6 — Dataset B).

Dataset:
    Eschikon Plant Stress Phenotyping Dataset (ETH Zurich).
DOI:
    https://doi.org/10.3929/ethz-c-000788562
Repository:
    https://www.research-collection.ethz.ch/entities/researchdata/5b9655e3-ce8b-49e8-91de-7821c91a371d
Associated Publication:
    Khanna et al. (2019), "A spatio-temporal-spectral framework for plant stress phenotyping",
    Plant Methods.

SCIENTIFIC & ARCHITECTURAL COMPATIBILITY NOTE:
    This dataset uses a 25-band 5x5 mosaic snapshot camera (XIMEA MQ022HG-IM-SM5X5-NIR)
    plus fused .mat 3D spectral point clouds, RGB, IR stereo pairs, SPAD, and biomass logs
    with box/treatment-level labels. It is NOT directly compatible with the standard
    contiguous hyperspectral cube loader or HybridSN out-of-the-box and is documented
    here as a separate multimodal / auxiliary research dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.datasets.annotations import inspect_annotation_csv
from src.datasets.base import (
    DatasetProvenance,
    DatasetStatus,
    HybridSNCompatibilityReport,
    LocalDirectoryAudit,
)
from src.datasets.label_schema import LabelGranularity


DEFAULT_ESCHIKON_DIR = "datasets/eschikon"

EXPECTED_ESCHIKON_STRUCTURE = """datasets/eschikon/
├── metadata/                  # Treatment logs, SPAD, box weight/soil moisture, biomass CSV/tables
├── multispectral/             # XIMEA 25-band 5x5 snapshot mosaic imagery (~600–950 nm)
├── point_clouds/              # Fused .mat 3D spectral point clouds (X, Y, Z, RGB, spectral bands)
└── rgb_and_stereo_ir/         # Biweekly RGB & infrared stereo image pairs"""


def get_eschikon_provenance(
    local_dir: str = DEFAULT_ESCHIKON_DIR,
) -> DatasetProvenance:
    """Return verified public metadata for the Eschikon Plant Stress Phenotyping Dataset."""
    return DatasetProvenance(
        dataset_id="eschikon",
        name="Eschikon Plant Stress Phenotyping Dataset",
        doi="10.3929/ethz-c-000788562",
        repository_url="https://www.research-collection.ethz.ch/entities/researchdata/5b9655e3-ce8b-49e8-91de-7821c91a371d",
        license_name="Non-commercial academic use permitted under ETH Research Collection stated rights",
        citation=(
            "Khanna, R., Schmid, L., Walter, A., Nieto, J., Siegwart, R., & Liebisch, F. (2019). "
            "Eschikon Plant Stress Phenotyping Dataset. ETH Zurich Research Collection. "
            "DOI: 10.3929/ethz-c-000788562. Associated paper: Plant Methods (2019)."
        ),
        crop_species="Sugar beet (Beta vulgaris)",
        experimental_conditions=(
            "Controlled indoor/greenhouse cultivation boxes (~40 x 20 x 15.5 cm) subjected to "
            "drought, nitrogen fertilization, and weed-pressure treatments over ~2 months."
        ),
        sensor_methodology=(
            "Multimodal acquisition: XIMEA MQ022HG-IM-SM5X5-NIR 25-band snapshot mosaic camera, "
            "RGB camera, stereo IR depth pairs, fused 3D spectral point clouds, SPAD, and biomass logs."
        ),
        spectral_range_nm="~600–950 nm (effectively ~600–875 nm after optical filtering; snapshot 5x5 Fabry-Perot mosaic)",
        number_of_bands_note="25 discrete multispectral/snapshot channels (NOT dense contiguous VNIR-SWIR hyperspectral cubes).",
        wavelength_metadata_format="Sensor calibration / dataset documentation & .mat structures (verify on download)",
        image_format="Multimodal: snapshot mosaic images, RGB, stereo IR, .mat spectral point clouds, and tabular logs",
        image_dimensions_note="Verify exact mosaic demosaiced dimensions and point-cloud sizes upon local download.",
        expected_sample_count_note="Biweekly acquisitions over 2 months across cultivation boxes (verify exact count locally).",
        label_types=[LabelGranularity.TREATMENT_LEVEL, LabelGranularity.PLANT_LEVEL, LabelGranularity.TIME_POINT_STAGE],
        annotation_structure_note=(
            "Box/treatment-level stress regimes (drought, nitrogen, weed) plus SPAD chlorophyll readings, "
            "box weight/soil moisture, environmental logs, and destructive final biomass."
        ),
        available_classes=["control", "drought", "nitrogen_stress", "weed_stress", "combined_stress"],
        grouping_identifiers=["box_id", "treatment", "acquisition_date"],
        expected_local_dir=local_dir,
        architecture_compatibility_note=(
            "NOT directly compatible with the existing GeoTIFF HyperspectralCube loader or HybridSN; "
            "requires dedicated 5x5 snapshot demosaicing and .mat 3D spectral point-cloud adapters. "
            "Recommended as a separate multimodal/auxiliary research dataset."
        ),
        is_synthetic=False,
        download_instructions=[
            "Download dataset archive from ETH Research Collection: https://doi.org/10.3929/ethz-c-000788562",
            f"Extract multimodal files (.mat point clouds, multispectral images, treatment/SPAD/biomass tables) into `{local_dir}/`.",
            "Inspect actual .mat struct keys and CSV headers before implementing a dedicated multimodal adapter.",
        ],
    )


def audit_eschikon_directory(
    root_dir: str | Path = DEFAULT_ESCHIKON_DIR,
) -> LocalDirectoryAudit:
    """Inspect local Eschikon dataset directory without fabricating missing data."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return LocalDirectoryAudit(
            dataset_id="eschikon",
            expected_dir=str(root),
            exists=False,
            status=DatasetStatus.NOT_PRESENT_LOCALLY,
            missing_requirements=[
                f"Directory `{root}` does not exist locally.",
                "Download multimodal files (.mat point clouds, snapshot imagery, treatment/SPAD/biomass logs) from DOI 10.3929/ethz-c-000788562.",
            ],
            notes=[
                "Dataset has not been downloaded into the project workspace yet.",
                "Requires a dedicated multimodal/.mat adapter rather than the standard TIFF HyperspectralCube loader.",
            ],
        )

    files = [p for p in root.rglob("*") if p.is_file()]
    if not files:
        return LocalDirectoryAudit(
            dataset_id="eschikon",
            expected_dir=str(root),
            exists=True,
            status=DatasetStatus.NOT_PRESENT_LOCALLY,
            total_files_found=0,
            missing_requirements=[f"Directory `{root}` exists but contains 0 files."],
        )

    ext_counts: Dict[str, int] = {}
    csv_files: List[str] = []
    for p in sorted(files):
        ext = p.suffix.lower() or "<no_ext>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
        if ext == ".csv":
            csv_files.append(str(p))

    csv_previews: Dict[str, List[str]] = {}
    for cp in csv_files[:10]:
        insp = inspect_annotation_csv(cp, preview_rows=2)
        if insp.columns:
            csv_previews[cp] = insp.columns

    return LocalDirectoryAudit(
        dataset_id="eschikon",
        expected_dir=str(root),
        exists=True,
        status=DatasetStatus.AWAITING_FORMAT_VERIFICATION,
        total_files_found=len(files),
        file_extension_counts=ext_counts,
        csv_files=csv_files,
        csv_headers_preview=csv_previews,
        notes=[
            f"Found {len(files)} file(s): {ext_counts}.",
            "Inspect .mat point-cloud keys and CSV tables before implementing multimodal adapter.",
        ],
    )


def assess_eschikon_public_compatibility() -> HybridSNCompatibilityReport:
    """Assess HybridSN compatibility for Eschikon based on its documented multimodal format."""
    return HybridSNCompatibilityReport(
        dataset_id="eschikon",
        is_compatible=False,
        readiness_status="Not Directly Compatible with HybridSN (Multimodal / Auxiliary Dataset)",
        has_spatial_spectral_cubes=False,
        has_contiguous_spectral_bands=False,
        has_reliable_wavelengths=True,
        supports_spatial_patches=False,
        label_mapping_strategy=(
            "Box/treatment-level labels + SPAD/biomass targets; cannot be converted to pixel-level "
            "HybridSN crop-disease patches without forcing incompatible multimodal point clouds into 2D/3D cubes."
        ),
        sufficient_independent_samples=False,
        acquisition_conditions_suitable=True,
        blocking_reasons=[
            "25-band 5x5 mosaic snapshot multispectral camera (~600–950 nm) lacks dense contiguous VNIR-SWIR hyperspectral bands and visible blue/green (<600 nm) coverage.",
            "Processed spectral data are distributed as .mat 3D point clouds fused from stereo IR + RGB + snapshot mosaic rather than standard 3D hyperspectral cubes.",
            "Labels are cultivation-box/treatment-level stress regimes and physiological measurements (SPAD, biomass) rather than pixel/leaf disease classes.",
        ],
        scientific_notes=[
            "Suitable as an auxiliary multimodal stress-phenotyping dataset (drought/nitrogen/weed) with a dedicated point-cloud/tabular adapter.",
        ],
    )


def load_eschikon_dataset(*args: Any, **kwargs: Any) -> Any:
    """Entry point guarded until actual Eschikon files are present and inspected."""
    root_dir = kwargs.get("root_dir", DEFAULT_ESCHIKON_DIR)
    audit = audit_eschikon_directory(root_dir)
    if audit.status == DatasetStatus.NOT_PRESENT_LOCALLY:
        raise FileNotFoundError(
            f"Eschikon dataset not found in '{root_dir}'. "
            "Download files from https://doi.org/10.3929/ethz-c-000788562 before inspecting .mat and CSV schemas."
        )
    raise NotImplementedError(
        "Eschikon requires a dedicated multimodal (.mat spectral point cloud + mosaic) adapter "
        "verified against local file structures."
    )
