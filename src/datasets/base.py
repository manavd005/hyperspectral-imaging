"""
Base Dataset Abstractions, Provenance Metadata, and HybridSN Compatibility Audit (TASK 6).

Defines standardized containers for genuine labelled agricultural hyperspectral
datasets while preserving original wavelengths, radiometric status, biological
grouping identifiers, and spatial-spectral compatibility checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.data.cube import HyperspectralCube
from src.datasets.label_schema import LabelGranularity, LabelSchema


class DatasetStatus(str, Enum):
    NOT_PRESENT_LOCALLY = "not_present_locally"
    AWAITING_FORMAT_VERIFICATION = "awaiting_format_verification"
    PARTIAL_OR_UNVERIFIED = "partial_or_unverified"
    READY = "ready"
    INVALID = "invalid"


@dataclass
class DatasetProvenance:
    """Comprehensive metadata record for an agricultural hyperspectral dataset."""

    dataset_id: str
    name: str
    doi: str
    repository_url: str
    license_name: str
    citation: str
    crop_species: str
    experimental_conditions: str
    sensor_methodology: str
    spectral_range_nm: str
    number_of_bands_note: str
    wavelength_metadata_format: str
    image_format: str
    image_dimensions_note: str
    expected_sample_count_note: str
    label_types: List[LabelGranularity]
    annotation_structure_note: str
    available_classes: List[str]
    grouping_identifiers: List[str]
    expected_local_dir: str
    architecture_compatibility_note: str
    is_synthetic: bool = False
    associated_publication_doi: str = ""
    download_instructions: List[str] = field(default_factory=list)


@dataclass
class SampleRecord:
    """Single labelled biological observation or image record in a dataset."""

    sample_id: str
    label: Optional[str]
    label_granularity: LabelGranularity
    source_image_id: str = ""
    leaf_id: Optional[str] = None
    plant_id: Optional[str] = None
    genotype: Optional[str] = None
    treatment: Optional[str] = None
    acquisition_date: Optional[str] = None
    days_post_inoculation: Optional[float] = None
    is_pre_symptomatic: Optional[bool] = None
    file_path: Optional[str] = None
    spectral_range: str = ""  # e.g. "VNIR", "SWIR", "VNIR+SWIR"
    radiometric_status: str = "Unknown"
    spatial_shape: Optional[Tuple[int, int]] = None  # (height, width)
    num_bands: Optional[int] = None
    wavelengths_nm: Optional[np.ndarray] = None
    spatial_patch_bounds: Optional[Tuple[int, int, int, int]] = None  # (r0, r1, c0, c1) if ROI-localized
    cube: Optional[HyperspectralCube] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def biological_group_id(self) -> str:
        """Primary biological grouping key preventing repeated-observation leakage."""
        if self.leaf_id and str(self.leaf_id).strip():
            return f"leaf:{str(self.leaf_id).strip()}"
        if self.plant_id and str(self.plant_id).strip():
            return f"plant:{str(self.plant_id).strip()}"
        if self.source_image_id and str(self.source_image_id).strip():
            return f"image:{str(self.source_image_id).strip()}"
        return f"sample:{self.sample_id}"


@dataclass
class HybridSNCompatibilityReport:
    """Scientific assessment of whether a dataset genuinely supports HybridSN."""

    dataset_id: str
    is_compatible: bool
    readiness_status: str  # "Compatible (Conditional on Download/Leaf-Masking)", "Incompatible Directly", "Compatible"
    has_spatial_spectral_cubes: bool
    has_contiguous_spectral_bands: bool
    has_reliable_wavelengths: bool
    supports_spatial_patches: bool
    label_mapping_strategy: str
    sufficient_independent_samples: bool
    acquisition_conditions_suitable: bool
    min_recommended_patch_size: int = 11
    blocking_reasons: List[str] = field(default_factory=list)
    scientific_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "is_compatible": self.is_compatible,
            "readiness_status": self.readiness_status,
            "has_spatial_spectral_cubes": self.has_spatial_spectral_cubes,
            "has_contiguous_spectral_bands": self.has_contiguous_spectral_bands,
            "has_reliable_wavelengths": self.has_reliable_wavelengths,
            "supports_spatial_patches": self.supports_spatial_patches,
            "label_mapping_strategy": self.label_mapping_strategy,
            "sufficient_independent_samples": self.sufficient_independent_samples,
            "acquisition_conditions_suitable": self.acquisition_conditions_suitable,
            "blocking_reasons": list(self.blocking_reasons),
            "scientific_notes": list(self.scientific_notes),
        }


@dataclass
class LocalDirectoryAudit:
    """Outcome of inspecting a local directory for downloaded dataset files."""

    dataset_id: str
    expected_dir: str
    exists: bool
    status: DatasetStatus
    total_files_found: int = 0
    file_extension_counts: Dict[str, int] = field(default_factory=dict)
    csv_files: List[str] = field(default_factory=list)
    csv_headers_preview: Dict[str, List[str]] = field(default_factory=dict)
    hdr_files: List[str] = field(default_factory=list)
    hdr_metadata_preview: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    missing_requirements: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class LabelledDataset:
    """Standardized container for a validated agricultural hyperspectral dataset."""

    provenance: DatasetProvenance
    label_schema: LabelSchema
    records: List[SampleRecord]
    status: DatasetStatus = DatasetStatus.READY
    directory_audit: Optional[LocalDirectoryAudit] = None
    hybridsn_compatibility: Optional[HybridSNCompatibilityReport] = None

    def __post_init__(self) -> None:
        if self.provenance.is_synthetic:
            raise ValueError(
                "LabelledDataset is reserved for genuine labelled agricultural datasets; "
                "synthetic demonstration data must be kept strictly separate."
            )

    @property
    def n_samples(self) -> int:
        return len(self.records)

    def class_distribution(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for rec in self.records:
            key = str(rec.label) if rec.label is not None and str(rec.label).strip() else "<MISSING>"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def group_summary(self) -> Dict[str, Any]:
        leaf_ids = {r.leaf_id for r in self.records if r.leaf_id}
        plant_ids = {r.plant_id for r in self.records if r.plant_id}
        genotypes = sorted({r.genotype for r in self.records if r.genotype})
        dates = sorted({r.acquisition_date for r in self.records if r.acquisition_date})
        images = {r.source_image_id for r in self.records if r.source_image_id}
        bio_groups = {r.biological_group_id for r in self.records}
        return {
            "total_records": len(self.records),
            "unique_biological_groups": len(bio_groups),
            "unique_leaves": len(leaf_ids),
            "unique_plants": len(plant_ids),
            "unique_source_images": len(images),
            "genotypes": genotypes,
            "acquisition_dates_count": len(dates),
            "acquisition_dates": dates,
            "repeated_observation_groups": max(0, len(self.records) - len(bio_groups)),
        }

    def to_dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame(
                columns=[
                    "sample_id",
                    "label",
                    "label_granularity",
                    "biological_group_id",
                    "leaf_id",
                    "plant_id",
                    "genotype",
                    "treatment",
                    "acquisition_date",
                    "days_post_inoculation",
                    "source_image_id",
                    "radiometric_status",
                ]
            )
        return pd.DataFrame(
            [
                {
                    "sample_id": r.sample_id,
                    "label": r.label,
                    "label_granularity": r.label_granularity.value,
                    "biological_group_id": r.biological_group_id,
                    "leaf_id": r.leaf_id,
                    "plant_id": r.plant_id,
                    "genotype": r.genotype,
                    "treatment": r.treatment,
                    "acquisition_date": r.acquisition_date,
                    "days_post_inoculation": r.days_post_inoculation,
                    "source_image_id": r.source_image_id,
                    "radiometric_status": r.radiometric_status,
                }
                for r in self.records
            ]
        )


def assess_hybridsn_compatibility(
    dataset: Optional[LabelledDataset] = None,
    provenance: Optional[DatasetProvenance] = None,
    min_contiguous_bands: int = 30,
    min_patch_size: int = 11,
    min_independent_groups: int = 20,
) -> HybridSNCompatibilityReport:
    """Evaluate whether a dataset satisfies HybridSN 3D-2D CNN requirements.

    Checks genuine spatial-spectral cube availability, contiguous bands,
    wavelength metadata, spatial patch support, defensible label mapping,
    and biological independence.
    """
    if dataset is None and provenance is None:
        raise ValueError("Either `dataset` or `provenance` must be provided.")

    ds_id = dataset.provenance.dataset_id if dataset is not None else provenance.dataset_id  # type: ignore[union-attr]
    blocking: List[str] = []
    notes: List[str] = []

    if dataset is None or dataset.n_samples == 0:
        blocking.append("Dataset records are not loaded locally; physical cube shapes and headers have not been verified on disk.")
        return HybridSNCompatibilityReport(
            dataset_id=ds_id,
            is_compatible=False,
            readiness_status="Not Loaded Locally (Pending Download Audit)",
            has_spatial_spectral_cubes=False,
            has_contiguous_spectral_bands=False,
            has_reliable_wavelengths=False,
            supports_spatial_patches=False,
            label_mapping_strategy="Unverified until dataset files are inspected locally.",
            sufficient_independent_samples=False,
            acquisition_conditions_suitable=False,
            min_recommended_patch_size=min_patch_size,
            blocking_reasons=blocking,
            scientific_notes=notes,
        )

    records = dataset.records
    records_with_cubes = [r for r in records if r.cube is not None or (r.spatial_shape is not None and r.num_bands is not None)]
    has_cubes = len(records_with_cubes) == len(records) and len(records) > 0
    if not has_cubes:
        blocking.append("Not all records provide 3D spatial-spectral cube dimensions.")

    band_counts = [
        r.cube.bands if r.cube is not None else r.num_bands
        for r in records
        if (r.cube is not None or r.num_bands is not None)
    ]
    has_contiguous = bool(band_counts) and min(band_counts) >= min_contiguous_bands
    if not has_contiguous:
        blocking.append(
            f"HybridSN requires contiguous hyperspectral bands (recommended >= {min_contiguous_bands}); "
            f"minimum observed is {min(band_counts) if band_counts else 0}."
        )

    has_wls = all(
        (r.cube is not None and r.cube.has_wavelengths) or (r.wavelengths_nm is not None and len(r.wavelengths_nm) > 0)
        for r in records
    )
    if not has_wls:
        blocking.append("One or more records lack reliable wavelength metadata.")

    shapes = [
        (r.cube.height, r.cube.width) if r.cube is not None else r.spatial_shape
        for r in records
        if (r.cube is not None or r.spatial_shape is not None)
    ]
    supports_patches = bool(shapes) and all(h >= min_patch_size and w >= min_patch_size for h, w in shapes)
    if not supports_patches:
        blocking.append(
            f"Spatial dimensions do not support {min_patch_size}x{min_patch_size} patches across all records."
        )

    granularities = {r.label_granularity for r in records}
    if granularities == {LabelGranularity.PIXEL_LEVEL}:
        mapping_strategy = "Direct pixel-center patch extraction around ground-truth labelled pixels."
    elif LabelGranularity.LEAF_LEVEL in granularities:
        mapping_strategy = (
            "Leaf-level patch-labeling strategy: extract patches strictly inside verified leaf ROI masks "
            "and inherit the biological leaf label; group all patches from the same leaf_id/source_image_id "
            "into the same train/val/test split. Do NOT fabricate pixel-level disease lesion masks."
        )
        notes.append(
            "Labels are leaf-level rather than pixel-level lesion masks; patches from the same leaf "
            "must stay together in splitting to avoid spatial/biological leakage."
        )
    else:
        mapping_strategy = (
            f"Coarse ({', '.join(g.value for g in granularities)}) labels cannot be mapped directly to "
            "pixel-level HybridSN patches without verified spatial segmentation."
        )
        blocking.append("Label granularity is too coarse for pixel-level or leaf-level HybridSN patch supervision.")

    bio_groups = {r.biological_group_id for r in records}
    sufficient_groups = len(bio_groups) >= min_independent_groups
    if not sufficient_groups:
        blocking.append(
            f"Insufficient independent biological groups ({len(bio_groups)} found; >= {min_independent_groups} recommended)."
        )

    is_compat = len(blocking) == 0
    return HybridSNCompatibilityReport(
        dataset_id=ds_id,
        is_compatible=is_compat,
        readiness_status="Compatible" if is_compat else "Incompatible / Blocked",
        has_spatial_spectral_cubes=has_cubes,
        has_contiguous_spectral_bands=has_contiguous,
        has_reliable_wavelengths=has_wls,
        supports_spatial_patches=supports_patches,
        label_mapping_strategy=mapping_strategy,
        sufficient_independent_samples=sufficient_groups,
        acquisition_conditions_suitable=True,
        min_recommended_patch_size=min_patch_size,
        blocking_reasons=blocking,
        scientific_notes=notes,
    )
