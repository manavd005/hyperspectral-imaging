"""
Wheat Septoria Hyperspectral Dataset Adapter, Integrity Audit & Loader (TASK 6 / 6.1).

Dataset:
    Early detection of Septoria infection on wheat leaves using hyperspectral imaging data.
DOI:
    https://doi.org/10.57745/WVP0FJ
Repository:
    https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ
Associated Data Descriptor:
    Latchoumane et al. (2025), Data in Brief, DOI: 10.1016/j.dib.2025.111404

SCIENTIFIC & INTEGRITY POLICY:
    - Raw DN (.hyspex uint16) values are NOT calibrated reflectance.
    - Preview .jpg files are NEVER loaded as hyperspectral inputs.
    - Never infer disease/treatment status from folder names or NDVI.
    - Crop offsets in leaf ROI CSVs remain PARTIALLY_VERIFIED (VNIR ~95-120 px, SWIR -13..0 px):
      do not silently apply a universal fixed offset or fabricate coordinates.
    - Never classify corrupted, missing, zero-filled, or misplaced groups as valid samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.data.cube import HyperspectralCube
from src.data.envi_loader import load_envi_cube, parse_envi_header
from src.datasets.annotations import inspect_annotation_csv
from src.datasets.base import (
    DatasetProvenance,
    DatasetStatus,
    HybridSNCompatibilityReport,
    LabelledDataset,
    LocalDirectoryAudit,
    SampleRecord,
    assess_hybridsn_compatibility,
)
from src.datasets.label_schema import LabelGranularity, create_wheat_septoria_candidate_schema
from src.datasets.wheat_septoria_coordinates import (
    CoordinateTransformConfig,
    CoordinateTransformMode,
    LeafCoordinateMappingResult,
    VerificationStatus,
    create_swir_transform_config,
    create_vnir_transform_config,
    map_group_leaf_coordinates,
    parse_leaf_coordinate_csv,
)
from src.datasets.wheat_septoria_integrity import (
    GroupIntegrityRecord,
    WheatSeptoriaIntegrityReport,
    audit_wheat_septoria_integrity,
)

DEFAULT_WHEAT_SEPTORIA_DIR = "datasets/wheat_septoria"
REAL_WHEAT_SEPTORIA_DIR = os.environ.get("WHEAT_SEPTORIA_DATA_DIR", "minor project data")

EXPECTED_WHEAT_SEPTORIA_STRUCTURE = """minor project data/
├── dataverse_files/Data annotation/
│   ├── Data_description.csv       # Pot, Side, Leaf, Genotype, Treatment, Confidence level
│   ├── VNIR_data.csv              # Leaf count matrix across 18 dpi (-1..20)
│   └── SWIR_data.csv              # Leaf count matrix across 18 dpi (-1..20)
├── 20210311VNIR/                  # HySpex VNIR groups 01_G..48_D (.hdr, .hyspex, .jpg, _leaf*.csv)
└── 20210311SWIR/                  # HySpex SWIR groups 01_G..48_D (.hdr, .hyspex, .jpg, _leaf*.csv)"""


@dataclass
class RejectedWheatSeptoriaSample:
    """Audit trail entry for any group or leaf excluded from Dataset records."""

    sensor: str
    group_id: str
    leaf_num: Optional[int]
    stage: str  # 'integrity' or 'coordinate_qc'
    reason: str


@dataclass
class WheatSeptoriaLoadReport:
    """Structured summary produced alongside LabelledDataset when loading real data."""

    root_dir: str
    sensors_requested: List[str]
    dpi: Optional[int]
    integrity_report: WheatSeptoriaIntegrityReport
    included_record_count: int
    rejected_samples: List[RejectedWheatSeptoriaSample] = field(default_factory=list)
    mapping_status_counts: Dict[str, int] = field(default_factory=dict)
    vnir_transform_mode: str = CoordinateTransformMode.DIAGNOSTIC_ONLY.value
    swir_transform_mode: str = CoordinateTransformMode.DIAGNOSTIC_ONLY.value

    def summary(self) -> Dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "sensors_requested": list(self.sensors_requested),
            "dpi": self.dpi,
            "included_records": self.included_record_count,
            "rejected_count": len(self.rejected_samples),
            "mapping_status_counts": dict(self.mapping_status_counts),
            "vnir_transform_mode": self.vnir_transform_mode,
            "swir_transform_mode": self.swir_transform_mode,
            "integrity": self.integrity_report.summary(),
        }


def get_wheat_septoria_provenance(
    local_dir: str = DEFAULT_WHEAT_SEPTORIA_DIR,
) -> DatasetProvenance:
    """Return verified public metadata for the Wheat Septoria Hyperspectral Dataset."""
    return DatasetProvenance(
        dataset_id="wheat_septoria",
        name="Early detection of Septoria infection on wheat leaves using hyperspectral imaging data",
        doi="10.57745/WVP0FJ",
        repository_url="https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ",
        associated_publication_doi="10.1016/j.dib.2025.111404",
        license_name="Etalab Open License 2.0 (verify exact license tag on repository landing page)",
        citation=(
            "Latchoumane, L., Ecarnot, M., Bendoula, R., Roger, J.-M., Mas-Garcia, S., "
            "Villesseche, H., Tavernier, F., Ryckewaert, P., Gorretta, N., Roumet, P., & Ballini, E. "
            "(2024/2025). Early detection of Zymoseptoria tritici infection on wheat leaves using "
            "hyperspectral imaging data. Recherche Data Gouv / Data in Brief. "
            "DOI: 10.57745/WVP0FJ; Article DOI: 10.1016/j.dib.2025.111404."
        ),
        crop_species="Durum wheat (Triticum turgidum subsp. durum); genotypes EPO_67 and EPO_68",
        experimental_conditions=(
            "Controlled conditions; healthy control leaves (Non-infected) vs. leaves inoculated with "
            "Zymoseptoria tritici (Infected) across 18 acquisition dates (-1 to 20 dpi). Local subset holds 2021-03-11 (-1 dpi)."
        ),
        sensor_methodology=(
            "Dual push-broom hyperspectral imaging (HySpex VNIR_1024_SN00601 and SWIR_320me_SN3518)."
        ),
        spectral_range_nm="VNIR: 411.36–993.17 nm (216 bands); SWIR: 964.18–2494.39 nm (256 bands)",
        number_of_bands_note="VNIR: 216 bands (1370x1024, uint16 BIL, header 3,547,136B); SWIR: 256 bands (420x320, uint16 BIL, header 1,974,272B).",
        wavelength_metadata_format="ENVI-style .hdr header files (`wavelength = {...}`) and semicolon-delimited .csv metadata",
        image_format=".hyspex binary cubes paired with .hdr headers, .jpg previews (never hyperspectral), and _leaf*.csv coordinate maps",
        image_dimensions_note="Native cube shapes verified: VNIR (1370, 1024, 216), SWIR (420, 320, 256). Leaf CSVs use cropped coordinates (781 VNIR / 307 SWIR cols).",
        expected_sample_count_note="Full repository: ~1,175 images / 3,326 leaves across 18 dates. Local 2021-03-11 acquisition covers 96 pot-side groups per sensor.",
        label_types=[LabelGranularity.LEAF_LEVEL, LabelGranularity.TIME_POINT_STAGE],
        annotation_structure_note=(
            "Data_description.csv links (Pot, Side, Leaf) to Genotype, Treatment, and symptom Confidence level; "
            "VNIR_data.csv / SWIR_data.csv track leaf counts by dpi; _leaf*.csv store cropped pixel coordinates (PARTIALLY_VERIFIED crop offsets)."
        ),
        available_classes=["healthy", "infected"],
        grouping_identifiers=["leaf_id", "plant_id", "pot_id", "genotype", "acquisition_date", "days_post_inoculation", "source_image_id"],
        expected_local_dir=local_dir,
        architecture_compatibility_note=(
            "Loaded into standardized HyperspectralCube(lines, samples, bands) via ENVI BIL memmap loader. "
            "Preserves Raw DN status; leaf ROI crop offsets remain PARTIALLY_VERIFIED."
        ),
        is_synthetic=False,
        download_instructions=[
            "Download dataset files from Recherche Data Gouv: https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ",
            f"Extract Data annotation CSVs and VNIR/SWIR acquisition folders into `{local_dir}/`.",
            "Run dataset integrity & coordinate QC audit before any downstream ML extraction.",
        ],
    )


def parse_envi_hdr(hdr_path: str | Path) -> Dict[str, Any]:
    """Parse key metadata fields (samples, lines, bands, wavelengths) from an ENVI .hdr file."""
    hdr = parse_envi_header(hdr_path)
    return hdr.to_summary_dict()


def audit_wheat_septoria_directory(
    root_dir: str | Path = DEFAULT_WHEAT_SEPTORIA_DIR,
) -> LocalDirectoryAudit:
    """Inspect local Wheat Septoria dataset directory without fabricating missing data."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return LocalDirectoryAudit(
            dataset_id="wheat_septoria",
            expected_dir=str(root),
            exists=False,
            status=DatasetStatus.NOT_PRESENT_LOCALLY,
            missing_requirements=[
                f"Directory `{root}` does not exist locally.",
                "Download .csv metadata, pixel position maps, and VNIR/SWIR .hyspex + .hdr files from DOI 10.57745/WVP0FJ.",
            ],
            notes=[
                "Dataset has not been downloaded into the project workspace yet.",
                "Format-specific .hyspex/CSV parsing requires valid local files.",
            ],
        )

    files = [p for p in root.rglob("*") if p.is_file()]
    if not files:
        return LocalDirectoryAudit(
            dataset_id="wheat_septoria",
            expected_dir=str(root),
            exists=True,
            status=DatasetStatus.NOT_PRESENT_LOCALLY,
            total_files_found=0,
            missing_requirements=[
                f"Directory `{root}` exists but contains 0 files.",
                "Place downloaded .csv, .hdr, and .hyspex files inside this directory.",
            ],
        )

    ext_counts: Dict[str, int] = {}
    csv_files: List[str] = []
    hdr_files: List[str] = []
    hyspex_files: List[str] = []

    for p in sorted(files):
        ext = p.suffix.lower() or "<no_ext>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
        if ext == ".csv":
            csv_files.append(str(p))
        elif ext == ".hdr":
            hdr_files.append(str(p))
        elif ext in (".hyspex", ".raw", ".bil"):
            hyspex_files.append(str(p))

    csv_previews: Dict[str, List[str]] = {}
    for cp in csv_files[:10]:
        insp = inspect_annotation_csv(cp, preview_rows=2)
        if insp.columns:
            csv_previews[cp] = insp.columns

    hdr_previews: Dict[str, Dict[str, Any]] = {}
    for hp in hdr_files[:10]:
        try:
            hdr_previews[hp] = parse_envi_hdr(hp)
        except Exception as exc:
            hdr_previews[hp] = {"error": str(exc)}

    missing: List[str] = []
    if not csv_files:
        missing.append("No annotation/metadata .csv files found.")
    if not hdr_files:
        missing.append("No ENVI .hdr wavelength/dimension header files found.")
    if not hyspex_files:
        missing.append("No .hyspex / binary hyperspectral cube files found.")

    # Detect whether full real structure (Data_description.csv + *VNIR/*SWIR) is present
    has_dd = any(Path(cp).name == "Data_description.csv" for cp in csv_files)
    has_sensor_dirs = any(p.is_dir() and p.name.upper().endswith(("VNIR", "SWIR")) for p in root.iterdir())
    if missing:
        status = DatasetStatus.PARTIAL_OR_UNVERIFIED
    elif has_dd and has_sensor_dirs:
        status = DatasetStatus.READY
    else:
        status = DatasetStatus.AWAITING_FORMAT_VERIFICATION

    notes = [
        f"Found {len(files)} file(s): {ext_counts}.",
        (
            "Real Wheat Septoria directory layout detected; run integrity & coordinate QC audit before extraction."
            if status == DatasetStatus.READY
            else "Inspect CSV column headers and .hdr metadata above before finalizing the format-specific loader."
        ),
    ]

    return LocalDirectoryAudit(
        dataset_id="wheat_septoria",
        expected_dir=str(root),
        exists=True,
        status=status,
        total_files_found=len(files),
        file_extension_counts=ext_counts,
        csv_files=csv_files,
        csv_headers_preview=csv_previews,
        hdr_files=hdr_files,
        hdr_metadata_preview=hdr_previews,
        missing_requirements=missing,
        notes=notes,
    )


def assess_wheat_septoria_public_compatibility(
    dir_audit: Optional[LocalDirectoryAudit] = None,
) -> HybridSNCompatibilityReport:
    """Assess HybridSN compatibility for Wheat Septoria accurately from audit state."""
    audit = dir_audit or audit_wheat_septoria_directory()
    if audit.status == DatasetStatus.NOT_PRESENT_LOCALLY:
        return HybridSNCompatibilityReport(
            dataset_id="wheat_septoria",
            is_compatible=False,
            readiness_status="Primary Candidate — Pending Local File Download & Verification",
            has_spatial_spectral_cubes=True,
            has_contiguous_spectral_bands=True,
            has_reliable_wavelengths=True,
            supports_spatial_patches=False,
            label_mapping_strategy=(
                "Planned leaf-level patch-labeling strategy: isolate each leaf using the dataset's "
                "pixel-position CSVs / leaf masks, assign the leaf's inoculation status, and strictly "
                "group all patches by leaf_id across all 18 acquisition dates."
            ),
            sufficient_independent_samples=True,
            acquisition_conditions_suitable=True,
            blocking_reasons=[
                "Dataset files are not yet downloaded locally; spatial dimensions, .hdr wavelengths, and CSV schema must be verified on disk."
            ],
            scientific_notes=[
                "Public metadata confirms dual VNIR + SWIR hyperspectral cubes (~1,175 images/range, 3,326 leaves) under controlled lab conditions.",
                "Do NOT fabricate pixel-level disease lesion masks from leaf-level inoculation labels.",
            ],
        )

    if audit.status == DatasetStatus.READY:
        return HybridSNCompatibilityReport(
            dataset_id="wheat_septoria",
            is_compatible=True,
            readiness_status="Compatible (Conditional on File Integrity Filter & Coordinate QC)",
            has_spatial_spectral_cubes=True,
            has_contiguous_spectral_bands=True,
            has_reliable_wavelengths=True,
            supports_spatial_patches=True,
            label_mapping_strategy=(
                "Leaf-level treatment labels mapped via Data_description.csv; VNIR/SWIR crop offsets "
                "remain PARTIALLY_VERIFIED, requiring per-image geometric QC or conservative interior trimming."
            ),
            sufficient_independent_samples=True,
            acquisition_conditions_suitable=True,
            blocking_reasons=[],
            scientific_notes=[
                "Native cubes hold Raw DN values (requires calibration/normalization before cross-date inference).",
                "Local 2021-03-11 acquisition is -1 dpi (baseline pre-inoculation); do not claim early disease detection from this single date.",
                "Corrupt/zero/missing-hdr groups (e.g. VNIR 09_G–26_G) must be excluded via integrity audit.",
            ],
        )

    return assess_hybridsn_compatibility(provenance=get_wheat_septoria_provenance())


def load_record_cube(record: SampleRecord, use_memmap: bool = True) -> HyperspectralCube:
    """Load the HyperspectralCube for a SampleRecord lazily from its ENVI files."""
    if record.cube is not None:
        return record.cube
    if not record.file_path:
        raise FileNotFoundError(f"SampleRecord '{record.sample_id}' has no file_path.")
    hdr_path = record.metadata.get("hdr_path")
    return load_envi_cube(
        record.file_path,
        hdr_path=hdr_path,
        use_memmap=use_memmap,
        reject_all_zero=True,
        reject_partial_zero=True,
    )


def extract_leaf_pixel_spectra(
    record: SampleRecord,
    use_memmap: bool = True,
    allow_partially_verified: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract spectra ONLY for verified mappings unless diagnostic preview is explicitly authorized.

    Returns:
        Tuple of (valid_coords (K, 2), spectra (K, bands) Raw DN uint16).
    """
    coord_meta = record.metadata.get("coordinate_mapping") or {}
    status = coord_meta.get("verification_status", "UNRESOLVED")
    if not coord_meta.get("pixel_extraction_allowed", False):
        reason = coord_meta.get("rejection_reason", "Coordinate offset is unverified or diagnostic-only.")
        raise ValueError(
            f"Refusing pixel-level sample extraction for '{record.sample_id}' "
            f"(status={status}): {reason}"
        )
    if status != "VERIFIED" and not allow_partially_verified:
        raise ValueError(
            f"Refusing labelled pixel extraction for '{record.sample_id}': "
            f"mapping status is '{status}' (not VERIFIED). "
            "Pass allow_partially_verified=True only for non-training diagnostic checks."
        )

    coords = record.metadata.get("valid_extracted_coords")
    if coords is None or len(coords) == 0:
        raise ValueError(f"Record '{record.sample_id}' contains 0 valid extracted coordinates.")

    cube = load_record_cube(record, use_memmap=use_memmap)
    arr = np.asarray(coords, dtype=np.int32)
    spectra = np.array(cube.cube[arr[:, 0], arr[:, 1], :], copy=True)
    return arr, spectra


def load_wheat_septoria_dataset_with_report(
    root_dir: str | Path = REAL_WHEAT_SEPTORIA_DIR,
    sensors: Sequence[str] = ("VNIR", "SWIR"),
    dpi: Optional[int] = -1,
    vnir_transform_config: Optional[CoordinateTransformConfig] = None,
    swir_transform_config: Optional[CoordinateTransformConfig] = None,
    scan_binary_payloads: bool = True,
    load_cubes: bool = False,
    reject_qc_failed: bool = True,
    require_pixel_extraction_ready: bool = False,
    max_groups_per_sensor: Optional[int] = None,
) -> Tuple[LabelledDataset, WheatSeptoriaLoadReport]:
    """Load genuine Wheat Septoria SampleRecords with strict metadata, integrity & coordinate QC."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Wheat Septoria dataset directory not found: '{root}'. "
            "Download files from https://doi.org/10.57745/WVP0FJ."
        )

    requested_sensors = [s.upper() for s in sensors]
    for s in requested_sensors:
        if s not in ("VNIR", "SWIR"):
            raise ValueError(f"Unsupported sensor '{s}'; expected 'VNIR' or 'SWIR'.")

    vnir_cfg = vnir_transform_config or create_vnir_transform_config(
        mode=CoordinateTransformMode.DIAGNOSTIC_ONLY
    )
    swir_cfg = swir_transform_config or create_swir_transform_config(
        mode=CoordinateTransformMode.DIAGNOSTIC_ONLY
    )
    if vnir_cfg.sensor.upper() != "VNIR" or swir_cfg.sensor.upper() != "SWIR":
        raise ValueError("Transform config sensor mismatch (expected VNIR and SWIR configs).")

    integrity = audit_wheat_septoria_integrity(
        root, scan_binary_payloads=scan_binary_payloads, dpi=dpi
    )
    meta_bundle = integrity.metadata_bundle
    if meta_bundle is None or not meta_bundle.leaf_metadata:
        raise ValueError(
            f"Cannot build labelled Wheat Septoria records in '{root}': Data_description.csv metadata missing."
        )

    records: List[SampleRecord] = []
    rejected: List[RejectedWheatSeptoriaSample] = []
    status_counts: Dict[str, int] = {}
    per_sensor_loaded: Dict[str, int] = {s: 0 for s in requested_sensors}

    for grp in integrity.groups:
        if grp.sensor not in requested_sensors:
            continue
        if max_groups_per_sensor is not None and per_sensor_loaded[grp.sensor] >= max_groups_per_sensor:
            continue

        if not grp.is_clean or grp.hdr_header is None:
            rejected.append(
                RejectedWheatSeptoriaSample(
                    sensor=grp.sensor,
                    group_id=grp.group_id,
                    leaf_num=None,
                    stage="integrity",
                    reason="; ".join(grp.issues) or f"payload_status={grp.payload_status}",
                )
            )
            continue

        per_sensor_loaded[grp.sensor] += 1
        cfg = vnir_cfg if grp.sensor == "VNIR" else swir_cfg
        hdr = grp.hdr_header
        bin_path = Path(grp.folder_path) / f"{grp.group_id}.hyspex"

        # Parse original coordinate CSVs preserving raw untouched coordinates
        parsed_leaves = []
        valid_leaf_nums = []
        for ld in grp.leaf_diagnostics:
            parsed = parse_leaf_coordinate_csv(
                ld.csv_path,
                expected_max_row=hdr.lines,
                expected_max_col=cfg.expected_annotation_width,
            )
            parsed_leaves.append(parsed)
            valid_leaf_nums.append(ld.leaf_num)

        need_cube = load_cubes or cfg.mode == CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT
        cube_obj: Optional[HyperspectralCube] = None
        if need_cube:
            cube_obj = load_envi_cube(
                bin_path,
                hdr_path=hdr.hdr_path,
                use_memmap=True,
                reject_all_zero=not scan_binary_payloads,
                reject_partial_zero=not scan_binary_payloads,
            )

        mappings: List[LeafCoordinateMappingResult] = map_group_leaf_coordinates(
            parsed_leaves,
            cfg,
            cube_array=cube_obj.cube if cube_obj is not None else None,
        )

        # Release temporary memmap handle unless caller explicitly wants cubes attached
        attached_cube = cube_obj if load_cubes else None
        if not load_cubes and cube_obj is not None:
            del cube_obj

        src_date_tag = (grp.acquisition_date or "unknown").replace("-", "")
        source_image_id = f"{src_date_tag}_{grp.sensor}_{grp.group_id}"

        for lnum, parsed, mapping in zip(valid_leaf_nums, parsed_leaves, mappings):
            st_key = mapping.verification_status.value
            status_counts[st_key] = status_counts.get(st_key, 0) + 1

            meta_entry = meta_bundle.leaf_metadata.get((grp.pot, grp.side, lnum))
            if meta_entry is None or meta_entry.canonical_label is None:
                rejected.append(
                    RejectedWheatSeptoriaSample(
                        sensor=grp.sensor,
                        group_id=grp.group_id,
                        leaf_num=lnum,
                        stage="metadata",
                        reason="Missing or unmapped Data_description.csv entry.",
                    )
                )
                continue

            if reject_qc_failed and mapping.verification_status in (
                VerificationStatus.QC_FAILED,
                VerificationStatus.UNRESOLVED,
            ):
                rejected.append(
                    RejectedWheatSeptoriaSample(
                        sensor=grp.sensor,
                        group_id=grp.group_id,
                        leaf_num=lnum,
                        stage="coordinate_qc",
                        reason=mapping.rejection_reason or st_key,
                    )
                )
                continue

            if require_pixel_extraction_ready and not mapping.pixel_extraction_allowed:
                rejected.append(
                    RejectedWheatSeptoriaSample(
                        sensor=grp.sensor,
                        group_id=grp.group_id,
                        leaf_num=lnum,
                        stage="coordinate_qc",
                        reason=mapping.rejection_reason or "Pixel extraction not enabled.",
                    )
                )
                continue

            patch_bounds: Optional[Tuple[int, int, int, int]] = None
            if mapping.pixel_extraction_allowed and mapping.valid_extracted_coords.size > 0:
                vc = mapping.valid_extracted_coords
                patch_bounds = (
                    int(vc[:, 0].min()),
                    int(vc[:, 0].max()) + 1,
                    int(vc[:, 1].min()),
                    int(vc[:, 1].max()) + 1,
                )

            rec_meta: Dict[str, Any] = {
                "sensor": grp.sensor,
                "pot_id": f"{grp.pot:02d}",
                "side": grp.side,
                "leaf_num": lnum,
                "group_id": grp.group_id,
                "confidence_level": meta_entry.confidence_level,
                "hdr_path": hdr.hdr_path,
                "data_ignore_value": hdr.data_ignore_value,
                "original_coords": mapping.original_coords,
                "transformed_coords": mapping.transformed_coords,
                "valid_extracted_coords": mapping.valid_extracted_coords,
                "coordinate_mapping": mapping.to_summary_dict(),
                "misplaced_foreign_files": list(grp.misplaced_foreign_files),
            }

            records.append(
                SampleRecord(
                    sample_id=f"{source_image_id}_leaf{lnum}",
                    label=meta_entry.canonical_label,
                    label_granularity=LabelGranularity.LEAF_LEVEL,
                    source_image_id=source_image_id,
                    leaf_id=meta_entry.leaf_id,
                    plant_id=meta_entry.plant_id,
                    genotype=meta_entry.genotype,
                    treatment=meta_entry.treatment,
                    acquisition_date=grp.acquisition_date,
                    days_post_inoculation=float(grp.dpi) if grp.dpi is not None else None,
                    is_pre_symptomatic=(grp.dpi is not None and grp.dpi <= 0),
                    file_path=str(bin_path),
                    spectral_range=grp.sensor,
                    radiometric_status="Raw DN (Digital Numbers; not reflectance)",
                    spatial_shape=(hdr.lines, hdr.samples),
                    num_bands=hdr.bands,
                    wavelengths_nm=hdr.wavelengths.copy() if hdr.wavelengths is not None else None,
                    spatial_patch_bounds=patch_bounds,
                    cube=attached_cube,
                    metadata=rec_meta,
                )
            )

    dir_audit = audit_wheat_septoria_directory(root)
    compat = assess_wheat_septoria_public_compatibility(dir_audit)
    dataset = LabelledDataset(
        provenance=get_wheat_septoria_provenance(str(root)),
        label_schema=create_wheat_septoria_candidate_schema(),
        records=records,
        status=DatasetStatus.READY if records else DatasetStatus.PARTIAL_OR_UNVERIFIED,
        directory_audit=dir_audit,
        hybridsn_compatibility=compat,
    )
    load_report = WheatSeptoriaLoadReport(
        root_dir=str(root),
        sensors_requested=requested_sensors,
        dpi=dpi,
        integrity_report=integrity,
        included_record_count=len(records),
        rejected_samples=rejected,
        mapping_status_counts=status_counts,
        vnir_transform_mode=vnir_cfg.mode.value,
        swir_transform_mode=swir_cfg.mode.value,
    )
    return dataset, load_report


def load_wheat_septoria_dataset(
    root_dir: str | Path = REAL_WHEAT_SEPTORIA_DIR,
    **kwargs: Any,
) -> LabelledDataset:
    """Load the genuine Wheat Septoria dataset into a validated LabelledDataset."""
    dataset, _ = load_wheat_septoria_dataset_with_report(root_dir=root_dir, **kwargs)
    return dataset
