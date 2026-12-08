"""
Tests for Dataset Metadata Audit, ENVI .hdr Parsing, Annotation Loading,
Label Granularity Schemas, and HybridSN Compatibility (TASK 6).
"""

import numpy as np
import pandas as pd
import pytest

from src.data.cube import HyperspectralCube
from src.datasets import (
    DatasetProvenance,
    DatasetStatus,
    LabelGranularity,
    LabelledDataset,
    SampleRecord,
    assess_eschikon_public_compatibility,
    assess_hybridsn_compatibility,
    assess_wheat_septoria_public_compatibility,
    audit_eschikon_directory,
    audit_wheat_septoria_directory,
    create_eschikon_candidate_schema,
    create_wheat_septoria_candidate_schema,
    get_eschikon_provenance,
    get_wheat_septoria_provenance,
    inspect_annotation_csv,
    load_eschikon_dataset,
    load_wheat_septoria_dataset,
    parse_annotations_dataframe,
    parse_envi_hdr,
)


def test_public_provenance_and_missing_local_directory_audits(tmp_path):
    """Verify public metadata and honest NOT_PRESENT_LOCALLY audit when un-downloaded."""
    ws_prov = get_wheat_septoria_provenance()
    es_prov = get_eschikon_provenance()

    assert ws_prov.doi == "10.57745/WVP0FJ"
    assert es_prov.doi == "10.3929/ethz-c-000788562"
    assert ws_prov.is_synthetic is False
    assert es_prov.is_synthetic is False

    missing_ws = tmp_path / "missing_wheat"
    missing_es = tmp_path / "missing_eschikon"

    ws_audit = audit_wheat_septoria_directory(missing_ws)
    es_audit = audit_eschikon_directory(missing_es)

    assert ws_audit.status == DatasetStatus.NOT_PRESENT_LOCALLY
    assert ws_audit.total_files_found == 0
    assert es_audit.status == DatasetStatus.NOT_PRESENT_LOCALLY

    with pytest.raises(FileNotFoundError):
        load_wheat_septoria_dataset(root_dir=missing_ws)
    with pytest.raises(FileNotFoundError):
        load_eschikon_dataset(root_dir=missing_es)

    # Public HybridSN assessments must reflect current blocking / multimodal status
    ws_compat = assess_wheat_septoria_public_compatibility(ws_audit)
    es_compat = assess_eschikon_public_compatibility()
    assert ws_compat.is_compatible is False
    assert "not yet downloaded" in ws_compat.blocking_reasons[0].lower()
    assert es_compat.is_compatible is False
    assert es_compat.has_spatial_spectral_cubes is False


def test_parse_envi_hdr_and_local_directory_inspection(tmp_path):
    """Verify ENVI .hdr parsing and CSV inspection on real local files without guessing."""
    hdr_file = tmp_path / "sample_vnir.hdr"
    hdr_file.write_text(
        """ENVI
samples = 320
lines = 240
bands = 5
header offset = 0
data type = 4
interleave = bil
wavelength units = nm
wavelength = {450.0, 520.5, 650.0, 710.2, 800.0}
""",
        encoding="utf-8",
    )

    csv_file = tmp_path / "annotations.csv"
    pd.DataFrame(
        {
            "obs_id": ["S1", "S2"],
            "leaf": ["L1", "L2"],
            "geno": ["G1", "G2"],
            "date": ["2024-04-01", "2024-04-01"],
            "status": ["healthy", "infected"],
        }
    ).to_csv(csv_file, index=False)

    bin_file = tmp_path / "sample_vnir.hyspex"
    bin_file.write_bytes(b"\x00" * 16)

    hdr_meta = parse_envi_hdr(hdr_file)
    assert hdr_meta["samples"] == 320
    assert hdr_meta["lines"] == 240
    assert hdr_meta["bands"] == 5
    assert hdr_meta["interleave"] == "bil"
    assert hdr_meta["wavelength_count"] == 5
    assert hdr_meta["wavelength_min"] == 450.0
    assert hdr_meta["wavelength_max"] == 800.0

    audit = audit_wheat_septoria_directory(tmp_path)
    assert audit.status == DatasetStatus.AWAITING_FORMAT_VERIFICATION
    assert audit.total_files_found == 3
    assert str(csv_file) in audit.csv_headers_preview
    assert audit.csv_headers_preview[str(csv_file)] == ["obs_id", "leaf", "geno", "date", "status"]
    assert hdr_file.name in str(list(audit.hdr_metadata_preview.keys())[0])


def test_annotation_inspection_and_explicit_column_parsing(tmp_path):
    """Verify annotation CSV inspection and SampleRecord creation with preserved IDs."""
    csv_path = tmp_path / "meta.csv"
    pd.DataFrame(
        {
            "id": ["OBS_01", "OBS_02"],
            "leaf_code": ["LEAF_A", "LEAF_A"],
            "variety": ["Durum_1", "Durum_1"],
            "acq_date": ["2024-05-01", "2024-05-05"],
            "dpi": [0, 4],
            "class_name": ["healthy", "healthy"],
            "img_file": ["img1.hyspex", "img2.hyspex"],
        }
    ).to_csv(csv_path, index=False)

    insp = inspect_annotation_csv(csv_path)
    assert insp.exists is True
    assert insp.row_count == 2
    assert "leaf_code" in insp.columns

    df = pd.read_csv(csv_path)
    records = parse_annotations_dataframe(
        df,
        column_mapping={
            "sample_id": "id",
            "label": "class_name",
            "leaf_id": "leaf_code",
            "genotype": "variety",
            "acquisition_date": "acq_date",
            "days_post_inoculation": "dpi",
            "source_image_id": "img_file",
        },
        default_granularity=LabelGranularity.LEAF_LEVEL,
        default_radiometric_status="Raw/Digital Number",
    )

    assert len(records) == 2
    assert records[0].sample_id == "OBS_01"
    assert records[0].biological_group_id == "leaf:LEAF_A"
    assert records[1].biological_group_id == "leaf:LEAF_A"
    assert records[1].days_post_inoculation == 4.0
    assert records[0].radiometric_status == "Raw/Digital Number"

    # Missing mapped column must fail explicitly
    with pytest.raises(ValueError, match="not found in DataFrame"):
        parse_annotations_dataframe(df, column_mapping={"sample_id": "id", "label": "nonexistent"})


def test_label_schema_granularity_and_synthetic_rejection():
    """Verify label validation, granularity conversion rules, and synthetic exclusion."""
    schema = create_wheat_septoria_candidate_schema()
    assert schema.validate_label("healthy")[0] is True
    assert schema.validate_label("infected")[0] is True
    assert schema.validate_label("drought")[0] is False
    assert schema.validate_label("")[0] is False

    # Cannot fabricate pixel-level ground truth from leaf-level labels without verified spatial mask
    ok_no_mask, _ = schema.check_granularity_conversion(
        LabelGranularity.PIXEL_LEVEL, has_verified_spatial_mask=False
    )
    assert ok_no_mask is False

    ok_with_mask, _ = schema.check_granularity_conversion(
        LabelGranularity.PIXEL_LEVEL, has_verified_spatial_mask=True
    )
    assert ok_with_mask is True

    # Eschikon treatment-level schema forbids pixel-level conversion even with mask
    esch_schema = create_eschikon_candidate_schema()
    ok_esch, _ = esch_schema.check_granularity_conversion(
        LabelGranularity.PIXEL_LEVEL, has_verified_spatial_mask=True
    )
    assert ok_esch is False

    # Synthetic provenance must never be wrapped as a real LabelledDataset
    synth_prov = DatasetProvenance(
        dataset_id="synth",
        name="Synthetic",
        doi="N/A",
        repository_url="N/A",
        license_name="N/A",
        citation="N/A",
        crop_species="None",
        experimental_conditions="Synthetic",
        sensor_methodology="Synthetic",
        spectral_range_nm="450-800",
        number_of_bands_note="7",
        wavelength_metadata_format="None",
        image_format="TIFF",
        image_dimensions_note="64x64",
        expected_sample_count_note="1",
        label_types=[LabelGranularity.LEAF_LEVEL],
        annotation_structure_note="None",
        available_classes=["healthy"],
        grouping_identifiers=[],
        expected_local_dir="sample_data",
        architecture_compatibility_note="Synthetic",
        is_synthetic=True,
    )
    with pytest.raises(ValueError, match="synthetic"):
        LabelledDataset(provenance=synth_prov, label_schema=schema, records=[])


def test_hybridsn_compatibility_and_wavelength_preservation():
    """Verify HybridSN compatibility checks contiguous bands, wavelengths, patches, and groups."""
    wls = np.linspace(400.0, 950.0, 40)
    prov = get_wheat_septoria_provenance()
    schema = create_wheat_septoria_candidate_schema()

    valid_records = []
    for i in range(24):
        cube = HyperspectralCube(
            cube=np.random.rand(16, 16, 40).astype(np.float32),
            wavelengths=wls,
            radiometric_status="Reflectance",
        )
        valid_records.append(
            SampleRecord(
                sample_id=f"S_{i}",
                label="healthy" if i % 2 == 0 else "infected",
                label_granularity=LabelGranularity.LEAF_LEVEL,
                source_image_id=f"IMG_{i}",
                leaf_id=f"LEAF_{i}",
                acquisition_date="2024-05-01",
                radiometric_status=cube.radiometric_status,
                cube=cube,
            )
        )

    ds_ok = LabelledDataset(provenance=prov, label_schema=schema, records=valid_records)
    rep_ok = assess_hybridsn_compatibility(ds_ok, min_contiguous_bands=30, min_patch_size=11, min_independent_groups=20)
    assert rep_ok.is_compatible is True
    assert "Leaf-level patch-labeling strategy" in rep_ok.label_mapping_strategy
    np.testing.assert_array_equal(ds_ok.records[0].cube.wavelengths, wls)

    # Dataset with too few bands (e.g. 7 bands) and small spatial size must be rejected for HybridSN
    low_band_records = [
        SampleRecord(
            sample_id=f"L_{i}",
            label="healthy",
            label_granularity=LabelGranularity.LEAF_LEVEL,
            leaf_id=f"L_{i}",
            spatial_shape=(8, 8),
            num_bands=7,
            wavelengths_nm=np.linspace(450, 800, 7),
        )
        for i in range(25)
    ]
    ds_bad = LabelledDataset(provenance=prov, label_schema=schema, records=low_band_records)
    rep_bad = assess_hybridsn_compatibility(ds_bad)
    assert rep_bad.is_compatible is False
    assert rep_bad.has_contiguous_spectral_bands is False
    assert rep_bad.supports_spatial_patches is False
