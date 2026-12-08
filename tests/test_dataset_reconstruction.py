"""
Tests for Portable Dataset Manifest, Selection, Storage Gating, and End-to-End
Mocked Streaming Reconstruction + ENVI Validation (data/dataset_manifest.json &
src/datasets/wheat_septoria_reconstruct.py).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import zipfile
import numpy as np
import pytest

from src.datasets.wheat_septoria_reconstruct import (
    WireMD5Stream,
    check_storage_budget,
    load_dataset_manifest,
    parse_zip64_central_directory,
    select_acquisitions,
    stream_extract_zip_to_staging,
    validate_archive_entries_scope,
    validate_reconstructed_acquisition,
)


def test_manifest_contains_all_six_verified_acquisitions():
    """Machine-readable manifest covers exact 6 documented acquisitions & 3 metadata CSVs."""
    manifest = load_dataset_manifest("data/dataset_manifest.json")
    assert manifest["dataset_doi"] == "10.57745/WVP0FJ"
    assert len(manifest["metadata_files"]) == 3
    ids = [a["acquisition_id"] for a in manifest["acquisitions"]]
    assert ids == [
        "20210311VNIR",
        "20210311SWIR",
        "20210320SWIR",
        "20210324SWIR",
        "20210324VNIR",
        "20210330SWIR",
    ]
    for a in manifest["acquisitions"]:
        assert int(a["file_id"]) > 0
        assert int(a["compressed_bytes"]) > 0
        assert int(a["expected_extracted_bytes"]) > 0
        assert len(a["checksum"]) == 32

    assert len(select_acquisitions(manifest, sensor="VNIR", dates=["2021-03-24"])) == 1
    assert len(select_acquisitions(manifest, sensor="SWIR")) == 4


def test_storage_budget_gate_enforces_reserve(tmp_path: Path):
    """check_storage_budget blocks acquisitions exceeding free space minus reserve."""
    with pytest.raises(RuntimeError, match="Storage gate failed"):
        check_storage_budget(tmp_path, required_bytes=10 ** 15, min_reserve_bytes=5_000_000_000)


def test_end_to_end_reconstructed_streaming_and_envi_validation(tmp_path: Path):
    """Synthetic ZIP64 stream extracts cleanly, verifies MD5/CRC, and passes ENVI integrity validation."""
    # 1. Write metadata CSVs into tmp_path/dataverse_files/Data annotation/
    ann = tmp_path / "dataverse_files" / "Data annotation"
    ann.mkdir(parents=True)
    (ann / "Data_description.csv").write_text(
        "Pot;Side;Leaf;Genotype;Treatment;Confidence level;;\n13;G;1;EPO_68;Infected;1;;\n",
        encoding="latin-1",
    )
    (ann / "SWIR_data.csv").write_text(
        "Table;;;;\n;;;;\n;;Date (dpi) [1];12;\nPot [2];Genotype [3];Treatment [4];G [5];D [6]\n13;EPO_68;Infected;1;\n",
        encoding="latin-1",
    )

    # 2. Build minimal valid SWIR ENVI group inside in-memory ZIP
    h, w, b = 12, 10, 4
    hdr_bytes = "\n".join(
        [
            "ENVI",
            f"lines = {h}",
            f"samples = {w}",
            f"bands = {b}",
            "header offset = 0",
            "acquisition date = 2021-03-24",
            "data type = 12",
            "data ignore value = 16383",
            "interleave = bil",
            "byte order = 0",
            "wavelength units = nm",
            "wavelength = {1000.0, 1200.0, 1400.0, 1600.0}",
        ]
    ).encode("utf-8")
    bin_bytes = np.full((h, b, w), 500, dtype="<u2").tobytes()
    csv_bytes = b"2,1\n2,2\n3,1\n"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        zf.writestr("20210324/", b"")
        zf.writestr("20210324/13_G/", b"")
        zf.writestr("20210324/13_G/13_G.hdr", hdr_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("20210324/13_G/13_G.hyspex", bin_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("20210324/13_G/13_G_leaf1.csv", csv_bytes, compress_type=zipfile.ZIP_STORED)
    zdata = buf.getvalue()

    entries = parse_zip64_central_directory(zdata, tail_start_offset=0)
    scope_sum = validate_archive_entries_scope(entries, expected_prefix="20210324/", sensor="SWIR")
    assert scope_sum["file_count"] == 3

    staging = tmp_path / "_staging_20210324SWIR"
    stream = WireMD5Stream(lambda _s: [zdata])
    res = stream_extract_zip_to_staging(stream, entries, "20210324/", staging)
    assert res["stream_md5"] == hashlib.md5(zdata).hexdigest()

    dest = tmp_path / "20210324SWIR"
    staging.rename(dest)
    val = validate_reconstructed_acquisition(
        acq={
            "acquisition_id": "20210324SWIR",
            "sensor": "SWIR",
            "acquisition_date": "2021-03-24",
            "dpi": 12,
            "extracted_dir": "20210324SWIR",
        },
        data_root=tmp_path,
        scan_binary_payloads=True,
    )
    assert val["integrity_summary"]["valid_clean_groups"] == 1
    assert val["sample_cubes_verified"][0]["shape"] == [12, 10, 4]
