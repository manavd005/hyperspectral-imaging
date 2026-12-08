"""
Focused Tests for Task 6.6B-R1 Streaming ZIP64 Extraction, MD5/CRC Verification,
Path-Traversal Prevention, and Scope Allowlist Guardrails.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import zipfile
import pytest

from diagnostics.acquisition.stream_vnir_acquire import (
    SequentialByteStream,
    ZipCDEntry,
    parse_zip_central_directory_from_bytes,
    stream_extract_zip_entries,
    strip_and_resolve_staging_path,
    validate_vnir_cd_entries,
)


def _build_test_zip_bytes(file_map: dict[str, tuple[bytes, int]]) -> bytes:
    """Create an in-memory ZIP with mixed STORED (0) and DEFLATED (8) entries + dirs."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        zf.writestr("20210324/", b"")
        zf.writestr("20210324/13_G/", b"")
        for rel_path, (payload, comp) in file_map.items():
            zf.writestr(rel_path, payload, compress_type=comp)
    return buf.getvalue()


def test_stream_zip_parse_md5_crc_and_extraction(tmp_path: Path):
    """Streaming extractor matches full-stream MD5 and writes identical STORED & DEFLATED files."""
    raw_hdr = b"ENVI\nsamples = 1024\nlines = 1370\nbands = 216\n"
    raw_csv = b"100,1\n100,2\n101,1\n"
    raw_bin = (b"\x01\x02\x03\x04" * 2048)

    zip_bytes = _build_test_zip_bytes(
        {
            "20210324/13_G/13_G.hdr": (raw_hdr, zipfile.ZIP_DEFLATED),
            "20210324/13_G/13_G_leaf1.csv": (raw_csv, zipfile.ZIP_DEFLATED),
            "20210324/13_G/13_G.jpg": (raw_bin, zipfile.ZIP_STORED),
        }
    )
    expected_md5 = hashlib.md5(zip_bytes).hexdigest()

    cd_entries = parse_zip_central_directory_from_bytes(zip_bytes, tail_start_offset=0)
    summary = validate_vnir_cd_entries(cd_entries, expected_prefix="20210324/")
    assert summary["file_count"] == 3
    assert summary["groups"] == ["13_G"]

    def _chunks(_start: int):
        for i in range(0, len(zip_bytes), 512):
            yield zip_bytes[i : i + 512]

    stream = SequentialByteStream(_chunks, expected_total_bytes=len(zip_bytes))
    staging = tmp_path / "_staging_20210324VNIR"
    res = stream_extract_zip_entries(
        stream=stream,
        entries=cd_entries,
        expected_prefix="20210324/",
        staging_dir=staging,
    )

    assert res["stream_bytes_total"] == len(zip_bytes)
    assert res["stream_md5"] == expected_md5
    assert res["files_written"] == 3
    assert (staging / "13_G" / "13_G.hdr").read_bytes() == raw_hdr
    assert (staging / "13_G" / "13_G_leaf1.csv").read_bytes() == raw_csv
    assert (staging / "13_G" / "13_G.jpg").read_bytes() == raw_bin


def test_stream_extractor_rejects_bad_crc_and_scope_violations(tmp_path: Path):
    """Streaming extractor fails cleanly on corrupted CRC, SWIR leakage, or path traversal."""
    zip_bytes = _build_test_zip_bytes(
        {"20210324/13_G/13_G.hdr": (b"ENVI\nsamples = 1024\n", zipfile.ZIP_DEFLATED)}
    )
    cd_entries = parse_zip_central_directory_from_bytes(zip_bytes, tail_start_offset=0)

    # Corrupt expected CRC32 on the file entry
    tampered = [
        ZipCDEntry(
            local_header_offset=e.local_header_offset,
            filename=e.filename,
            flag=e.flag,
            method=e.method,
            crc32=(e.crc32 ^ 0xFFFFFFFF) if not e.is_dir else e.crc32,
            compressed_size=e.compressed_size,
            uncompressed_size=e.uncompressed_size,
        )
        for e in cd_entries
    ]
    stream = SequentialByteStream(lambda _s: [zip_bytes], expected_total_bytes=len(zip_bytes))
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        stream_extract_zip_entries(stream, tampered, "20210324/", tmp_path / "stage_bad_crc")

    # Reject SWIR entry or non-20210324 date or path traversal
    with pytest.raises(ValueError, match="Forbidden SWIR"):
        validate_vnir_cd_entries(
            [ZipCDEntry(0, "20210324/SWIR/13_G.hdr", 0, 8, 0, 10, 20)],
            expected_prefix="20210324/",
        )
    with pytest.raises(ValueError, match="outside '20210324/'"):
        validate_vnir_cd_entries(
            [ZipCDEntry(0, "20210325/13_G.hdr", 0, 8, 0, 10, 20)],
            expected_prefix="20210324/",
        )
    with pytest.raises(ValueError, match="Unsafe relative path"):
        strip_and_resolve_staging_path("20210324/../evil.txt", "20210324/", tmp_path)
