"""
Portable Dataset Reconstruction & Validation Framework for Wheat Septoria (DOI: 10.57745/WVP0FJ).

Reads `data/dataset_manifest.json` and allows a collaborator on any fresh machine
to explicitly reconstruct individual acquisitions or the complete documented 6-date
inventory directly from Recherche Data Gouv, using single-pass streaming ZIP64
extraction with full-stream MD5 + per-member CRC32 verification, free-space reserve
gating, staging directories, ENVI header/binary validation, and manifest reporting.

NEVER runs automatically on Streamlit startup or import.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.request
import zlib

import numpy as np

from src.data.envi_loader import load_envi_cube
from src.datasets.wheat_septoria_integrity import audit_wheat_septoria_integrity

DEFAULT_MANIFEST_PATH = Path("data/dataset_manifest.json")
DEFAULT_MIN_RESERVE_BYTES = 5_000_000_000  # 5.0 GB


@dataclass(frozen=True)
class ZipEntryMeta:
    """Single ZIP / ZIP64 Central Directory entry."""

    local_header_offset: int
    filename: str
    flag: int
    method: int
    crc32: int
    compressed_size: int
    uncompressed_size: int

    @property
    def is_dir(self) -> bool:
        return self.filename.endswith("/")


def load_dataset_manifest(manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> Dict[str, Any]:
    """Load and validate the official Wheat Septoria machine-readable manifest."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "acquisitions" not in data or "metadata_files" not in data:
        raise ValueError(f"Invalid dataset manifest schema in '{path}'.")
    return data


def select_acquisitions(
    manifest: Dict[str, Any],
    sensor: Optional[str] = None,
    dates: Optional[Sequence[str]] = None,
    acquisition_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Filter manifest acquisitions cleanly by sensor, ISO/raw date, or acquisition_id."""
    selected: List[Dict[str, Any]] = []
    sensor_norm = sensor.upper() if sensor and sensor.upper() != "ALL" else None
    date_set = {d.strip() for d in dates} if dates else None
    id_set = {aid.strip() for aid in acquisition_ids} if acquisition_ids else None

    for item in manifest["acquisitions"]:
        if sensor_norm and item["sensor"].upper() != sensor_norm:
            continue
        if date_set and (item["acquisition_date"] not in date_set and item["date_raw"] not in date_set):
            continue
        if id_set and item["acquisition_id"] not in id_set:
            continue
        selected.append(item)
    return selected


def parse_zip64_central_directory(tail_bytes: bytes, tail_start_offset: int) -> List[ZipEntryMeta]:
    """Parse standard or ZIP64 Central Directory records from a tail slice of a ZIP archive."""
    eocd_pos = tail_bytes.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise ValueError("ZIP End of Central Directory (PK\\x05\\x06) not found in tail bytes.")

    _d, _cdd, _ed, _etot, sz, off, _cl = struct.unpack("<HHHHIIH", tail_bytes[eocd_pos + 4 : eocd_pos + 22])
    z64_loc = tail_bytes.rfind(b"PK\x06\x07", 0, eocd_pos)
    if z64_loc != -1:
        z64_off = struct.unpack("<Q", tail_bytes[z64_loc + 8 : z64_loc + 16])[0]
        if z64_off < tail_start_offset:
            raise ValueError(f"ZIP64 EOCD offset {z64_off} precedes fetched tail offset {tail_start_offset}.")
        pos = z64_off - tail_start_offset
        vals = struct.unpack("<4sQHHIIQQQQ", tail_bytes[pos : pos + 56])
        cd_size = vals[8]
        cd_offset = vals[9]
    else:
        cd_size = sz
        cd_offset = off

    if cd_offset < tail_start_offset:
        raise ValueError(f"Central Directory offset {cd_offset} precedes fetched tail offset {tail_start_offset}.")
    cd = tail_bytes[cd_offset - tail_start_offset : cd_offset - tail_start_offset + cd_size]
    if len(cd) != cd_size:
        raise ValueError(f"Central Directory truncated: got {len(cd)} bytes, expected {cd_size}.")

    entries: List[ZipEntryMeta] = []
    p = 0
    while p < len(cd):
        if cd[p : p + 4] != b"PK\x01\x02":
            raise ValueError(f"Invalid Central Directory signature at byte {p}: {cd[p:p+4]!r}")
        _vm, _vn, flag, method, _mt, _md, crc, csz, usz, fn_len, ex_len, cm_len, _ds, _ia, _ea, lhoff = struct.unpack(
            "<HHHHHHIIIHHHHHII", cd[p + 4 : p + 46]
        )
        fn = cd[p + 46 : p + 46 + fn_len].decode("utf-8", errors="replace")
        ex = cd[p + 46 + fn_len : p + 46 + fn_len + ex_len]

        real_usz, real_csz, real_off = usz, csz, lhoff
        ep = 0
        while ep + 4 <= len(ex):
            eid, esz = struct.unpack("<HH", ex[ep : ep + 4])
            if eid == 0x0001:
                vp = ep + 4
                if real_usz == 0xFFFFFFFF:
                    real_usz = struct.unpack("<Q", ex[vp : vp + 8])[0]
                    vp += 8
                if real_csz == 0xFFFFFFFF:
                    real_csz = struct.unpack("<Q", ex[vp : vp + 8])[0]
                    vp += 8
                if real_off == 0xFFFFFFFF:
                    real_off = struct.unpack("<Q", ex[vp : vp + 8])[0]
                    vp += 8
                break
            ep += 4 + esz

        entries.append(
            ZipEntryMeta(
                local_header_offset=real_off,
                filename=fn,
                flag=flag,
                method=method,
                crc32=crc,
                compressed_size=real_csz,
                uncompressed_size=real_usz,
            )
        )
        p += 46 + fn_len + ex_len + cm_len

    return sorted(entries, key=lambda e: e.local_header_offset)


def validate_archive_entries_scope(
    entries: Sequence[ZipEntryMeta],
    expected_prefix: str,
    sensor: str,
) -> Dict[str, Any]:
    """Ensure every ZIP entry matches expected top prefix, safe relative paths, and target sensor."""
    if not entries:
        raise ValueError("ZIP Central Directory is empty.")

    forbidden_sensor = "SWIR" if sensor.upper() == "VNIR" else "VNIR"
    total_uncomp = 0
    total_comp = 0
    groups = set()
    file_count = 0

    for i, e in enumerate(entries):
        if i > 0 and e.local_header_offset <= entries[i - 1].local_header_offset:
            raise ValueError(f"Non-monotonic local header offset for '{e.filename}'.")
        if expected_prefix and not e.filename.startswith(expected_prefix):
            raise ValueError(f"Entry '{e.filename}' outside expected prefix '{expected_prefix}'.")
        if forbidden_sensor.lower() in e.filename.lower():
            raise ValueError(f"Unexpected {forbidden_sensor} file inside {sensor} archive: '{e.filename}'.")
        if e.method not in (0, 8):
            raise ValueError(f"Unsupported ZIP method {e.method} in '{e.filename}'.")

        rel = e.filename[len(expected_prefix) :] if expected_prefix else e.filename
        rel_clean = rel.strip("/")
        if rel_clean:
            parts = PurePosixPath(rel_clean).parts
            if rel.startswith("/") or any(pt in ("", ".", "..") for pt in parts):
                raise ValueError(f"Unsafe archive entry path: '{e.filename}'.")
            if parts[0]:
                groups.add(parts[0])
        if not e.is_dir:
            file_count += 1
        total_uncomp += e.uncompressed_size
        total_comp += e.compressed_size

    return {
        "total_entries": len(entries),
        "file_count": file_count,
        "group_count": len(groups),
        "groups": sorted(groups),
        "total_uncompressed_bytes": total_uncomp,
        "total_compressed_bytes": total_comp,
    }


def resolve_safe_staging_target(entry_name: str, expected_prefix: str, staging_dir: Path) -> Optional[Path]:
    """Strip expected archive prefix and verify destination remains inside staging_dir."""
    if expected_prefix and not entry_name.startswith(expected_prefix):
        raise ValueError(f"Entry '{entry_name}' lacks expected prefix '{expected_prefix}'.")
    rel = entry_name[len(expected_prefix) :] if expected_prefix else entry_name
    if not rel or rel == "/":
        return None
    posix = PurePosixPath(rel.rstrip("/"))
    if posix.is_absolute() or any(pt in ("", ".", "..") for pt in posix.parts):
        raise ValueError(f"Unsafe relative path '{rel}' in archive.")
    dest = (staging_dir / Path(*posix.parts)).resolve()
    root_res = staging_dir.resolve()
    if dest != root_res and root_res not in dest.parents:
        raise ValueError(f"Path traversal escaped staging directory: {dest}")
    return dest


class WireMD5Stream:
    """Chunked sequential byte reader tracking complete wire byte count & MD5 checksum."""

    def __init__(self, iter_factory: Callable[[int], Any]):
        self._iter_factory = iter_factory
        self.offset = 0
        self.md5 = hashlib.md5()
        self._buf = bytearray()
        self._buf_pos = 0
        self._it = None

    def _ensure_iter(self) -> None:
        if self._it is None:
            self._it = iter(self._iter_factory(self.offset))

    def read_exact(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            avail = len(self._buf) - self._buf_pos
            if avail > 0:
                take = min(avail, n - len(out))
                out.extend(self._buf[self._buf_pos : self._buf_pos + take])
                self._buf_pos += take
                if self._buf_pos == len(self._buf):
                    self._buf.clear()
                    self._buf_pos = 0
                continue
            self._ensure_iter()
            try:
                chunk = next(self._it)
            except StopIteration:
                raise EOFError(f"Unexpected EOF at byte {self.offset} (needed {n - len(out)} more bytes).")
            if not chunk:
                continue
            self.md5.update(chunk)
            self.offset += len(chunk)
            self._buf.extend(chunk)
        return bytes(out)

    def drain(self) -> None:
        while True:
            if self._buf_pos < len(self._buf):
                self._buf.clear()
                self._buf_pos = 0
            self._ensure_iter()
            try:
                chunk = next(self._it)
            except StopIteration:
                break
            if chunk:
                self.md5.update(chunk)
                self.offset += len(chunk)


def stream_extract_zip_to_staging(
    stream: WireMD5Stream,
    entries: Sequence[ZipEntryMeta],
    expected_prefix: str,
    staging_dir: Path,
    progress_cb: Optional[Callable[[int], None]] = None,
    chunk_size: int = 2 * 1024 * 1024,
) -> Dict[str, Any]:
    """Stream-extract a ZIP archive to staging while verifying wire MD5, member CRC32, and sizes."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    wire_pos = 0
    extracted_bytes = 0
    files_written = 0

    def _advance(target_off: int) -> None:
        nonlocal wire_pos
        if target_off < wire_pos:
            raise ValueError(f"Non-sequential offset {target_off} < wire_pos {wire_pos}.")
        rem = target_off - wire_pos
        while rem > 0:
            step = min(rem, chunk_size)
            stream.read_exact(step)
            wire_pos += step
            rem -= step

    for ent in entries:
        _advance(ent.local_header_offset)
        lh = stream.read_exact(30)
        wire_pos += 30
        if lh[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid local file header at offset {ent.local_header_offset}: {lh[:4]!r}")
        _ver, _fl, _mth, _mt, _md, _crc, _csz, _usz, fnl, exl = struct.unpack("<HHHHHIIIHH", lh[4:30])
        lh_name = stream.read_exact(fnl).decode("utf-8", errors="replace")
        wire_pos += fnl
        if exl > 0:
            stream.read_exact(exl)
            wire_pos += exl
        if lh_name != ent.filename:
            raise ValueError(f"Local header filename '{lh_name}' != Central Directory '{ent.filename}'.")

        dest = resolve_safe_staging_target(ent.filename, expected_prefix, staging_dir)
        if ent.is_dir:
            if dest is not None:
                dest.mkdir(parents=True, exist_ok=True)
            if ent.compressed_size > 0:
                _advance(wire_pos + ent.compressed_size)
            continue

        assert dest is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(f"Refusing overwrite of existing staging file: {dest}")

        crc_run = 0
        out_len = 0
        rem_comp = ent.compressed_size
        decomp = zlib.decompressobj(-zlib.MAX_WBITS) if ent.method == 8 else None

        with dest.open("wb") as fh:
            while rem_comp > 0:
                piece = stream.read_exact(min(chunk_size, rem_comp))
                wire_pos += len(piece)
                rem_comp -= len(piece)
                plain = decomp.decompress(piece) if decomp is not None else piece
                if plain:
                    fh.write(plain)
                    crc_run = zlib.crc32(plain, crc_run)
                    out_len += len(plain)
                    extracted_bytes += len(plain)
                    if progress_cb is not None and (extracted_bytes % (128 * 1024 * 1024)) < len(plain):
                        progress_cb(extracted_bytes)
            if decomp is not None:
                tail = decomp.flush()
                if tail:
                    fh.write(tail)
                    crc_run = zlib.crc32(tail, crc_run)
                    out_len += len(tail)
                    extracted_bytes += len(tail)
                if not decomp.eof:
                    raise ValueError(f"Truncated DEFLATE stream for '{ent.filename}'.")

        if (crc_run & 0xFFFFFFFF) != ent.crc32:
            raise ValueError(
                f"CRC32 mismatch on '{ent.filename}': got {crc_run & 0xFFFFFFFF:#x}, expected {ent.crc32:#x}."
            )
        if out_len != ent.uncompressed_size:
            raise ValueError(
                f"Size mismatch on '{ent.filename}': got {out_len}, expected {ent.uncompressed_size}."
            )
        files_written += 1
        if progress_cb is not None:
            progress_cb(extracted_bytes)

    stream.drain()
    return {
        "stream_bytes_total": stream.offset,
        "stream_md5": stream.md5.hexdigest(),
        "extracted_bytes": extracted_bytes,
        "files_written": files_written,
    }


def check_storage_budget(
    data_root: Path,
    required_bytes: int,
    min_reserve_bytes: int = DEFAULT_MIN_RESERVE_BYTES,
) -> Dict[str, Any]:
    """Measure filesystem available space and fail explicitly if reserve would be violated."""
    probe = data_root if data_root.exists() else data_root.parent
    probe.mkdir(parents=True, exist_ok=True)
    st = os.statvfs(probe)
    avail = int(st.f_bavail * st.f_frsize)
    total = int(st.f_blocks * st.f_frsize)
    projected_free = avail - required_bytes
    ok = projected_free >= min_reserve_bytes
    info = {
        "volume_total_bytes": total,
        "available_bytes": avail,
        "required_bytes": required_bytes,
        "min_reserve_bytes": min_reserve_bytes,
        "projected_free_bytes": projected_free,
        "reserve_ok": ok,
    }
    if not ok:
        raise RuntimeError(
            f"Storage gate failed: available={avail / 1e9:.3f} GB, required={required_bytes / 1e9:.3f} GB, "
            f"projected_free={projected_free / 1e9:.3f} GB < reserve={min_reserve_bytes / 1e9:.3f} GB."
        )
    return info


def fetch_live_dataverse_files(manifest: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Query live Dataverse catalog metadata and index entries by dataFile id."""
    api_url = manifest["dataverse_api_dataset_url"]
    req = urllib.request.Request(api_url, headers={"User-Agent": "HyperCropReconstruct/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    out: Dict[int, Dict[str, Any]] = {}
    for entry in payload["data"]["latestVersion"]["files"]:
        df = entry.get("dataFile", {})
        fid = df.get("id")
        if fid is not None:
            out[int(fid)] = {
                "directory_label": entry.get("directoryLabel", ""),
                "id": int(fid),
                "filename": df.get("filename", ""),
                "filesize": int(df.get("filesize", 0)),
                "md5": (df.get("checksum", {}).get("value") or df.get("md5", "")).lower(),
            }
    return out


def ensure_metadata_files(
    manifest: Dict[str, Any],
    data_root: Path,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """Ensure the three official Data annotation CSVs exist and match manifest MD5 checksums."""
    base_url = manifest["dataverse_api_download_base_url"]
    results: List[Dict[str, Any]] = []
    for mf in manifest["metadata_files"]:
        dest = data_root / mf["relative_target_path"]
        exp_md5 = mf["checksum"].lower()
        exp_bytes = int(mf["bytes"])
        if dest.exists():
            actual_bytes = dest.stat().st_size
            actual_md5 = hashlib.md5(dest.read_bytes()).hexdigest()
            results.append(
                {
                    "filename": mf["filename"],
                    "status": "verified_existing"
                    if (actual_bytes == exp_bytes and actual_md5 == exp_md5)
                    else "checksum_mismatch",
                    "path": str(dest),
                    "bytes": actual_bytes,
                    "md5": actual_md5,
                }
            )
            if actual_bytes != exp_bytes or actual_md5 != exp_md5:
                raise ValueError(f"Existing metadata checksum mismatch at '{dest}'.")
            continue

        if dry_run:
            results.append({"filename": mf["filename"], "status": "would_download", "path": str(dest)})
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{base_url}{mf['file_id']}"
        req = urllib.request.Request(url, headers={"User-Agent": "HyperCropReconstruct/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        actual_md5 = hashlib.md5(raw).hexdigest()
        if len(raw) != exp_bytes or actual_md5 != exp_md5:
            raise ValueError(
                f"Downloaded metadata mismatch for {mf['filename']}: "
                f"bytes={len(raw)} vs {exp_bytes}, md5={actual_md5} vs {exp_md5}."
            )
        dest.write_bytes(raw)
        results.append(
            {"filename": mf["filename"], "status": "downloaded_verified", "path": str(dest), "bytes": len(raw), "md5": actual_md5}
        )
    return results


def validate_reconstructed_acquisition(
    acq: Dict[str, Any],
    data_root: Path,
    scan_binary_payloads: bool = True,
) -> Dict[str, Any]:
    """Run ENVI integrity audit and loader verification on a reconstructed acquisition folder."""
    folder_name = acq["extracted_dir"]
    iso_date = acq["acquisition_date"]
    dpi = int(acq["dpi"])

    integ = audit_wheat_septoria_integrity(
        data_root,
        scan_binary_payloads=scan_binary_payloads,
        folder_filter=[folder_name],
        date_dpi_map={iso_date: dpi},
    )

    sample_cubes: List[Dict[str, Any]] = []
    for g in integ.groups:
        if not g.is_clean:
            continue
        cube = load_envi_cube(
            Path(g.folder_path) / f"{g.group_id}.hyspex",
            hdr_path=Path(g.folder_path) / f"{g.group_id}.hdr",
            use_memmap=True,
            reject_all_zero=True,
            reject_partial_zero=True,
        )
        arr = np.asarray(cube.cube)
        sample_cubes.append(
            {
                "group_id": g.group_id,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "wl_count": int(len(cube.wavelengths)) if cube.wavelengths is not None else 0,
                "wl_min": float(cube.wavelengths.min()) if cube.wavelengths is not None else None,
                "wl_max": float(cube.wavelengths.max()) if cube.wavelengths is not None else None,
                "acquisition_date": cube.metadata.get("acquisition_date"),
                "radiometric_status": cube.radiometric_status,
            }
        )
        del cube
        if len(sample_cubes) >= 3:
            break

    return {
        "acquisition_id": acq["acquisition_id"],
        "sensor": acq["sensor"],
        "acquisition_date": iso_date,
        "dpi": dpi,
        "integrity_summary": integ.summary(),
        "sample_cubes_verified": sample_cubes,
    }


def reconstruct_acquisition(
    acq: Dict[str, Any],
    manifest: Dict[str, Any],
    data_root: Path,
    min_reserve_bytes: int = DEFAULT_MIN_RESERVE_BYTES,
    dry_run: bool = False,
    scan_binary_payloads: bool = True,
) -> Dict[str, Any]:
    """Reconstruct and validate one acquisition from the official Dataverse repository."""
    dest_dir = data_root / acq["extracted_dir"]
    if dest_dir.exists():
        validation = validate_reconstructed_acquisition(acq, data_root, scan_binary_payloads=scan_binary_payloads)
        return {
            "acquisition_id": acq["acquisition_id"],
            "status": "already_present_validated",
            "destination": str(dest_dir),
            "validation": validation,
        }

    req_bytes = int(acq.get("expected_extracted_bytes") or acq["compressed_bytes"])
    storage_check = check_storage_budget(data_root, req_bytes, min_reserve_bytes=min_reserve_bytes)

    if dry_run:
        return {
            "acquisition_id": acq["acquisition_id"],
            "status": "dry_run_feasible",
            "destination": str(dest_dir),
            "storage_check": storage_check,
        }

    # Verify live catalog record matches manifest
    live_files = fetch_live_dataverse_files(manifest)
    fid = int(acq["file_id"])
    if fid not in live_files:
        raise RuntimeError(f"File ID {fid} missing from live Dataverse catalog.")
    live = live_files[fid]
    if (
        live["filename"] != acq["filename"]
        or live["filesize"] != int(acq["compressed_bytes"])
        or live["md5"] != acq["checksum"].lower()
    ):
        raise RuntimeError(f"Live Dataverse metadata mismatch for {acq['acquisition_id']}: {live} vs {acq}")

    dl_url = f"{manifest['dataverse_api_download_base_url']}{fid}"
    total_zip_bytes = int(acq["compressed_bytes"])
    tail_len = min(524_288, total_zip_bytes)
    tail_start = total_zip_bytes - tail_len
    tail_req = urllib.request.Request(
        dl_url,
        headers={"User-Agent": "HyperCropReconstruct/1.0", "Range": f"bytes={tail_start}-{total_zip_bytes - 1}"},
    )
    with urllib.request.urlopen(tail_req, timeout=45) as resp:
        if resp.status != 206:
            raise RuntimeError(f"Expected HTTP 206 Range response for Central Directory, got {resp.status}.")
        tail_bytes = resp.read()

    cd_entries = parse_zip64_central_directory(tail_bytes, tail_start)
    cd_summary = validate_archive_entries_scope(
        cd_entries,
        expected_prefix=acq["zip_top_prefix"],
        sensor=acq["sensor"],
    )
    check_storage_budget(data_root, cd_summary["total_uncompressed_bytes"], min_reserve_bytes=min_reserve_bytes)

    staging_dir = data_root / f"_staging_{acq['extracted_dir']}"
    if staging_dir.exists():
        raise RuntimeError(f"Pre-existing staging directory blocks safe acquisition: {staging_dir}")

    def _chunk_iter(start_offset: int):
        cur = start_offset
        attempts = 0
        while cur < total_zip_bytes:
            try:
                hdrs = {"User-Agent": "HyperCropReconstruct/1.0"}
                if cur > 0:
                    hdrs["Range"] = f"bytes={cur}-{total_zip_bytes - 1}"
                req = urllib.request.Request(dl_url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=90) as resp:
                    if cur > 0 and resp.status != 206:
                        raise RuntimeError(f"Resume expected HTTP 206, got {resp.status}.")
                    while True:
                        blk = resp.read(1024 * 1024)
                        if not blk:
                            break
                        cur += len(blk)
                        yield blk
                break
            except Exception as exc:
                attempts += 1
                if attempts > 8:
                    raise RuntimeError(f"Stream interrupted after {attempts} retries at byte {cur}: {exc}") from exc
                time.sleep(min(15, 2 * attempts))

    def _guard(_extracted: int) -> None:
        check_storage_budget(data_root, 0, min_reserve_bytes=min_reserve_bytes)

    stream = WireMD5Stream(_chunk_iter)
    stream_res = stream_extract_zip_to_staging(
        stream=stream,
        entries=cd_entries,
        expected_prefix=acq["zip_top_prefix"],
        staging_dir=staging_dir,
        progress_cb=_guard,
    )

    if stream_res["stream_bytes_total"] != total_zip_bytes:
        raise RuntimeError(
            f"Stream size mismatch: got {stream_res['stream_bytes_total']}, expected {total_zip_bytes}."
        )
    if stream_res["stream_md5"] != acq["checksum"].lower():
        raise RuntimeError(
            f"Stream MD5 mismatch: got {stream_res['stream_md5']}, expected {acq['checksum'].lower()}."
        )

    shutil.move(str(staging_dir), str(dest_dir))
    validation = validate_reconstructed_acquisition(acq, data_root, scan_binary_payloads=scan_binary_payloads)

    report_dir = data_root / "acquisition_manifests"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{acq['acquisition_id']}_validation.json"
    report_payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_doi": manifest["dataset_doi"],
        "acquisition_id": acq["acquisition_id"],
        "stream_verification": stream_res,
        "cd_summary": cd_summary,
        "validation": validation,
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return {
        "acquisition_id": acq["acquisition_id"],
        "status": "reconstructed_and_validated",
        "destination": str(dest_dir),
        "manifest_path": str(report_path),
        "stream_verification": stream_res,
        "validation": validation,
    }
