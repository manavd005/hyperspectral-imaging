"""
Task 6.6B-R1 — Storage-Efficient Streaming Acquisition & Validation of 2021-03-24 VNIR (12 dpi only).

Hard Policy Guardrails:
    - Authorized ONLY for Data/VNIR/20210324.zip (file_id=361481, 12 dpi).
    - Maximum task storage budget: 60.000 GB (60,000,000,000 bytes).
    - Minimum preserved free space throughout operation: 5.000 GB (5,000,000,000 bytes).
    - Streams directly to staging directory without keeping the 25.825 GB .zip on disk,
      computing exact MD5 over the complete original downloaded byte stream AND verifying
      every member's CRC32 and uncompressed size against the ZIP64 Central Directory.
    - Runs full ENVI header, binary zero-line, metadata, and loader validation before reporting.
    - Never converts Raw DN to reflectance and never promotes PARTIALLY_VERIFIED coords.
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
import sys
import time
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.request
import zlib

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.envi_loader import load_envi_cube  # noqa: E402
from src.datasets.wheat_septoria_integrity import audit_wheat_septoria_integrity  # noqa: E402

DATASET_DOI = "10.57745/WVP0FJ"
REPOSITORY_URL = "https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ"
TARGET_FILE_ID = 361481
TARGET_FILENAME = "20210324.zip"
TARGET_SENSOR = "VNIR"
TARGET_DATE_RAW = "20210324"
TARGET_ISO_DATE = "2021-03-24"
TARGET_DPI = 12
TARGET_BYTES = 25_825_260_883
TARGET_MD5 = "095c20cd484ba6c4e6c27276944219f7"

MAX_TASK_BUDGET_BYTES = 60_000_000_000  # 60.000 GB absolute max additional storage
MIN_FREE_RESERVE_BYTES = 5_000_000_000  # 5.000 GB minimum free space throughout

ACQ_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "minor project data"


@dataclass(frozen=True)
class ZipCDEntry:
    """Single ZIP64 Central Directory entry with exact byte offset and checksums."""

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


def parse_zip_central_directory_from_bytes(tail_bytes: bytes, tail_start_offset: int) -> List[ZipCDEntry]:
    """Parse standard or ZIP64 Central Directory entries from the tail slice of a ZIP archive."""
    eocd_pos = tail_bytes.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise ValueError("ZIP End of Central Directory (PK\\x05\\x06) not found in tail bytes.")

    _disk, _cdd, _ed, _etot, sz, off, _cmtl = struct.unpack("<HHHHIIH", tail_bytes[eocd_pos + 4 : eocd_pos + 22])
    z64_loc = tail_bytes.rfind(b"PK\x06\x07", 0, eocd_pos)
    if z64_loc != -1:
        z64_off = struct.unpack("<Q", tail_bytes[z64_loc + 8 : z64_loc + 16])[0]
        if z64_off < tail_start_offset:
            raise ValueError(f"ZIP64 EOCD offset {z64_off} lies before tail_start_offset {tail_start_offset}.")
        pos = z64_off - tail_start_offset
        vals = struct.unpack("<4sQHHIIQQQQ", tail_bytes[pos : pos + 56])
        cd_size = vals[8]
        cd_offset = vals[9]
    else:
        cd_size = sz
        cd_offset = off

    if cd_offset < tail_start_offset:
        raise ValueError(f"Central Directory offset {cd_offset} lies before tail_start_offset {tail_start_offset}.")
    cd = tail_bytes[cd_offset - tail_start_offset : cd_offset - tail_start_offset + cd_size]
    if len(cd) != cd_size:
        raise ValueError(f"Incomplete Central Directory slice: got {len(cd)}, expected {cd_size}.")

    entries: List[ZipCDEntry] = []
    p = 0
    while p < len(cd):
        if cd[p : p + 4] != b"PK\x01\x02":
            raise ValueError(f"Unexpected signature at CD offset {p}: {cd[p:p+4]!r}")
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
            ZipCDEntry(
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


def validate_vnir_cd_entries(
    entries: Sequence[ZipCDEntry],
    expected_prefix: str = "20210324/",
) -> Dict[str, Any]:
    """Verify ZIP entries belong strictly to target VNIR date with zero traversal or SWIR files."""
    if not entries:
        raise ValueError("ZIP Central Directory contains 0 entries.")

    total_uncomp = 0
    total_comp = 0
    groups = set()
    files: List[str] = []
    for i, e in enumerate(entries):
        if i > 0 and e.local_header_offset <= entries[i - 1].local_header_offset:
            raise ValueError(f"Non-monotonic local_header_offset at entry {e.filename}.")
        if not e.filename.startswith(expected_prefix):
            raise ValueError(f"Unexpected entry outside '{expected_prefix}': '{e.filename}'.")
        if "swir" in e.filename.lower():
            raise ValueError(f"Forbidden SWIR content detected inside VNIR archive: '{e.filename}'.")
        rel = e.filename[len(expected_prefix) :].strip("/")
        if rel:
            parts = PurePosixPath(rel).parts
            if any(pt in ("", ".", "..") for pt in parts) or rel.startswith("/"):
                raise ValueError(f"Unsafe ZIP entry path: '{e.filename}'.")
            if parts[0]:
                groups.add(parts[0])
        if e.method not in (0, 8):
            raise ValueError(f"Unsupported ZIP compression method {e.method} on '{e.filename}'.")
        if not e.is_dir:
            files.append(rel)
        total_uncomp += e.uncompressed_size
        total_comp += e.compressed_size

    return {
        "total_entries": len(entries),
        "file_count": len(files),
        "group_count": len(groups),
        "groups": sorted(groups),
        "total_uncompressed_bytes": total_uncomp,
        "total_compressed_bytes": total_comp,
    }


def strip_and_resolve_staging_path(entry_name: str, expected_prefix: str, staging_dir: Path) -> Optional[Path]:
    """Strip expected top-level prefix and safely resolve path inside staging_dir."""
    if not entry_name.startswith(expected_prefix):
        raise ValueError(f"Entry '{entry_name}' lacks expected prefix '{expected_prefix}'.")
    rel = entry_name[len(expected_prefix) :]
    if not rel or rel == "/":
        return None
    posix = PurePosixPath(rel.rstrip("/"))
    if posix.is_absolute() or any(pt in ("", ".", "..") for pt in posix.parts):
        raise ValueError(f"Unsafe relative path '{rel}' in ZIP archive.")
    dest = (staging_dir / Path(*posix.parts)).resolve()
    staging_resolved = staging_dir.resolve()
    if staging_resolved != dest and staging_resolved not in dest.parents:
        raise ValueError(f"Path traversal escaped staging root: '{dest}'.")
    return dest


class SequentialByteStream:
    """Buffered byte stream reader over a chunk iterator that computes exact total bytes & MD5."""

    def __init__(self, chunk_iter_factory: Callable[[int], Any], expected_total_bytes: int):
        self._iter_factory = chunk_iter_factory
        self._expected_total = expected_total_bytes
        self.offset = 0
        self.md5 = hashlib.md5()
        self._buf = bytearray()
        self._buf_pos = 0
        self._it = None

    def _ensure_iter(self) -> None:
        if self._it is None:
            self._it = iter(self._iter_factory(self.offset))

    def read_exact(self, n: int) -> bytes:
        """Read exactly n bytes sequentially, updating wire MD5 once per wire byte."""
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
                raise EOFError(
                    f"Unexpected EOF at byte {self.offset} (needed {n - len(out)} more bytes)."
                )
            if not chunk:
                continue
            self.md5.update(chunk)
            self.offset += len(chunk)
            self._buf.extend(chunk)
        return bytes(out)

    def drain_remaining(self) -> None:
        """Consume any trailing central directory / EOCD bytes so MD5 covers complete archive."""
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


def stream_extract_zip_entries(
    stream: SequentialByteStream,
    entries: Sequence[ZipCDEntry],
    expected_prefix: str,
    staging_dir: Path,
    storage_guard: Optional[Callable[[int], None]] = None,
    chunk_size: int = 2 * 1024 * 1024,
) -> Dict[str, Any]:
    """Stream-extract ZIP entries sequentially in one pass with MD5, CRC32, and size checks."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    wire_pos = 0
    extracted_bytes = 0
    files_written = 0

    def _advance_to(target_off: int) -> None:
        nonlocal wire_pos
        if target_off < wire_pos:
            raise ValueError(f"Non-sequential offset {target_off} < current stream pos {wire_pos}.")
        gap = target_off - wire_pos
        while gap > 0:
            step = min(gap, chunk_size)
            stream.read_exact(step)
            wire_pos += step
            gap -= step

    for idx, cd_ent in enumerate(entries):
        _advance_to(cd_ent.local_header_offset)
        lh = stream.read_exact(30)
        wire_pos += 30
        if lh[:4] != b"PK\x03\x04":
            raise ValueError(f"Bad local header signature at offset {cd_ent.local_header_offset}: {lh[:4]!r}")
        _ver, _fl, _mth, _mt, _md, _crc, _csz, _usz, fnl, exl = struct.unpack("<HHHHHIIIHH", lh[4:30])
        lh_name = stream.read_exact(fnl).decode("utf-8", errors="replace")
        wire_pos += fnl
        if exl > 0:
            stream.read_exact(exl)
            wire_pos += exl
        if lh_name != cd_ent.filename:
            raise ValueError(f"Local header name '{lh_name}' != Central Directory '{cd_ent.filename}'.")

        dest_path = strip_and_resolve_staging_path(cd_ent.filename, expected_prefix, staging_dir)
        if cd_ent.is_dir:
            if dest_path is not None:
                dest_path.mkdir(parents=True, exist_ok=True)
            if cd_ent.compressed_size > 0:
                _advance_to(wire_pos + cd_ent.compressed_size)
            continue

        assert dest_path is not None
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing staging file: {dest_path}")

        crc_running = 0
        out_size = 0
        rem_comp = cd_ent.compressed_size
        decomp = zlib.decompressobj(-zlib.MAX_WBITS) if cd_ent.method == 8 else None

        with dest_path.open("wb") as out_fh:
            while rem_comp > 0:
                piece = stream.read_exact(min(chunk_size, rem_comp))
                wire_pos += len(piece)
                rem_comp -= len(piece)
                plain = decomp.decompress(piece) if decomp is not None else piece
                if plain:
                    out_fh.write(plain)
                    crc_running = zlib.crc32(plain, crc_running)
                    out_size += len(plain)
                    extracted_bytes += len(plain)
                    if storage_guard is not None and (extracted_bytes % (128 * 1024 * 1024)) < len(plain):
                        storage_guard(extracted_bytes)
            if decomp is not None:
                tail_plain = decomp.flush()
                if tail_plain:
                    out_fh.write(tail_plain)
                    crc_running = zlib.crc32(tail_plain, crc_running)
                    out_size += len(tail_plain)
                    extracted_bytes += len(tail_plain)
                if not decomp.eof:
                    raise ValueError(f"Truncated deflate stream in member '{cd_ent.filename}'.")

        if (crc_running & 0xFFFFFFFF) != cd_ent.crc32:
            raise ValueError(
                f"CRC32 mismatch for '{cd_ent.filename}': got {crc_running & 0xFFFFFFFF:#x}, "
                f"expected {cd_ent.crc32:#x}."
            )
        if out_size != cd_ent.uncompressed_size:
            raise ValueError(
                f"Uncompressed size mismatch for '{cd_ent.filename}': got {out_size}, "
                f"expected {cd_ent.uncompressed_size}."
            )
        files_written += 1
        if storage_guard is not None:
            storage_guard(extracted_bytes)

    stream.drain_remaining()
    return {
        "stream_bytes_total": stream.offset,
        "stream_md5": stream.md5.hexdigest(),
        "extracted_bytes": extracted_bytes,
        "files_written": files_written,
    }


def _statvfs_avail(path: Path) -> int:
    st = os.statvfs(path)
    return int(st.f_bavail * st.f_frsize)


def _fetch_live_dataverse_record(file_id: int) -> Dict[str, Any]:
    api_url = f"https://entrepot.recherche.data.gouv.fr/api/datasets/:persistentId/?persistentId=doi:{DATASET_DOI}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "HyperCropTask66BR1/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for item in data["data"]["latestVersion"]["files"]:
        df = item.get("dataFile", {})
        if int(df.get("id", -1)) == file_id:
            return {
                "directory_label": item.get("directoryLabel", ""),
                "id": int(df["id"]),
                "filename": df["filename"],
                "filesize": int(df["filesize"]),
                "md5": (df.get("checksum", {}).get("value") or df.get("md5", "")).lower(),
            }
    raise RuntimeError(f"File id {file_id} not found in live Dataverse catalog.")


def _fetch_tail_bytes(dl_url: str, total_size: int, tail_len: int = 262_144) -> Tuple[int, bytes]:
    start = max(0, total_size - tail_len)
    req = urllib.request.Request(
        dl_url,
        headers={"User-Agent": "HyperCropTask66BR1/1.0", "Range": f"bytes={start}-{total_size - 1}"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        if resp.status != 206:
            raise RuntimeError(f"Expected HTTP 206 Range response, got HTTP {resp.status}.")
        return start, resp.read()


def main() -> None:
    t0 = time.time()
    ts_start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    dest_dir = DATA_ROOT / f"{TARGET_DATE_RAW}{TARGET_SENSOR}"
    staging_dir = DATA_ROOT / f"_staging_{TARGET_DATE_RAW}{TARGET_SENSOR}"
    if dest_dir.exists():
        raise RuntimeError(f"Destination already exists; refusing overwrite: {dest_dir}")
    if staging_dir.exists():
        raise RuntimeError(f"Staging directory already exists: {staging_dir}")

    # 1. Fresh pre-acquisition storage check
    initial_avail = _statvfs_avail(DATA_ROOT)
    print(f"[{ts_start}] Initial statvfs free: {initial_avail / 1e9:.3f} GB")

    # 2. Cross-check live Dataverse record & tail ZIP64 Central Directory
    live_meta = _fetch_live_dataverse_record(TARGET_FILE_ID)
    if (
        live_meta["directory_label"] != "Data/VNIR"
        or live_meta["filename"] != TARGET_FILENAME
        or live_meta["filesize"] != TARGET_BYTES
        or live_meta["md5"] != TARGET_MD5
    ):
        raise RuntimeError(f"Live Dataverse metadata mismatch: {live_meta}")

    dl_url = f"https://entrepot.recherche.data.gouv.fr/api/access/datafile/{TARGET_FILE_ID}"
    tail_start, tail_bytes = _fetch_tail_bytes(dl_url, TARGET_BYTES)
    cd_entries = parse_zip_central_directory_from_bytes(tail_bytes, tail_start)
    cd_summary = validate_vnir_cd_entries(cd_entries, expected_prefix=f"{TARGET_DATE_RAW}/")
    exact_uncomp = cd_summary["total_uncompressed_bytes"]

    if exact_uncomp > MAX_TASK_BUDGET_BYTES:
        raise RuntimeError(
            f"Uncompressed size {exact_uncomp} exceeds 60 GB cap ({MAX_TASK_BUDGET_BYTES})."
        )
    if initial_avail - exact_uncomp < MIN_FREE_RESERVE_BYTES:
        raise RuntimeError(
            f"Insufficient free space for streaming extraction + 5 GB reserve: "
            f"avail={initial_avail/1e9:.3f} GB, needed={(exact_uncomp + MIN_FREE_RESERVE_BYTES)/1e9:.3f} GB."
        )

    print(
        f"Verified ZIP64 CD: {cd_summary['total_entries']} entries, {cd_summary['file_count']} files, "
        f"{cd_summary['group_count']} groups, exact_uncomp={exact_uncomp / 1e9:.3f} GB. "
        f"Starting single-pass streaming extract -> {staging_dir.name}"
    )

    # 3. Single-pass HTTPS streaming extract with Range-resilient socket reconnect & live storage guard
    min_free_observed = initial_avail
    peak_extracted = 0
    last_log_gb = -1.0

    def _storage_guard(cur_extracted: int) -> None:
        nonlocal min_free_observed, peak_extracted, last_log_gb
        peak_extracted = max(peak_extracted, cur_extracted)
        if cur_extracted > MAX_TASK_BUDGET_BYTES:
            raise RuntimeError(f"Task storage cap breached: {cur_extracted} > {MAX_TASK_BUDGET_BYTES}")
        cur_free = _statvfs_avail(DATA_ROOT)
        min_free_observed = min(min_free_observed, cur_free)
        if cur_free < MIN_FREE_RESERVE_BYTES:
            raise RuntimeError(
                f"5 GB free-space reserve breached during extraction: free={cur_free / 1e9:.3f} GB"
            )
        cur_gb = cur_extracted / 1e9
        if cur_gb - last_log_gb >= 5.0:
            last_log_gb = cur_gb
            print(f"  progress: extracted={cur_gb:.2f} / {exact_uncomp/1e9:.2f} GB | free={cur_free/1e9:.2f} GB")

    def _chunk_iter(start_offset: int):
        cur = start_offset
        attempts = 0
        while cur < TARGET_BYTES:
            try:
                hdrs = {"User-Agent": "HyperCropTask66BR1/1.0"}
                if cur > 0:
                    hdrs["Range"] = f"bytes={cur}-{TARGET_BYTES - 1}"
                req = urllib.request.Request(dl_url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=90) as resp:
                    if cur > 0 and resp.status != 206:
                        raise RuntimeError(f"Resume expected HTTP 206, got {resp.status}")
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
                    raise RuntimeError(f"Streaming failed after {attempts} retries at byte {cur}: {exc}") from exc
                print(f"  transient stream interruption at byte {cur:,} (retry {attempts}): {exc}")
                time.sleep(min(15, 2 * attempts))

    stream = SequentialByteStream(_chunk_iter, expected_total_bytes=TARGET_BYTES)
    stream_res = stream_extract_zip_entries(
        stream=stream,
        entries=cd_entries,
        expected_prefix=f"{TARGET_DATE_RAW}/",
        staging_dir=staging_dir,
        storage_guard=_storage_guard,
    )

    if stream_res["stream_bytes_total"] != TARGET_BYTES:
        raise RuntimeError(
            f"Stream byte mismatch: got {stream_res['stream_bytes_total']}, expected {TARGET_BYTES}."
        )
    if stream_res["stream_md5"] != TARGET_MD5:
        raise RuntimeError(
            f"Stream MD5 mismatch: got {stream_res['stream_md5']}, expected {TARGET_MD5}."
        )
    print(f"Stream MD5 verified exact match: {stream_res['stream_md5']} ({stream_res['files_written']} files)")

    # 4. Run full ENVI, binary zero-line, header, and CSV integrity audit on staging before commit
    staging_folder_name = staging_dir.name
    integ = audit_wheat_septoria_integrity(
        DATA_ROOT,
        scan_binary_payloads=True,
        folder_filter=[staging_folder_name],
        date_dpi_map={TARGET_ISO_DATE: TARGET_DPI},
    )
    print(
        f"Staging integrity audit: total={len(integ.groups)}, clean={len(integ.valid_clean_groups)}, "
        f"zero={len(integ.all_zero_groups)}, partial_zero={len(integ.partial_zero_groups)}, "
        f"trunc={len(integ.truncated_binary_groups)}, null_csv={len(integ.null_byte_csv_files)}"
    )

    # Atomic commit staging -> 20210324VNIR only after MD5 + CRC32 + integrity audit complete
    shutil.move(str(staging_dir), str(dest_dir))
    print(f"Committed verified directory: {dest_dir}")

    # 5. Re-run integrity & loader check against committed 20210324VNIR
    integ_final = audit_wheat_septoria_integrity(
        DATA_ROOT,
        scan_binary_payloads=True,
        folder_filter=[dest_dir.name],
        date_dpi_map={TARGET_ISO_DATE: TARGET_DPI},
    )

    sample_cubes = []
    for g in integ_final.groups:
        if not g.is_clean:
            continue
        c_path = Path(g.folder_path) / f"{g.group_id}.hyspex"
        h_path = Path(g.folder_path) / f"{g.group_id}.hdr"
        cube = load_envi_cube(
            c_path,
            hdr_path=h_path,
            use_memmap=True,
            reject_all_zero=True,
            reject_partial_zero=True,
        )
        arr = np.asarray(cube.cube)
        has_nan_inf = bool(np.isnan(arr).any() or np.isinf(arr).any()) if np.issubdtype(arr.dtype, np.floating) else False
        ign = cube.metadata.get("data_ignore_value")
        ign_frac = float(np.mean(arr == int(ign))) if ign is not None else 0.0
        sample_cubes.append(
            {
                "group_id": g.group_id,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "wl_count": int(len(cube.wavelengths)) if cube.wavelengths is not None else 0,
                "wl_min": float(cube.wavelengths.min()) if cube.wavelengths is not None else None,
                "wl_max": float(cube.wavelengths.max()) if cube.wavelengths is not None else None,
                "data_ignore_value": ign,
                "ignore_value_frac": round(ign_frac, 6),
                "has_nan_inf": has_nan_inf,
                "acquisition_date": cube.metadata.get("acquisition_date"),
                "radiometric_status": cube.radiometric_status,
            }
        )
        del cube
        if len(sample_cubes) >= 5:
            break

    final_avail = _statvfs_avail(DATA_ROOT)
    min_free_observed = min(min_free_observed, final_avail)

    manifest = {
        "task": "Task 6.6B-R1 — Controlled VNIR Acquisition and Validation (2021-03-24, 12 dpi)",
        "dataset_doi": DATASET_DOI,
        "repository_url": REPOSITORY_URL,
        "acquisition_date": TARGET_ISO_DATE,
        "dpi": TARGET_DPI,
        "sensor": TARGET_SENSOR,
        "original_archive": {
            "file_id": TARGET_FILE_ID,
            "filename": TARGET_FILENAME,
            "official_size_bytes": TARGET_BYTES,
            "official_md5": TARGET_MD5,
            "stream_bytes_verified": stream_res["stream_bytes_total"],
            "stream_md5_verified": stream_res["stream_md5"],
            "md5_match": stream_res["stream_md5"] == TARGET_MD5,
            "acquisition_method": "single_pass_https_streaming_zip64_to_staging",
            "local_zip_saved": False,
        },
        "storage_monitoring": {
            "initial_statvfs_avail_bytes": initial_avail,
            "initial_statvfs_avail_gb": round(initial_avail / 1e9, 3),
            "peak_task_consumption_bytes": peak_extracted,
            "peak_task_consumption_gb": round(peak_extracted / 1e9, 3),
            "min_free_observed_bytes": min_free_observed,
            "min_free_observed_gb": round(min_free_observed / 1e9, 3),
            "final_statvfs_avail_bytes": final_avail,
            "final_statvfs_avail_gb": round(final_avail / 1e9, 3),
            "max_budget_gb": 60.0,
            "min_reserve_gb": 5.0,
            "budget_ok": peak_extracted <= MAX_TASK_BUDGET_BYTES,
            "reserve_ok": min_free_observed >= MIN_FREE_RESERVE_BYTES,
        },
        "extraction_summary": {
            "timestamp_utc_start": ts_start,
            "timestamp_utc_end": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds": round(time.time() - t0, 2),
            "destination": str(dest_dir),
            "zip_entries_total": cd_summary["total_entries"],
            "files_extracted": stream_res["files_written"],
            "extracted_bytes": stream_res["extracted_bytes"],
            "groups_found": cd_summary["group_count"],
        },
        "integrity_summary": integ_final.summary(),
        "group_issues": [
            {
                "group_id": g.group_id,
                "payload_status": g.payload_status,
                "zero_lines": g.binary_inspection.zero_lines_count if g.binary_inspection else 0,
                "issues": g.issues,
            }
            for g in integ_final.groups
            if g.issues or not g.is_clean
        ],
        "sample_cubes_verified": sample_cubes,
    }
    out_json = ACQ_DIR / "validation_20210324VNIR.json"
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved -> {out_json} (total elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
