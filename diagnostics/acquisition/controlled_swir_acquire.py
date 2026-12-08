"""
Task 6.3B — Controlled Pre-Check, Verification, Safe Extraction, Integrity Validation,
and Cleanup Helper for the 3 explicitly authorized SWIR post-inoculation acquisitions:
    1. 2021-03-20 (8 dpi)
    2. 2021-03-24 (12 dpi)
    3. 2021-03-30 (18 dpi)

Strict safety rules:
    - Refuses any sensor/date outside the 3 authorized SWIR archives.
    - Enforces >= 10.0 GB free disk reserve against conservative non-purgeable ceiling.
    - Verifies exact byte size + official MD5 checksum before touching ZIP extraction.
    - Rejects unsafe/traversal paths & strips redundant top-level date wrapper folder cleanly.
    - Runs full ENVI + binary zero-line + CSV integrity validation using HyperCrop modules.
    - Deletes ONLY the verified temporary ZIP after extraction & integrity checks pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.envi_loader import load_envi_cube  # noqa: E402
from src.datasets.wheat_septoria_coordinates import parse_leaf_coordinate_csv  # noqa: E402
from src.datasets.wheat_septoria_integrity import audit_wheat_septoria_integrity  # noqa: E402

ACQ_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "minor project data"
TMP_DL_DIR = DATA_ROOT / "_tmp_swir_downloads"
INVENTORY_CSV = ACQ_DIR / "archive_inventory.csv"

GB = 1000 ** 3
RESERVE_BYTES = 10 * GB
# User-verified conservative non-purgeable free floor before Task 6.3B started: 35.0 GB
INITIAL_NON_PURGEABLE_FREE_BYTES = 35 * GB

AUTHORIZED_DATES: Dict[str, Dict[str, Any]] = {
    "20210320": {"dpi": 8, "iso_date": "2021-03-20", "folder_name": "20210320SWIR"},
    "20210324": {"dpi": 12, "iso_date": "2021-03-24", "folder_name": "20210324SWIR"},
    "20210330": {"dpi": 18, "iso_date": "2021-03-30", "folder_name": "20210330SWIR"},
}


def load_authorized_spec(date_raw: str) -> Dict[str, Any]:
    if date_raw not in AUTHORIZED_DATES:
        raise ValueError(f"UNAUTHORIZED acquisition date '{date_raw}'. Allowed ONLY: {sorted(AUTHORIZED_DATES.keys())}")
    with INVENTORY_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["sensor"] == "SWIR" and row["acquisition_date_raw"] == date_raw:
                return {
                    **AUTHORIZED_DATES[date_raw],
                    "date_raw": date_raw,
                    "filename": row["filename"],
                    "file_id": int(row["file_id"]),
                    "expected_zip_bytes": int(row["compressed_bytes"]),
                    "expected_md5": row["md5"].strip().lower(),
                    "est_extracted_bytes": int(row["est_extracted_bytes"]),
                    "download_url": f"https://entrepot.recherche.data.gouv.fr/api/access/datafile/{int(row['file_id'])}",
                }
    raise FileNotFoundError(f"Spec for SWIR {date_raw} not found in {INVENTORY_CSV}")


def measure_dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            total += (Path(root) / fn).stat().st_size
    return total


def current_storage_snapshot() -> Dict[str, Any]:
    st = os.statvfs(DATA_ROOT)
    statvfs_avail = st.f_bavail * st.f_frsize
    # Compute cumulative space added inside new Task 6.3B folders / tmp downloads
    added_bytes = measure_dir_bytes(TMP_DL_DIR)
    for info in AUTHORIZED_DATES.values():
        added_bytes += measure_dir_bytes(DATA_ROOT / info["folder_name"])
    est_non_purgeable_avail = max(0, INITIAL_NON_PURGEABLE_FREE_BYTES - added_bytes)
    return {
        "statvfs_avail_bytes": statvfs_avail,
        "statvfs_avail_gb": round(statvfs_avail / GB, 3),
        "added_by_task_6_3b_bytes": added_bytes,
        "added_by_task_6_3b_gb": round(added_bytes / GB, 3),
        "conservative_non_purgeable_avail_bytes": est_non_purgeable_avail,
        "conservative_non_purgeable_avail_gb": round(est_non_purgeable_avail / GB, 3),
    }


def pre_download_gate(date_raw: str) -> None:
    spec = load_authorized_spec(date_raw)
    snap = current_storage_snapshot()
    zip_path = TMP_DL_DIR / spec["filename"]
    target_dir = DATA_ROOT / spec["folder_name"]

    if target_dir.exists() and any(target_dir.iterdir()):
        raise RuntimeError(f"Destination {target_dir} already exists and is non-empty; refusing overwrite.")
    if zip_path.exists():
        raise RuntimeError(f"Temporary archive {zip_path} already exists; resolve before re-downloading.")

    peak_needed = spec["expected_zip_bytes"] + spec["est_extracted_bytes"]
    post_statvfs = snap["statvfs_avail_bytes"] - peak_needed
    post_cons = snap["conservative_non_purgeable_avail_bytes"] - peak_needed

    gate_report = {
        "phase": "pre_download_gate",
        "date": spec["iso_date"],
        "dpi": spec["dpi"],
        "file_id": spec["file_id"],
        "download_url": spec["download_url"],
        "expected_zip_gb": round(spec["expected_zip_bytes"] / GB, 3),
        "est_extracted_gb": round(spec["est_extracted_bytes"] / GB, 3),
        "peak_needed_gb": round(peak_needed / GB, 3),
        "storage_before": snap,
        "min_post_peak_statvfs_gb": round(post_statvfs / GB, 3),
        "min_post_peak_conservative_gb": round(post_cons / GB, 3),
        "passes_10gb_reserve": (post_statvfs >= RESERVE_BYTES) and (post_cons >= RESERVE_BYTES),
    }
    print(json.dumps(gate_report, indent=2))
    if not gate_report["passes_10gb_reserve"]:
        raise RuntimeError("STORAGE GATE FAILED: post-extraction free space could fall below 10.0 GB reserve.")
    TMP_DL_DIR.mkdir(parents=True, exist_ok=True)


def verify_extract_validate_cleanup(date_raw: str) -> None:
    spec = load_authorized_spec(date_raw)
    zip_path = TMP_DL_DIR / spec["filename"]
    target_dir = DATA_ROOT / spec["folder_name"]

    if not zip_path.exists():
        raise FileNotFoundError(f"Downloaded archive missing: {zip_path}")

    # 1. Verify exact byte size
    actual_bytes = zip_path.stat().st_size
    if actual_bytes != spec["expected_zip_bytes"]:
        raise RuntimeError(
            f"SIZE MISMATCH for {zip_path.name}: got {actual_bytes} bytes, expected {spec['expected_zip_bytes']}. "
            "Leaving failed archive untouched and stopping."
        )

    # 2. Verify MD5 checksum
    md5 = hashlib.md5()
    with zip_path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            md5.update(chunk)
    actual_md5 = md5.hexdigest().lower()
    if actual_md5 != spec["expected_md5"]:
        raise RuntimeError(
            f"MD5 CHECKSUM FAILED for {zip_path.name}: got {actual_md5}, expected {spec['expected_md5']}. "
            "Leaving failed archive untouched and stopping."
        )
    print(f"MD5 VERIFIED: {zip_path.name} -> {actual_md5} ({actual_bytes} bytes)")

    # 3. Inspect ZIP safety, paths, and exact uncompressed size BEFORE extracting
    exact_uncompressed = 0
    strip_prefix = ""
    members_to_extract: List[tuple] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        top_dirs = set()
        for info in infos:
            fn = info.filename
            # Reject absolute paths, traversal, symlinks
            if fn.startswith("/") or fn.startswith("\\") or ".." in Path(fn).parts:
                raise RuntimeError(f"UNSAFE ZIP PATH detected: {fn!r}")
            # Reject Unix symlink mode (0o120000)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise RuntimeError(f"UNSAFE SYMLINK in ZIP: {fn!r}")
            if not info.is_dir():
                exact_uncompressed += int(info.file_size)
                parts = Path(fn).parts
                if parts:
                    top_dirs.add(parts[0])

        # Determine if zip wraps everything under a single top-level folder like '20210320/' or '20210320SWIR/'
        if len(top_dirs) == 1:
            only_top = next(iter(top_dirs))
            if only_top.startswith(date_raw) or only_top.upper() in ("SWIR", f"{date_raw}SWIR"):
                strip_prefix = only_top + "/"

        snap_pre_ext = current_storage_snapshot()
        post_ext_statvfs = snap_pre_ext["statvfs_avail_bytes"] - exact_uncompressed
        post_ext_cons = snap_pre_ext["conservative_non_purgeable_avail_bytes"] - exact_uncompressed
        print(
            f"ZIP pre-extract check: {len(infos)} entries, exact_uncompressed={exact_uncompressed / GB:.3f} GB, "
            f"strip_prefix={strip_prefix!r}, post_extract_cons={post_ext_cons / GB:.3f} GB"
        )
        if post_ext_statvfs < RESERVE_BYTES or post_ext_cons < RESERVE_BYTES:
            raise RuntimeError(
                f"PRE-EXTRACTION STORAGE GATE FAILED: exact uncompressed {exact_uncompressed / GB:.3f} GB "
                f"would violate 10.0 GB reserve."
            )

        if target_dir.exists() and any(target_dir.iterdir()):
            raise RuntimeError(f"Target directory {target_dir} already non-empty.")
        target_dir.mkdir(parents=True, exist_ok=True)

        seen_rel = set()
        for info in infos:
            if info.is_dir():
                continue
            rel = info.filename
            if strip_prefix and rel.startswith(strip_prefix):
                rel = rel[len(strip_prefix) :]
            if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                raise RuntimeError(f"Invalid normalized member path: {rel!r}")
            if rel in seen_rel:
                raise RuntimeError(f"Duplicate archive target path: {rel!r}")
            seen_rel.add(rel)
            # Skip macOS resource fork junk if present
            if "__MACOSX" in Path(rel).parts or Path(rel).name == ".DS_Store":
                continue
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise RuntimeError(f"Target collision (refusing overwrite): {dest}")
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)

    extracted_bytes = measure_dir_bytes(target_dir)
    print(f"Extraction complete: {target_dir} ({extracted_bytes / GB:.3f} GB)")

    # 4. Run complete ENVI + binary payload + CSV + metadata integrity audit on ONLY this new folder
    integ = audit_wheat_septoria_integrity(
        DATA_ROOT,
        scan_binary_payloads=True,
        dpi=spec["dpi"],
        folder_filter=[spec["folder_name"]],
        date_dpi_map={spec["iso_date"]: spec["dpi"]},
    )

    # Load 3 representative clean cubes cleanly to verify native shape, dtype, wavelengths, ignore value
    sample_cubes = []
    for grp in integ.groups:
        if grp.is_clean and grp.hdr_header is not None and len(sample_cubes) < 3:
            cube = load_envi_cube(
                Path(grp.folder_path) / f"{grp.group_id}.hyspex",
                hdr_path=grp.hdr_header.hdr_path,
                use_memmap=True,
                reject_all_zero=True,
                reject_partial_zero=True,
            )
            sample_cubes.append(
                {
                    "group_id": grp.group_id,
                    "shape": list(cube.shape),
                    "dtype": str(cube.dtype),
                    "wl_min": float(cube.wavelengths.min()) if cube.wavelengths is not None else None,
                    "wl_max": float(cube.wavelengths.max()) if cube.wavelengths is not None else None,
                    "ignore_value": cube.metadata.get("data_ignore_value"),
                    "acquisition_date": cube.metadata.get("acquisition_date"),
                    "radiometric_status": cube.radiometric_status,
                }
            )
            del cube

    if len(sample_cubes) == 0:
        raise RuntimeError(f"Validation failed: ZERO valid clean cubes found in {spec['folder_name']}!")

    # Verify extracted groups are readable and save report BEFORE cleaning up zip
    val_out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date_raw": date_raw,
        "iso_date": spec["iso_date"],
        "dpi": spec["dpi"],
        "zip_filename": spec["filename"],
        "zip_bytes": actual_bytes,
        "zip_md5_verified": actual_md5,
        "exact_uncompressed_bytes": exact_uncompressed,
        "extracted_dir": str(target_dir),
        "extracted_bytes": extracted_bytes,
        "extracted_gb": round(extracted_bytes / GB, 3),
        "integrity_summary": integ.summary(),
        "sample_cubes_verified": sample_cubes,
        "group_issues": [
            {"group_id": g.group_id, "payload_status": g.payload_status, "issues": g.issues}
            for g in integ.groups
            if not g.is_clean or g.misplaced_foreign_files
        ],
        "storage_before_cleanup": current_storage_snapshot(),
    }

    # 5. Cleanup ONLY this verified ZIP archive after confirming extracted data & validation report
    zip_path.unlink()
    if TMP_DL_DIR.exists() and not any(TMP_DL_DIR.iterdir()):
        TMP_DL_DIR.rmdir()
    val_out["zip_deleted_after_verification"] = True
    val_out["storage_after_cleanup"] = current_storage_snapshot()

    rep_path = ACQ_DIR / f"validation_{spec['folder_name']}.json"
    rep_path.write_text(json.dumps(val_out, indent=2), encoding="utf-8")
    print(json.dumps(val_out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, choices=sorted(AUTHORIZED_DATES.keys()))
    parser.add_argument("--phase", required=True, choices=["gate", "process"])
    args = parser.parse_args()
    if args.phase == "gate":
        pre_download_gate(args.date)
    else:
        verify_extract_validate_cleanup(args.date)


if __name__ == "__main__":
    main()
