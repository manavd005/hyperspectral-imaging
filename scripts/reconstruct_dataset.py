#!/usr/bin/env python3
"""
Portable Dataset Reconstruction & Validation CLI for Wheat Septoria (DOI: 10.57745/WVP0FJ).

Examples:
    # List all 6 documented acquisitions from data/dataset_manifest.json
    python scripts/reconstruct_dataset.py --list

    # Dry-run feasibility check for 2021-03-24 VNIR (no download)
    python scripts/reconstruct_dataset.py --sensor VNIR --date 2021-03-24 --dry-run

    # Reconstruct metadata CSVs + one specific SWIR acquisition (e.g. 2021-03-30, 18 dpi)
    python scripts/reconstruct_dataset.py --sensor SWIR --date 2021-03-30

    # Reconstruct ALL 6 documented acquisitions sequentially into WHEAT_SEPTORIA_DATA_DIR
    python scripts/reconstruct_dataset.py --all --data-root "/path/to/external_ssd/wheat_septoria"

    # Validate already-extracted local folders without downloading anything
    python scripts/reconstruct_dataset.py --all --verify-only
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.wheat_septoria_reconstruct import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    ensure_metadata_files,
    load_dataset_manifest,
    reconstruct_acquisition,
    select_acquisitions,
    validate_reconstructed_acquisition,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct and validate documented Wheat Septoria acquisitions (doi:10.57745/WVP0FJ)."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Path to dataset_manifest.json")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("WHEAT_SEPTORIA_DATA_DIR", "minor project data"),
        help="Target dataset root directory (default: $WHEAT_SEPTORIA_DATA_DIR or 'minor project data')",
    )
    parser.add_argument("--sensor", choices=["VNIR", "SWIR", "ALL"], default=None, help="Filter by sensor")
    parser.add_argument("--date", action="append", default=None, help="Filter by date (YYYY-MM-DD or YYYYMMDD); repeatable")
    parser.add_argument("--id", dest="acq_ids", action="append", default=None, help="Exact acquisition_id (e.g. 20210324VNIR)")
    parser.add_argument("--all", action="store_true", help="Select all documented acquisitions")
    parser.add_argument("--metadata-only", action="store_true", help="Fetch/verify only dataverse_files CSV metadata")
    parser.add_argument("--min-reserve-gb", type=float, default=float(os.environ.get("HSI_MIN_RESERVE_GB", "5.0")), help="Minimum free space reserve in GB (default: 5.0)")
    parser.add_argument("--dry-run", action="store_true", help="Check manifest & disk space without downloading")
    parser.add_argument("--verify-only", action="store_true", help="Validate existing local acquisitions without downloading")
    parser.add_argument("--skip-binary-scan", action="store_true", help="Skip line-by-line zero-payload check during verify")
    parser.add_argument("--list", action="store_true", help="Print documented acquisitions and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_dataset_manifest(args.manifest)
    data_root = Path(args.data_root)
    reserve_bytes = int(args.min_reserve_gb * 1_000_000_000)

    if args.list:
        print(f"Dataset: {manifest['dataset_title']} (DOI: {manifest['dataset_doi']})")
        for a in manifest["acquisitions"]:
            print(
                f"  - {a['acquisition_id']:14s} | {a['sensor']:4s} | {a['acquisition_date']} (dpi={a['dpi']:>2d}) | "
                f"id={a['file_id']} | zip={a['compressed_bytes']/1e9:6.3f} GB | ext={a['expected_extracted_bytes']/1e9:6.3f} GB | md5={a['checksum']}"
            )
        return 0

    meta_res = ensure_metadata_files(manifest, data_root, dry_run=(args.dry_run or args.verify_only))
    print("Metadata CSVs:", json.dumps(meta_res, indent=2))
    if args.metadata_only:
        return 0

    if not args.all and not args.sensor and not args.date and not args.acq_ids:
        print("Specify --all, --sensor, --date, --id, --metadata-only, or --list.", file=sys.stderr)
        return 2

    selected = select_acquisitions(
        manifest,
        sensor=args.sensor,
        dates=args.date,
        acquisition_ids=args.acq_ids,
    )
    if not selected:
        print("No manifest acquisitions matched your filter criteria.", file=sys.stderr)
        return 2

    summary = []
    for acq in selected:
        if args.verify_only:
            target_dir = data_root / acq["extracted_dir"]
            if not target_dir.exists():
                summary.append({"acquisition_id": acq["acquisition_id"], "status": "not_present_locally"})
                continue
            val = validate_reconstructed_acquisition(
                acq, data_root, scan_binary_payloads=not args.skip_binary_scan
            )
            summary.append({"acquisition_id": acq["acquisition_id"], "status": "validated", "validation": val})
        else:
            res = reconstruct_acquisition(
                acq=acq,
                manifest=manifest,
                data_root=data_root,
                min_reserve_bytes=reserve_bytes,
                dry_run=args.dry_run,
                scan_binary_payloads=not args.skip_binary_scan,
            )
            summary.append(res)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
