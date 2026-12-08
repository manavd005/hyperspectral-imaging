"""
Fast Binary Payload Integrity Scan across all .hyspex cubes in
20210311VNIR and 20210311SWIR: checks file size match and whether
lines in the leaf region (middle lines) are all-zero (e.g. partial download).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from inspect_roi_geometry import parse_hdr

DATA_ROOT = Path("minor project data")


def scan_hyspex_integrity(folder: str) -> dict:
    p = DATA_ROOT / folder
    total = 0
    size_mismatch = []
    partial_zero_cubes = []
    ok_count = 0

    for hys_p in sorted(p.rglob("*.hyspex")):
        if hys_p.name.startswith("._"):
            continue
        hdr_p = hys_p.with_suffix(".hdr")
        if not hdr_p.exists():
            size_mismatch.append((str(hys_p), "missing .hdr"))
            continue
        total += 1
        hdr = parse_hdr(hdr_p)
        lines, samples, bands, offset = hdr["lines"], hdr["samples"], hdr["bands"], hdr["header_offset"]
        expected_bytes = offset + lines * samples * bands * 2
        actual_bytes = hys_p.stat().st_size
        if actual_bytes != expected_bytes:
            size_mismatch.append((str(hys_p), f"expected {expected_bytes}, got {actual_bytes}"))
            continue

        # Memory-map cube without loading full file into RAM
        mm = np.memmap(hys_p, dtype="<u2", mode="r", offset=offset, shape=(lines, bands, samples))
        # Check whether any line has max == 0 across all bands/samples
        line_max = mm[:, ::10, ::8].max(axis=(1, 2))
        zero_lines = np.where(line_max == 0)[0]
        if len(zero_lines) > 0:
            partial_zero_cubes.append({
                "file": str(hys_p),
                "zero_line_count": int(len(zero_lines)),
                "first_zero_line": int(zero_lines[0]),
                "last_zero_line": int(zero_lines[-1]),
            })
        else:
            ok_count += 1

    return {
        "total_hyspex": total,
        "ok_non_zero_cubes": ok_count,
        "size_mismatch": size_mismatch,
        "partial_zero_cubes_count": len(partial_zero_cubes),
        "partial_zero_cubes": partial_zero_cubes,
    }


if __name__ == "__main__":
    print(json.dumps({
        "VNIR": scan_hyspex_integrity("20210311VNIR"),
        "SWIR": scan_hyspex_integrity("20210311SWIR"),
    }, indent=2))
