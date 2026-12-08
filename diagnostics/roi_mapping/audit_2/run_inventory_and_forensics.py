"""
Audit 2 — Part 1: Complete 96-Group Dataset Inventory, Problematic Cube Forensics,
and Missing Header / Null-Byte CSV Investigation.

Outputs:
    - diagnostics/roi_mapping/audit_2/dataset_inventory.csv
    - diagnostics/roi_mapping/audit_2/problematic_vnir_groups.csv
    - diagnostics/roi_mapping/audit_2/inventory_and_forensics_summary.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

DATA_ROOT = Path("minor project data")
OUT_DIR = Path("diagnostics/roi_mapping/audit_2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROBLEMATIC_VNIR = ["09_G", "10_G", "13_G", "14_G", "15_G", "16_G", "19_G", "25_G"]
MISSING_HDR_VNIR = ["17_G", "20_G", "26_G"]


def parse_hdr_full(hdr_path: Path) -> Dict[str, Any]:
    text = hdr_path.read_text(encoding="utf-8", errors="replace")
    meta: Dict[str, Any] = {}
    for key in (
        "samples", "lines", "bands", "header offset", "data type",
        "interleave", "byte order", "data ignore value",
        "acquisition date", "acquisition start time", "Number of frames",
    ):
        m = re.search(rf"(?im)^\s*{re.escape(key)}\s*=?\s*([^\r\n{{}}]+)", text)
        if m:
            val = m.group(1).strip()
            k = key.lower().replace(" ", "_")
            try:
                meta[k] = int(val)
            except ValueError:
                meta[k] = val
    wl_m = re.search(r"(?is)wavelength\s*=\s*\{([^}]*)\}", text)
    if wl_m:
        wls = [float(x.strip()) for x in wl_m.group(1).replace("\n", " ").split(",") if x.strip()]
        meta["wavelength_count"] = len(wls)
        meta["wavelengths"] = wls
    return meta


def parse_metadata_leaf_counts() -> Dict[str, Dict[str, Optional[int]]]:
    """Read expected leaf counts at date 0 dpi (and -1 dpi) from VNIR_data.csv and SWIR_data.csv."""
    result: Dict[str, Dict[str, Optional[int]]] = {"VNIR": {}, "SWIR": {}}
    for sensor, fname in [("VNIR", "VNIR_data.csv"), ("SWIR", "SWIR_data.csv")]:
        p = DATA_ROOT / "dataverse_files" / "Data annotation" / fname
        lines = p.read_text(encoding="latin-1").splitlines()
        # Row 2 (index 2) has dpi headers, row 3 has G/D headers, rows 4..51 have Pots 01..48
        # Columns: 0=Pot, 1=Genotype, 2=Treatment, 3=dpi-1_G, 4=dpi-1_D, 5=dpi0_G, 6=dpi0_D
        for row_str in lines[4:52]:
            cols = row_str.split(";")
            if len(cols) < 7:
                continue
            pot = cols[0].strip().zfill(2)
            for side, c_idx in [("G", 5), ("D", 6)]:
                val_s = cols[c_idx].strip()
                try:
                    result[sensor][f"{pot}_{side}"] = int(val_s) if val_s not in ("", "NA") else None
                except ValueError:
                    result[sensor][f"{pot}_{side}"] = None
    return result


def inspect_csv_file(csv_path: Path) -> Tuple[str, int]:
    """Return (status, row_count): 'valid', 'empty', or 'null_or_corrupt'."""
    if not csv_path.exists():
        return "missing", 0
    raw = csv_path.read_bytes()
    if len(raw) == 0:
        return "empty", 0
    if b"\x00" in raw:
        n_null = raw.count(b"\x00")
        return f"null_bytes({n_null}/{len(raw)})", 0
    try:
        arr = np.loadtxt(csv_path, delimiter=",", dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return "valid", int(len(arr))
    except Exception as exc:
        return f"parse_error({str(exc)[:40]})", 0


def find_misplaced_files(folder: Path) -> Dict[str, List[str]]:
    """Map prefix (e.g. '32_G') -> list of files located in a differently named group directory."""
    misplaced: Dict[str, List[str]] = {}
    for d in sorted(folder.iterdir()):
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            if not f.name.startswith(d.name):
                # Infer intended group prefix like '32_G' or '18_D'
                m = re.match(r"^(\d+_[DG])", f.name)
                key = m.group(1) if m else "unknown"
                misplaced.setdefault(key, []).append(str(f))
    return misplaced


def build_sensor_inventory(sensor: str, folder_name: str, expected_leaf_counts: Dict[str, Optional[int]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    sensor_dir = DATA_ROOT / folder_name
    misplaced_by_target = find_misplaced_files(sensor_dir)
    expected_groups = [f"{pot:02d}_{side}" for pot in range(1, 49) for side in ("G", "D")]

    rows: List[Dict[str, Any]] = []
    counts = {
        "expected_groups": len(expected_groups),
        "existing_group_folders": 0,
        "missing_group_folders": 0,
        "hdr_files_in_own_folder": 0,
        "hyspex_files_in_own_folder": 0,
        "complete_hdr_hyspex_pairs_own_folder": 0,
        "valid_non_zero_payloads": 0,
        "zero_or_partial_zero_payloads": 0,
        "missing_hdr_with_hyspex": 0,
        "missing_jpg_in_own_folder": 0,
        "misplaced_groups_count": len(misplaced_by_target),
        "total_expected_leaves_dpi0": 0,
        "valid_leaf_csvs": 0,
        "unreadable_null_leaf_csvs": 0,
        "missing_leaf_csvs": 0,
    }

    for g in expected_groups:
        grp_dir = sensor_dir / g
        dir_exists = grp_dir.is_dir()
        if dir_exists:
            counts["existing_group_folders"] += 1
        else:
            counts["missing_group_folders"] += 1

        hdr_p = grp_dir / f"{g}.hdr"
        hys_p = grp_dir / f"{g}.hyspex"
        jpg_p = grp_dir / f"{g}.jpg"

        has_hdr = hdr_p.is_file()
        has_hys = hys_p.is_file()
        has_jpg = jpg_p.is_file()

        if has_hdr:
            counts["hdr_files_in_own_folder"] += 1
        if has_hys:
            counts["hyspex_files_in_own_folder"] += 1
        if has_hdr and has_hys:
            counts["complete_hdr_hyspex_pairs_own_folder"] += 1
        if has_hys and not has_hdr:
            counts["missing_hdr_with_hyspex"] += 1
        if dir_exists and not has_jpg:
            counts["missing_jpg_in_own_folder"] += 1

        # Payload inspection
        payload_status = "missing"
        zero_lines_cnt = 0
        total_lines = 0
        acq_date = ""
        size_match = False

        if has_hdr and has_hys:
            hdr = parse_hdr_full(hdr_p)
            acq_date = str(hdr.get("acquisition_date", ""))
            lines, samples, bands, offset = hdr["lines"], hdr["samples"], hdr["bands"], hdr["header_offset"]
            total_lines = lines
            expected_bytes = offset + lines * samples * bands * 2
            actual_bytes = hys_p.stat().st_size
            size_match = (actual_bytes == expected_bytes)
            if not size_match:
                payload_status = f"size_mismatch({actual_bytes}!={expected_bytes})"
            else:
                mm = np.memmap(hys_p, dtype="<u2", mode="r", offset=offset, shape=(lines, bands, samples))
                line_max = mm[:, ::8, ::4].max(axis=(1, 2))
                zero_lines = np.where(line_max == 0)[0]
                zero_lines_cnt = int(len(zero_lines))
                if zero_lines_cnt == 0:
                    payload_status = "valid_non_zero"
                    counts["valid_non_zero_payloads"] += 1
                elif zero_lines_cnt == lines:
                    payload_status = "all_zero"
                    counts["zero_or_partial_zero_payloads"] += 1
                else:
                    payload_status = "partial_zero"
                    counts["zero_or_partial_zero_payloads"] += 1
        elif has_hys and not has_hdr:
            payload_status = f"missing_hdr(bytes={hys_p.stat().st_size})"

        # Leaf CSV checks against expected metadata count at 0 dpi
        exp_leaves = expected_leaf_counts.get(g)
        if exp_leaves is not None:
            counts["total_expected_leaves_dpi0"] += exp_leaves

        leaf_statuses = []
        valid_csv_n = 0
        null_csv_n = 0
        miss_csv_n = 0
        for k in (1, 2, 3):
            lp = grp_dir / f"{g}_leaf{k}.csv"
            st, rcnt = inspect_csv_file(lp)
            leaf_statuses.append(f"leaf{k}:{st}({rcnt})")
            if st == "valid":
                valid_csv_n += 1
                counts["valid_leaf_csvs"] += 1
            elif st.startswith("null_bytes") or st.startswith("parse_error") or st == "empty":
                null_csv_n += 1
                counts["unreadable_null_leaf_csvs"] += 1
            elif exp_leaves is not None and k <= exp_leaves:
                miss_csv_n += 1
                counts["missing_leaf_csvs"] += 1

        misplaced_files = misplaced_by_target.get(g, [])
        # Also note if THIS folder hosts misplaced files from another group
        hosts_other = []
        if dir_exists:
            for f in sorted(grp_dir.iterdir()):
                if f.is_file() and not f.name.startswith(".") and not f.name.startswith(g):
                    hosts_other.append(f.name)

        rows.append({
            "sensor": sensor,
            "group_id": g,
            "folder_exists": dir_exists,
            "has_hdr_in_own_folder": has_hdr,
            "has_hyspex_in_own_folder": has_hys,
            "has_jpg_in_own_folder": has_jpg,
            "size_matches_hdr": size_match,
            "payload_status": payload_status,
            "total_lines": total_lines,
            "zero_lines_count": zero_lines_cnt,
            "acquisition_date": acq_date,
            "expected_leaves_dpi0": exp_leaves if exp_leaves is not None else "",
            "valid_leaf_csvs": valid_csv_n,
            "unreadable_leaf_csvs": null_csv_n,
            "missing_expected_leaf_csvs": miss_csv_n,
            "leaf_csv_details": "; ".join(leaf_statuses),
            "misplaced_own_files_elsewhere": "; ".join(misplaced_files),
            "hosts_foreign_files": "; ".join(hosts_other),
        })

    return rows, counts


def investigate_problematic_vnir() -> List[Dict[str, Any]]:
    """Deep inspection of the 8 problematic VNIR cubes + 3 missing-hdr VNIR groups."""
    vnir_dir = DATA_ROOT / "20210311VNIR"
    records: List[Dict[str, Any]] = []

    for g in PROBLEMATIC_VNIR + MISSING_HDR_VNIR:
        grp = vnir_dir / g
        hdr_p = grp / f"{g}.hdr"
        hys_p = grp / f"{g}.hyspex"
        jpg_p = grp / f"{g}.jpg"

        if not hdr_p.exists():
            # Inspect the .hyspex file directly (file size, leading ASCII/binary header, zero fraction)
            hys_exists = hys_p.exists()
            actual_bytes = hys_p.stat().st_size if hys_exists else 0
            # Expected VNIR byte size from standard 1370x1024x216 + 3547136
            std_expected = 3547136 + 1370 * 1024 * 216 * 2
            nz_info = "N/A"
            if hys_exists and actual_bytes == std_expected:
                mm = np.memmap(hys_p, dtype="<u2", mode="r", offset=3547136, shape=(1370, 216, 1024))
                lmax = mm[:, ::8, ::4].max(axis=(1, 2))
                nz = np.where(lmax > 0)[0]
                nz_info = f"nonzero_lines={len(nz)} (range {int(nz[0])}..{int(nz[-1])})" if len(nz) else "all_zero(1370/1370)"
            csv_notes = [f"leaf{k}:{inspect_csv_file(grp / f'{g}_leaf{k}.csv')[0]}" for k in (1, 2, 3)]
            records.append({
                "group_id": g,
                "issue_category": "missing_hdr",
                "hdr_exists": False,
                "hyspex_exists": hys_exists,
                "jpg_exists": jpg_p.exists(),
                "actual_bytes": actual_bytes,
                "expected_bytes": std_expected,
                "size_matches_hdr": actual_bytes == std_expected,
                "total_lines": 1370,
                "zero_lines_count": nz_info,
                "zero_lines_pct": "",
                "nonzero_line_range": nz_info,
                "nonzero_region_valid_spectra": "Cannot verify wavelengths without .hdr",
                "leaf_csv_status": "; ".join(csv_notes),
                "leaf_coords_intersect_nonzero_pct": 0.0,
                "classification": "TRUNCATED_OR_MISSING_METADATA_REDOWNLOAD",
                "recommendation": "Re-download .hdr (and verify/re-download .hyspex & leaf CSVs).",
            })
            continue

        hdr = parse_hdr_full(hdr_p)
        lines, samples, bands, offset = hdr["lines"], hdr["samples"], hdr["bands"], hdr["header_offset"]
        wls = np.array(hdr["wavelengths"])
        expected_bytes = offset + lines * samples * bands * 2
        actual_bytes = hys_p.stat().st_size

        mm = np.memmap(hys_p, dtype="<u2", mode="r", offset=offset, shape=(lines, bands, samples))
        # Exact full-band check per line (fast on 1370 lines)
        line_max = np.array([int(mm[r].max()) for r in range(lines)])
        zero_lines = np.where(line_max == 0)[0]
        nz_lines = np.where(line_max > 0)[0]

        zero_cnt = int(len(zero_lines))
        zero_pct = round(zero_cnt / lines * 100.0, 2)
        nz_range = f"{int(nz_lines[0])}..{int(nz_lines[-1])}" if len(nz_lines) > 0 else "None"

        # Check spectral validity in non-zero lines (e.g., white panel lines 0..150 or leaf lines)
        valid_spec_note = "All zero (no signal)"
        if len(nz_lines) > 0:
            sample_slice = mm[int(nz_lines[len(nz_lines) // 2]), :, ::8].astype(np.float64)
            spec_mean = sample_slice.mean(axis=1)
            valid_spec_note = (
                f"Non-zero region (lines {nz_range}) has finite DN "
                f"(mean={spec_mean.mean():.1f}, max={int(sample_slice.max())})"
            )

        # Check leaf CSV intersections with non-zero lines
        nz_set = set(int(x) for x in nz_lines)
        total_leaf_pts = 0
        intersect_pts = 0
        csv_notes = []
        for k in (1, 2, 3):
            lp = grp / f"{g}_leaf{k}.csv"
            st, rcnt = inspect_csv_file(lp)
            csv_notes.append(f"leaf{k}:{st}({rcnt})")
            if st == "valid":
                pts = np.loadtxt(lp, delimiter=",", dtype=int)
                rr = pts[:, 0] - 1
                total_leaf_pts += len(rr)
                intersect_pts += sum(1 for r in rr if int(r) in nz_set)

        inter_pct = round((intersect_pts / total_leaf_pts * 100.0), 2) if total_leaf_pts > 0 else 0.0

        if zero_cnt == lines:
            classification = "ENTIRE_PAYLOAD_ZERO_CORRUPT"
            rec = "Exclude and re-download .hyspex (100% zero-filled despite nominal byte size)."
        elif inter_pct == 0.0:
            classification = "TRAILING_ZERO_CORRUPT_NO_LEAF_COVERAGE"
            rec = "Exclude and re-download .hyspex (all leaf ROI lines fall inside zero-filled region)."
        else:
            classification = "TRAILING_ZERO_PARTIAL_INTERSECTION"
            rec = (
                f"Re-download recommended: {zero_pct}% trailing lines are zero-filled; "
                f"only {inter_pct}% of leaf ROI pixels intersect non-zero lines."
            )

        records.append({
            "group_id": g,
            "issue_category": "zero_filled_payload",
            "hdr_exists": True,
            "hyspex_exists": True,
            "jpg_exists": jpg_p.exists(),
            "actual_bytes": actual_bytes,
            "expected_bytes": expected_bytes,
            "size_matches_hdr": actual_bytes == expected_bytes,
            "total_lines": lines,
            "zero_lines_count": zero_cnt,
            "zero_lines_pct": zero_pct,
            "nonzero_line_range": nz_range,
            "nonzero_region_valid_spectra": valid_spec_note,
            "leaf_csv_status": "; ".join(csv_notes),
            "leaf_coords_intersect_nonzero_pct": inter_pct,
            "classification": classification,
            "recommendation": rec,
        })

    return records


def check_missing_and_null_files_elsewhere() -> Dict[str, Any]:
    """Search entire minor project data tree for missing .hdr or readable copies of null CSVs."""
    target_names = [
        "17_G.hdr", "20_G.hdr", "26_G.hdr",
        "10_G_leaf1.csv", "10_G_leaf3.csv",
        "16_G_leaf1.csv", "16_G_leaf3.csv",
        "17_G_leaf1.csv", "17_G_leaf3.csv",
        "19_G_leaf2.csv",
        "24_G_leaf1.csv", "24_G_leaf2.csv", "24_G_leaf3.csv",
        "25_G_leaf1.csv",
        "26_G_leaf1.csv", "26_G_leaf3.csv",
    ]
    found: Dict[str, List[Dict[str, Any]]] = {}
    for t in target_names:
        matches = list(DATA_ROOT.rglob(t))
        entries = []
        for m in matches:
            raw = m.read_bytes()
            entries.append({
                "path": str(m),
                "size_bytes": len(raw),
                "all_null_bytes": bool(len(raw) > 0 and raw == b"\x00" * len(raw)),
                "contains_null": bool(b"\x00" in raw),
            })
        found[t] = entries
    return found


def main() -> None:
    exp_counts = parse_metadata_leaf_counts()
    vnir_rows, vnir_counts = build_sensor_inventory("VNIR", "20210311VNIR", exp_counts["VNIR"])
    swir_rows, swir_counts = build_sensor_inventory("SWIR", "20210311SWIR", exp_counts["SWIR"])

    inv_df = pd.DataFrame(vnir_rows + swir_rows)
    inv_df.to_csv(OUT_DIR / "dataset_inventory.csv", index=False)

    prob_records = investigate_problematic_vnir()
    prob_df = pd.DataFrame(prob_records)
    prob_df.to_csv(OUT_DIR / "problematic_vnir_groups.csv", index=False)

    missing_elsewhere = check_missing_and_null_files_elsewhere()

    summary = {
        "vnir_counts": vnir_counts,
        "swir_counts": swir_counts,
        "problematic_vnir": prob_records,
        "missing_and_null_file_search": missing_elsewhere,
    }
    (OUT_DIR / "inventory_and_forensics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"vnir_counts": vnir_counts, "swir_counts": swir_counts, "problematic_count": len(prob_records)}, indent=2))


if __name__ == "__main__":
    main()
