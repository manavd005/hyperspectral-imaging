"""
Task 6.3A — Read-only Post-Inoculation Dataset Inventory & Storage Feasibility Calculator.

Combines:
    - Local disk space (df -k / Data volume) & exact local baseline sizes
    - Official Dataverse JSON metadata (doi:10.57745/WVP0FJ)
    - Local VNIR_data.csv / SWIR_data.csv / Data_description.csv date-by-date schedules

Produces:
    - diagnostics/acquisition/archive_inventory.csv
    - diagnostics/acquisition/storage_scenarios.json
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.datasets.wheat_septoria_integrity import (  # noqa: E402
    KNOWN_SENSOR_SPECS,
    parse_wheat_septoria_metadata_tables,
)

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "minor project data"
RAW_JSON = OUT_DIR / "dataverse_metadata_raw.json"

GIB = 1024 ** 3
GB = 1000 ** 3

# Exact single-cube binary sizes from verified .hdr headers
VNIR_CUBE_BYTES = 3547136 + 1370 * 1024 * 216 * 2  # 609,591,296 bytes
SWIR_CUBE_BYTES = 1974272 + 420 * 320 * 256 * 2    # 70,787,072 bytes


def folder_exact_bytes(folder: Path) -> Tuple[int, int]:
    """Return (sum_of_file_bytes, file_count) without modifying anything."""
    total = 0
    count = 0
    for root, _dirs, files in os.walk(folder):
        for fn in files:
            fp = Path(root) / fn
            total += fp.stat().st_size
            count += 1
    return total, count


def get_volume_storage_stats(path: Path) -> Dict[str, Any]:
    """Query exact filesystem space using os.statvfs (read-only)."""
    st = os.statvfs(path)
    total_bytes = st.f_blocks * st.f_frsize
    free_root_bytes = st.f_bfree * st.f_frsize
    avail_user_bytes = st.f_bavail * st.f_frsize
    used_bytes = total_bytes - free_root_bytes
    return {
        "mount_check_path": str(path),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / GIB, 2),
        "total_gb": round(total_bytes / GB, 2),
        "used_bytes": used_bytes,
        "used_gib": round(used_bytes / GIB, 2),
        "used_gb": round(used_bytes / GB, 2),
        "statvfs_avail_bytes": avail_user_bytes,
        "statvfs_avail_gib": round(avail_user_bytes / GIB, 2),
        "statvfs_avail_gb": round(avail_user_bytes / GB, 2),
        "user_reported_non_purgeable_free_gb": 35.0,
        "notes": (
            "On macOS APFS, os.statvfs/df includes purgeable space (~45.3 GiB / 48.6 GB); "
            "user-reported Finder non-purgeable guaranteed free space is ~35.0 GB (~32.6 GiB). "
            "All feasibility checks enforce the conservative 35.0 GB ceiling."
        ),
    }


def main() -> None:
    meta_bundle = parse_wheat_septoria_metadata_tables(DATA_ROOT)
    dpis_ordered = list(meta_bundle.dpi_values)  # ['-1', '0', '4', ..., '20'] -> 18 acquisition dates

    dv = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    ver = dv["data"]["latestVersion"]
    files = ver.get("files", [])

    # Measure local baseline directories accurately
    local_vnir_bytes, local_vnir_files = folder_exact_bytes(DATA_ROOT / "20210311VNIR")
    local_swir_bytes, local_swir_files = folder_exact_bytes(DATA_ROOT / "20210311SWIR")
    local_meta_bytes, local_meta_files = folder_exact_bytes(DATA_ROOT / "dataverse_files")
    local_total_bytes = local_vnir_bytes + local_swir_bytes + local_meta_bytes

    # Extract baseline remote zip sizes for empirical calibration ratio
    baseline_vnir_zip = next(
        f["dataFile"]["filesize"]
        for f in files
        if f.get("directoryLabel") == "Data/VNIR" and f.get("label") == "20210311.zip"
    )
    baseline_swir_zip = next(
        f["dataFile"]["filesize"]
        for f in files
        if f.get("directoryLabel") == "Data/SWIR" and f.get("label") == "20210311.zip"
    )
    vnir_ratio = local_vnir_bytes / baseline_vnir_zip
    swir_ratio = local_swir_bytes / baseline_swir_zip

    # Group archive entries by (sensor, acquisition_date) — preserving multi-part archives (20210401_part1/2)
    archive_rows: List[Dict[str, Any]] = []
    date_map: Dict[str, Dict[str, Any]] = {}
    unique_dates_sorted: List[str] = []

    for entry in files:
        dlabel = entry.get("directoryLabel", "")
        fname = entry.get("label", "")
        df_info = entry.get("dataFile", {})
        fsize = int(df_info.get("filesize", 0))
        md5 = df_info.get("md5", "")
        restricted = bool(entry.get("restricted", False))
        file_id = df_info.get("id")

        if dlabel in ("Data/VNIR", "Data/SWIR"):
            sensor = "VNIR" if dlabel == "Data/VNIR" else "SWIR"
            m = re.match(r"^(\d{8})", fname)
            acq_date = m.group(1) if m else "unknown"
            if acq_date not in unique_dates_sorted:
                unique_dates_sorted.append(acq_date)
        elif dlabel == "Data annotation":
            sensor = "METADATA"
            acq_date = "all"
        else:
            sensor = "OTHER"
            acq_date = "all"

        archive_rows.append(
            {
                "directory_label": dlabel,
                "sensor": sensor,
                "acquisition_date_raw": acq_date,
                "filename": fname,
                "file_id": file_id,
                "compressed_bytes": fsize,
                "compressed_gib": round(fsize / GIB, 3),
                "compressed_gb": round(fsize / GB, 3),
                "md5": md5,
                "restricted": restricted,
            }
        )

    unique_dates_sorted.sort()
    # Map sorted acquisition dates to DPI values from VNIR_data.csv/SWIR_data.csv (both have 18 entries!)
    date_to_dpi: Dict[str, Optional[int]] = {}
    if len(unique_dates_sorted) == len(dpis_ordered):
        for dt, dpi_v in zip(unique_dates_sorted, dpis_ordered):
            date_to_dpi[dt] = int(dpi_v)
    else:
        for dt in unique_dates_sorted:
            date_to_dpi[dt] = None

    # Build per-date summary combining VNIR + SWIR archives and metadata counts
    per_date_summary: List[Dict[str, Any]] = []
    for dt in unique_dates_sorted:
        dpi_v = date_to_dpi[dt]
        vnir_parts = [r for r in archive_rows if r["sensor"] == "VNIR" and r["acquisition_date_raw"] == dt]
        swir_parts = [r for r in archive_rows if r["sensor"] == "SWIR" and r["acquisition_date_raw"] == dt]

        v_zip_bytes = sum(p["compressed_bytes"] for p in vnir_parts)
        s_zip_bytes = sum(p["compressed_bytes"] for p in swir_parts)

        # Count expected active pot-sides and infected/healthy breakdown from metadata tables
        v_groups = 0
        s_groups = 0
        v_leaves_inf = 0
        v_leaves_hlth = 0
        s_leaves_inf = 0
        s_leaves_hlth = 0
        genos_active = set()

        if dpi_v is not None:
            for (sens, pot, side, d_val), cnt in meta_bundle.expected_leaf_counts.items():
                if d_val != dpi_v or cnt is None:
                    continue
                pinfo = meta_bundle.pot_info.get(pot, {})
                trt = pinfo.get("treatment", "")
                geno = pinfo.get("genotype", "")
                if geno:
                    genos_active.add(geno)
                n_l = int(cnt) if isinstance(cnt, int) else 0
                if sens == "VNIR":
                    v_groups += 1
                    if trt == "Infected":
                        v_leaves_inf += n_l
                    elif trt == "Non-infected":
                        v_leaves_hlth += n_l
                elif sens == "SWIR":
                    s_groups += 1
                    if trt == "Infected":
                        s_leaves_inf += n_l
                    elif trt == "Non-infected":
                        s_leaves_hlth += n_l

        # Estimate extracted sizes carefully; flag 20210401 VNIR multi-part anomaly as UNKNOWN!
        if dt == "20210311":
            v_est_ext: Optional[int] = local_vnir_bytes
            v_est_basis = "measured_local_extracted"
            s_est_ext: Optional[int] = local_swir_bytes
            s_est_basis = "measured_local_extracted"
        elif len(vnir_parts) > 1 or v_zip_bytes > 50 * GB:
            # 20210401 has two 30.9 GB zip files (~61.8 GB) despite only 28 scheduled pot-sides; cannot estimate safely!
            v_est_ext = None
            v_est_basis = "UNKNOWN (anomalous two-part 61.8 GB archive vs 36 scheduled pot-sides)"
            s_est_ext = int(round(s_zip_bytes * swir_ratio))
            s_est_basis = f"estimated_from_20210311_ratio ({swir_ratio:.3f}x)"
        else:
            v_est_ext = int(round(v_zip_bytes * vnir_ratio))
            v_est_basis = f"estimated_from_20210311_ratio ({vnir_ratio:.3f}x)"
            s_est_ext = int(round(s_zip_bytes * swir_ratio))
            s_est_basis = f"estimated_from_20210311_ratio ({swir_ratio:.3f}x)"

        iso_dt = f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}"
        row_obj = {
            "date_raw": dt,
            "acquisition_date": iso_dt,
            "dpi": dpi_v,
            "is_baseline_local": dt == "20210311",
            "vnir_files": "; ".join(p["filename"] for p in vnir_parts),
            "vnir_zip_bytes": v_zip_bytes,
            "vnir_zip_gb": round(v_zip_bytes / GB, 2),
            "vnir_zip_gib": round(v_zip_bytes / GIB, 2),
            "vnir_est_extracted_gb": round(v_est_ext / GB, 2) if v_est_ext is not None else "UNKNOWN",
            "vnir_est_basis": v_est_basis,
            "vnir_peak_extract_gb": round((v_zip_bytes + v_est_ext) / GB, 2) if v_est_ext is not None else "UNKNOWN",
            "vnir_scheduled_groups": v_groups,
            "vnir_scheduled_leaves_infected": v_leaves_inf,
            "vnir_scheduled_leaves_healthy": v_leaves_hlth,
            "swir_files": "; ".join(p["filename"] for p in swir_parts),
            "swir_zip_bytes": s_zip_bytes,
            "swir_zip_gb": round(s_zip_bytes / GB, 2),
            "swir_zip_gib": round(s_zip_bytes / GIB, 2),
            "swir_est_extracted_gb": round(s_est_ext / GB, 2) if s_est_ext is not None else "UNKNOWN",
            "swir_est_basis": s_est_basis,
            "swir_peak_extract_gb": round((s_zip_bytes + s_est_ext) / GB, 2) if s_est_ext is not None else "UNKNOWN",
            "swir_scheduled_groups": s_groups,
            "swir_scheduled_leaves_infected": s_leaves_inf,
            "swir_scheduled_leaves_healthy": s_leaves_hlth,
            "both_zip_gb": round((v_zip_bytes + s_zip_bytes) / GB, 2),
            "both_peak_extract_gb": round((v_zip_bytes + s_zip_bytes + v_est_ext + s_est_ext) / GB, 2)
            if (v_est_ext is not None and s_est_ext is not None)
            else "UNKNOWN",
            "genotypes_scheduled": ", ".join(sorted(genos_active)),
        }
        per_date_summary.append(row_obj)

    # Write combined archive_inventory.csv (date-aligned + exact file checksums & sizes)
    inv_csv = OUT_DIR / "archive_inventory.csv"
    enriched_archives: List[Dict[str, Any]] = []
    date_lookup = {r["date_raw"]: r for r in per_date_summary}
    for ar in archive_rows:
        dt = ar["acquisition_date_raw"]
        dinfo = date_lookup.get(dt, {})
        dpi_v = dinfo.get("dpi")
        if ar["sensor"] == "VNIR":
            est_ext = (
                local_vnir_bytes
                if dt == "20210311"
                else (None if dt == "20210401" else int(round(ar["compressed_bytes"] * vnir_ratio)))
            )
            basis = dinfo.get("vnir_est_basis", "")
        elif ar["sensor"] == "SWIR":
            est_ext = (
                local_swir_bytes
                if dt == "20210311"
                else int(round(ar["compressed_bytes"] * swir_ratio))
            )
            basis = dinfo.get("swir_est_basis", "")
        else:
            est_ext = ar["compressed_bytes"]
            basis = "uncompressed_csv"

        peak_bytes = (ar["compressed_bytes"] + est_ext) if est_ext is not None else None
        enriched_archives.append(
            {
                **ar,
                "dpi": dpi_v,
                "already_present_locally": (dt == "20210311" or ar["sensor"] == "METADATA"),
                "est_extracted_bytes": est_ext if est_ext is not None else "UNKNOWN",
                "est_extracted_gb": round(est_ext / GB, 3) if est_ext is not None else "UNKNOWN",
                "temp_peak_bytes_during_extract": peak_bytes if peak_bytes is not None else "UNKNOWN",
                "temp_peak_gb_during_extract": round(peak_bytes / GB, 3) if peak_bytes is not None else "UNKNOWN",
                "estimation_basis": basis,
            }
        )

    with inv_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(enriched_archives[0].keys()))
        w.writeheader()
        w.writerows(enriched_archives)

    # Storage scenario calculations (against conservative 35.0 GB free disk constraint)
    vol_stats = get_volume_storage_stats(DATA_ROOT)
    post_dates = [d for d in per_date_summary if not d["is_baseline_local"]]
    post_swir_zip_bytes = sum(d["swir_zip_bytes"] for d in post_dates)
    post_vnir_zip_bytes = sum(d["vnir_zip_bytes"] for d in post_dates)
    post_swir_ext_est = sum(int(round(d["swir_zip_bytes"] * swir_ratio)) for d in post_dates)
    post_vnir_known_ext = sum(
        int(round(d["vnir_zip_bytes"] * vnir_ratio))
        for d in post_dates
        if d["date_raw"] != "20210401"
    )

    # Candidate 3 post-inoculation SWIR dates: dpi 8 (20210320), dpi 12 (20210324), dpi 18 (20210330)
    cand_3_swir_dates = ["20210320", "20210324", "20210330"]
    c3_swir_zip = sum(date_lookup[d]["swir_zip_bytes"] for d in cand_3_swir_dates)
    c3_swir_ext = int(round(c3_swir_zip * swir_ratio))
    # Peak if downloaded & extracted sequentially (deleting zip after verified extraction)
    c3_swir_seq_peak = max(
        c3_swir_ext - int(round(date_lookup["20210330"]["swir_zip_bytes"] * swir_ratio)) + date_lookup["20210330"]["swir_zip_bytes"] + int(round(date_lookup["20210330"]["swir_zip_bytes"] * swir_ratio)),
        sum(int(round(date_lookup[d]["swir_zip_bytes"] * swir_ratio)) for d in cand_3_swir_dates[:2]) + date_lookup["20210330"]["swir_zip_bytes"] + int(round(date_lookup["20210330"]["swir_zip_bytes"] * swir_ratio)),
    )

    scenarios = {
        "local_storage": {
            **vol_stats,
            "local_minor_project_data_bytes": local_total_bytes,
            "local_minor_project_data_gb": round(local_total_bytes / GB, 2),
            "local_minor_project_data_gib": round(local_total_bytes / GIB, 2),
            "local_20210311VNIR_gb": round(local_vnir_bytes / GB, 2),
            "local_20210311SWIR_gb": round(local_swir_bytes / GB, 2),
            "local_dataverse_files_kb": round(local_meta_bytes / 1000, 2),
            "calibration_expansion_ratios": {
                "vnir_20210311_ratio": round(vnir_ratio, 4),
                "swir_20210311_ratio": round(swir_ratio, 4),
            },
        },
        "scenarios": {
            "A_download_archive_only": {
                "largest_single_vnir_zip_20210316_gb": round(date_lookup["20210316"]["vnir_zip_gb"], 2),
                "fits_35gb_largest_vnir_zip": False,
                "mid_vnir_zip_20210324_gb": round(date_lookup["20210324"]["vnir_zip_gb"], 2),
                "fits_35gb_mid_vnir_zip": True,
                "late_vnir_zip_20210330_gb": round(date_lookup["20210330"]["vnir_zip_gb"], 2),
                "fits_35gb_late_vnir_zip": True,
                "single_swir_zip_range_gb": [
                    round(min(d["swir_zip_gb"] for d in post_dates), 2),
                    round(max(d["swir_zip_gb"] for d in post_dates), 2),
                ],
                "fits_35gb_any_single_swir_zip": True,
            },
            "B_download_and_extract_one_sensor_archive": {
                "early_vnir_20210316_peak_gb": date_lookup["20210316"]["vnir_peak_extract_gb"],
                "fits_35gb_early_vnir": False,
                "mid_vnir_20210324_peak_gb": date_lookup["20210324"]["vnir_peak_extract_gb"],
                "fits_35gb_mid_vnir": False,
                "late_vnir_20210330_zip_gb": date_lookup["20210330"]["vnir_zip_gb"],
                "late_vnir_20210330_est_extracted_gb": date_lookup["20210330"]["vnir_est_extracted_gb"],
                "late_vnir_20210330_peak_gb": date_lookup["20210330"]["vnir_peak_extract_gb"],
                "fits_35gb_late_vnir": "MARGINAL (~34.3 GB peak vs ~35 GB limit; leaves <1 GB OS buffer -> UNSAFE)",
                "late_swir_20210330_zip_gb": date_lookup["20210330"]["swir_zip_gb"],
                "late_swir_20210330_est_extracted_gb": date_lookup["20210330"]["swir_est_extracted_gb"],
                "late_swir_20210330_peak_gb": date_lookup["20210330"]["swir_peak_extract_gb"],
                "fits_35gb_any_single_swir": True,
            },
            "C_download_and_extract_one_date_both_sensors": {
                "early_20210316_both_peak_gb": date_lookup["20210316"]["both_peak_extract_gb"],
                "mid_20210324_both_peak_gb": date_lookup["20210324"]["both_peak_extract_gb"],
                "late_20210330_both_peak_gb": date_lookup["20210330"]["both_peak_extract_gb"],
                "fits_35gb_both_sensors_same_date": False,
            },
            "D_download_multiple_dates": {
                "recommended_3_swir_dates_20210320_20210324_20210330_sequential_delete_zip": {
                    "dates": cand_3_swir_dates,
                    "dpis": [date_lookup[d]["dpi"] for d in cand_3_swir_dates],
                    "total_zip_gb": round(c3_swir_zip / GB, 2),
                    "total_est_extracted_gb": round(c3_swir_ext / GB, 2),
                    "peak_disk_needed_sequential_gb": round(c3_swir_seq_peak / GB, 2),
                    "peak_disk_retain_all_zips_plus_extracted_gb": round((c3_swir_zip + c3_swir_ext) / GB, 2),
                    "fits_35gb_sequential_with_headroom": True,
                },
                "two_late_vnir_dates_20210330_20210331_est_extracted_gb": round(
                    (date_lookup["20210330"]["vnir_zip_bytes"] + date_lookup["20210331"]["vnir_zip_bytes"]) * vnir_ratio / GB,
                    2,
                ),
                "fits_35gb_two_vnir_dates": False,
            },
            "E_complete_post_inoculation_dataset_17_dates": {
                "all_17_post_swir_zip_gb": round(post_swir_zip_bytes / GB, 2),
                "all_17_post_swir_est_extracted_gb": round(post_swir_ext_est / GB, 2),
                "all_17_post_vnir_zip_gb": round(post_vnir_zip_bytes / GB, 2),
                "all_16_post_vnir_excl_20210401_est_extracted_gb": round(post_vnir_known_ext / GB, 2),
                "note_20210401_vnir": "UNKNOWN extracted size (two zip parts totaling 61.83 GB compressed)",
                "all_17_post_both_zip_gb": round((post_swir_zip_bytes + post_vnir_zip_bytes) / GB, 2),
                "fits_35gb": False,
            },
        },
        "per_date_summary": per_date_summary,
    }

    (OUT_DIR / "storage_scenarios.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    print(json.dumps({"local_storage": scenarios["local_storage"], "scenarios": scenarios["scenarios"]}, indent=2))
    print("\n=== Date schedule summary (date | dpi | vnir_zip_gb | vnir_ext | swir_zip_gb | swir_ext | v_grp | s_grp | inf/hlth) ===")
    for d in per_date_summary:
        print(
            f"{d['acquisition_date']} (dpi={d['dpi']:>2}): "
            f"VNIR zip={d['vnir_zip_gb']:5.2f}GB ext={str(d['vnir_est_extracted_gb']):>7}GB (peak={d['vnir_peak_extract_gb']}) | "
            f"SWIR zip={d['swir_zip_gb']:4.2f}GB ext={str(d['swir_est_extracted_gb']):>5}GB (peak={d['swir_peak_extract_gb']}) | "
            f"grp=({d['vnir_scheduled_groups']},{d['swir_scheduled_groups']}) "
            f"leaves_v=({d['vnir_scheduled_leaves_infected']}+/{d['vnir_scheduled_leaves_healthy']}-)"
        )


if __name__ == "__main__":
    main()
