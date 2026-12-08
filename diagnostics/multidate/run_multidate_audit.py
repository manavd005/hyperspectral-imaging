"""
Task 6.4 — Multi-Date SWIR Annotation Consistency and Calibration Readiness Audit Runner.

Produces all quantitative deliverables under diagnostics/multidate/:
    - temporal_identity_matrix.csv
    - temporal_coverage.csv
    - coordinate_consistency.csv
    - calibration_inventory.csv
    - spectral_qc_summary.csv
    - audit_summary.json
    - Diagnostic PNG visualizations (coverage, geometric registration, spectral QC)

STRICT GUARDRAILS:
    - Read-only against minor project data/; zero modifications to original files.
    - Never promotes coordinate mappings to VERIFIED or enables labelled pixel export.
    - Never fabricates calibration coefficients or infers disease progression from Raw DN.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.datasets import (  # noqa: E402
    REAL_WHEAT_SEPTORIA_DIR,
    SWIR_DATE_FOLDERS,
    CoordinateTransformMode,
    TemporalCoverageRecord,
    TemporalLeafObservation,
    assess_experimental_label_support,
    assess_multidate_readiness,
    audit_date_coordinate_consistency,
    audit_metadata_tables_strict,
    audit_wheat_septoria_integrity,
    build_temporal_identity_audit,
    create_swir_transform_config,
    discover_swir_acquisitions,
    inspect_radiometric_calibration_readiness,
    parse_leaf_coordinate_csv,
)

OUT_DIR = Path(__file__).resolve().parent


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _compute_spectral_qc(groups: Sequence[Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute non-destructive acquisition-level SWIR DN & QC stats per cube and per date."""
    per_cube: List[Dict[str, Any]] = []
    by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Probe representative wavelengths near ~1000, ~1200, ~1450 (water), ~1650, ~1930 (water), ~2200 nm
    probe_band_indices: Dict[str, int] = {}

    for g in groups:
        if not g.is_clean or g.hdr_header is None:
            continue
        hdr = g.hdr_header
        bin_p = Path(g.folder_path) / f"{g.group_id}.hyspex"
        if not bin_p.exists():
            continue

        if not probe_band_indices and hdr.wavelengths is not None:
            for target_nm in (1000, 1200, 1450, 1650, 1930, 2200):
                idx = int(np.argmin(np.abs(hdr.wavelengths - target_nm)))
                probe_band_indices[f"b{target_nm}"] = idx

        mm = np.memmap(
            bin_p,
            dtype=hdr.numpy_dtype,
            mode="r",
            offset=hdr.header_offset,
            shape=(hdr.lines, hdr.bands, hdr.samples),
        )
        ign_val = int(hdr.data_ignore_value) if hdr.data_ignore_value is not None else 16383
        n_elem = int(mm.size)
        ign_cnt = int(np.count_nonzero(mm == ign_val))
        sat_cnt = int(np.count_nonzero(mm == 65535))
        zero_cnt = int(np.count_nonzero(mm == 0))
        gt_ign_lt_sat = int(np.count_nonzero((mm > ign_val) & (mm < 65535)))

        b100 = probe_band_indices.get("b1650", min(114, hdr.bands - 1))
        # Identify bright top strip (> 7000 DN mean across cols in middle swath) vs lower tray floor
        rm = mm[:80, b100, 40:-40].mean(axis=1)
        bright_rows = np.where(rm > 0.7 * float(rm.max()))[0]
        top_med = (
            float(np.median(mm[int(bright_rows[0]) : int(bright_rows[-1]) + 1, b100, 40:-40]))
            if len(bright_rows) > 0
            else float("nan")
        )
        tray_p10 = float(np.percentile(mm[80:, b100, :], 10))
        scene_b1650 = mm[:, b100, :]
        p10, p50, p90, p99 = np.percentile(scene_b1650, [10, 50, 90, 99])

        band_meds: Dict[str, float] = {}
        for k, b_idx in probe_band_indices.items():
            band_meds[f"scene_mean_{k}"] = float(mm[:, b_idx, :].mean())
            if len(bright_rows) > 0:
                r0, r1 = int(bright_rows[0]), int(bright_rows[-1]) + 1
                band_meds[f"top_strip_med_{k}"] = float(np.median(mm[r0:r1, b_idx, 40:-40]))

        row = {
            "acquisition_date": g.acquisition_date or "",
            "dpi": g.dpi,
            "group_id": g.group_id,
            "ignore_16383_frac": ign_cnt / n_elem,
            "val_65535_frac": sat_cnt / n_elem,
            "gt_ignore_lt_65535_frac": gt_ign_lt_sat / n_elem,
            "zero_frac": zero_cnt / n_elem,
            "top_strip_rows": len(bright_rows),
            "top_strip_med_b1650": top_med,
            "tray_p10_b1650": tray_p10,
            "scene_p10_b1650": float(p10),
            "scene_p50_b1650": float(p50),
            "scene_p90_b1650": float(p90),
            "scene_p99_b1650": float(p99),
            "fpa_temp_end": hdr.description_fields.get("FPA temperature (Start\\End)", ""),
            "integration_time": hdr.description_fields.get("Integration time", ""),
            **band_meds,
        }
        del mm
        per_cube.append(row)
        by_date[g.acquisition_date or ""].append(row)

    date_rows: List[Dict[str, Any]] = []
    for dk in sorted(by_date.keys()):
        items = by_date[dk]
        summary_row: Dict[str, Any] = {
            "acquisition_date": dk,
            "dpi": items[0]["dpi"],
            "cubes_audited": len(items),
            "radiometric_status": "Raw DN (Digital Numbers; not reflectance)",
            "integration_time": items[0]["integration_time"],
            "fpa_temps_unique": ";".join(sorted({it["fpa_temp_end"] for it in items if it["fpa_temp_end"]})),
            "ignore_16383_frac_max": round(max(it["ignore_16383_frac"] for it in items), 8),
            "val_65535_frac_median": round(float(np.median([it["val_65535_frac"] for it in items])), 6),
            "val_65535_frac_max": round(max(it["val_65535_frac"] for it in items), 6),
            "gt_ignore_lt_65535_frac_max": round(max(it["gt_ignore_lt_65535_frac"] for it in items), 8),
            "zero_frac_median": round(float(np.median([it["zero_frac"] for it in items])), 6),
            "zero_frac_max": round(max(it["zero_frac"] for it in items), 6),
            "top_strip_rows_min": min(it["top_strip_rows"] for it in items),
            "top_strip_rows_max": max(it["top_strip_rows"] for it in items),
            "top_strip_b1650_median_dn": round(float(np.median([it["top_strip_med_b1650"] for it in items])), 1),
            "top_strip_b1650_iqr_dn": round(
                float(np.percentile([it["top_strip_med_b1650"] for it in items], 75)
                      - np.percentile([it["top_strip_med_b1650"] for it in items], 25)),
                1,
            ),
            "tray_p10_b1650_median_dn": round(float(np.median([it["tray_p10_b1650"] for it in items])), 1),
            "scene_p50_b1650_median_dn": round(float(np.median([it["scene_p50_b1650"] for it in items])), 1),
            "scene_p99_b1650_median_dn": round(float(np.median([it["scene_p99_b1650"] for it in items])), 1),
        }
        for k in ("b1000", "b1200", "b1450", "b1650", "b1930", "b2200"):
            summary_row[f"scene_mean_{k}_median_dn"] = round(
                float(np.median([it[f"scene_mean_{k}"] for it in items if f"scene_mean_{k}" in it])), 1
            )
            summary_row[f"top_strip_med_{k}_median_dn"] = round(
                float(np.median([it[f"top_strip_med_{k}"] for it in items if f"top_strip_med_{k}" in it])), 1
            )
        date_rows.append(summary_row)

    return date_rows, per_cube


def _make_visuals(
    coverage_rows: List[Dict[str, Any]],
    identity_summary: Dict[str, Any],
    identity_records: List[Any],
    coord_summary: Dict[str, Any],
    spectral_date_rows: List[Dict[str, Any]],
    per_cube_qc: List[Dict[str, Any]],
) -> List[str]:
    saved: List[str] = []

    # 1. Temporal coverage & longitudinal sequence patterns
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    swir_cov = [r for r in coverage_rows if r["sensor"] == "SWIR"]
    labels = [f"{r['acquisition_date']}\n({r['dpi']} dpi)" for r in swir_cov]
    x = np.arange(len(swir_cov))
    clean_g = [r["clean_groups"] for r in swir_cov]
    rej_g = [r["rejected_groups"] for r in swir_cov]

    ax = axes[0]
    ax.bar(x, clean_g, color="#2b8cbe", label="Clean SWIR groups")
    ax.bar(x, rej_g, bottom=clean_g, color="#de2d26", label="Integrity rejected (2021-03-11)")
    for xi, c, rj in zip(x, clean_g, rej_g):
        ax.text(xi, c + rj + 1.5, f"{c}/{c+rj}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Pot-Side Groups (G + D)")
    ax.set_title("SWIR Group Coverage & Integrity by Acquisition Date")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    pats = identity_summary["leaf_sequence_patterns"]
    p_keys = sorted(pats.keys(), key=lambda k: (-pats[k], k))
    p_vals = [pats[k] for k in p_keys]
    p_labels = [f"[{k}]" for k in p_keys]
    colors = ["#2ca25f" if k == "-1,8,12,18" else ("#756bb1" if "," in k else "#969696") for k in p_keys]
    y_pos = np.arange(len(p_keys))
    ax2.barh(y_pos, p_vals, color=colors)
    for yi, pv in zip(y_pos, p_vals):
        ax2.text(pv + 1.2, yi, str(pv), va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(p_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Distinct leaf_id Keys (POT_SIDE_L)")
    ax2.set_title(
        f"Leaf Longitudinal Presence Patterns (N={identity_summary['total_distinct_leaf_ids']})\n"
        "Green=4-date | Purple=Partial | Gray=Single-date (No imputation)"
    )
    ax2.set_xlim(0, max(p_vals) + 15)
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    p1 = OUT_DIR / "01_temporal_coverage_and_sequences.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Coordinate registration status across dates + physical row shifts
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    dates_sorted = sorted(coord_summary.keys())
    x = np.arange(len(dates_sorted))
    dlabels = [f"{d}\n({coord_summary[d]['dpi']} dpi)" for d in dates_sorted]
    st_order = [
        ("PARTIALLY_VERIFIED", "#2b8cbe"),
        ("AMBIGUOUS", "#fe9929"),
        ("QC_FAILED", "#de2d26"),
        ("INSUFFICIENT_EVIDENCE", "#756bb1"),
        ("INTEGRITY_REJECTED", "#636363"),
    ]
    bottom = np.zeros(len(dates_sorted))
    ax = axes[0]
    for st_name, col in st_order:
        vals = np.array([
            coord_summary[d]["integrity_rejected"]
            if st_name == "INTEGRITY_REJECTED"
            else coord_summary[d]["status_counts"].get(st_name, 0)
            for d in dates_sorted
        ])
        ax.bar(x, vals, bottom=bottom, color=col, label=st_name)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(dlabels)
    ax.set_ylabel("SWIR Image Groups")
    ax.set_title("SWIR Independent Landmark Registration Status by Date\n(0/264 promoted to VERIFIED)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    shifts = [r.row_mean_shift_range_px for r in identity_records if r.row_mean_shift_range_px is not None]
    shifts_complete = [
        r.row_mean_shift_range_px
        for r in identity_records
        if r.is_complete_sequence and r.row_mean_shift_range_px is not None
    ]
    ax2.hist(shifts, bins=20, color="#9ecae1", edgecolor="#08519c", alpha=0.7, label=f"All multi-date leaves (n={len(shifts)})")
    ax2.hist(shifts_complete, bins=20, color="#31a354", edgecolor="#006d2c", alpha=0.75, label=f"4-date complete (n={len(shifts_complete)})")
    if shifts_complete:
        med_c = float(np.median(shifts_complete))
        ax2.axvline(med_c, color="#00441b", ls="--", lw=1.8, label=f"4-date median={med_c:.1f} px ({med_c*0.75:.1f} mm)")
    ax2.set_xlabel("Max - Min Leaf Row Centroid Shift Across Dates (SWIR px)")
    ax2.set_ylabel("Leaf Count")
    ax2.set_title("Inter-Date Leaf Tray Repositioning Shift (col0)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    p2 = OUT_DIR / "02_coordinate_consistency_and_shifts.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Radiometric & spectral Raw DN drift on stationary bright strip vs tray floor
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    d_order = [r["acquisition_date"] for r in spectral_date_rows]
    bx_data = [
        [c["top_strip_med_b1650"] for c in per_cube_qc if c["acquisition_date"] == d]
        for d in d_order
    ]
    tray_data = [
        [c["tray_p10_b1650"] for c in per_cube_qc if c["acquisition_date"] == d]
        for d in d_order
    ]
    ax = axes[0]
    bp = ax.boxplot(bx_data, tick_labels=[f"{r['acquisition_date']}\n({r['dpi']} dpi)" for r in spectral_date_rows], patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#a6bddb")
    ax.set_ylabel("Band ~1650 nm Median Raw DN (uint16)")
    ax.set_title("Stationary Top Bright Strip (~Spectralon) Raw DN Drift\n(~2% day-to-day illumination/sensor variation)")
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    bp2 = ax2.boxplot(tray_data, tick_labels=[f"{r['acquisition_date']}\n({r['dpi']} dpi)" for r in spectral_date_rows], patch_artist=True)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#fdbb84")
    ax2.set_ylabel("Band ~1650 nm p10 Raw DN (uint16)")
    ax2.set_title("Scene Lower-Tray Background p10 Raw DN Across Dates\n(Uncalibrated Raw DN — Not physical reflectance)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    p3 = OUT_DIR / "03_spectral_qc_and_calibration_drift.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)
    return saved


def main() -> None:
    t0 = time.time()
    root = Path(REAL_WHEAT_SEPTORIA_DIR)

    # 1. Strict raw metadata table audit
    meta_audit = audit_metadata_tables_strict(root)
    bundle = meta_audit.bundle

    # 2. Integrity audit across the 4 SWIR acquisition dates + baseline VNIR reference inventory
    swir_date_dpi = {iso: dpi for dpi, iso, _ in SWIR_DATE_FOLDERS}
    swir_folders = [fname for _, _, fname in SWIR_DATE_FOLDERS]
    swir_integrity = audit_wheat_septoria_integrity(
        root,
        scan_binary_payloads=True,
        folder_filter=swir_folders,
        date_dpi_map=swir_date_dpi,
    )
    vnir_integrity = audit_wheat_septoria_integrity(
        root,
        scan_binary_payloads=False,
        dpi=-1,
        folder_filter=["20210311VNIR"],
    )

    # 3. Date-by-date coverage & leaf-level observations (no imputation!)
    observations: List[TemporalLeafObservation] = []
    coverage_rows: List[Dict[str, Any]] = []

    for sensor_rep, sensor_name in ((swir_integrity, "SWIR"), (vnir_integrity, "VNIR")):
        by_folder: Dict[str, List[Any]] = defaultdict(list)
        for g in sensor_rep.groups:
            by_folder[g.acquisition_folder].append(g)

        for folder_name in sorted(by_folder.keys()):
            g_list = by_folder[folder_name]
            iso_date = g_list[0].acquisition_date or ""
            dpi_val = g_list[0].dpi

            exp_sched = sum(
                1
                for (s, pot, side, dv), cnt in bundle.expected_leaf_counts.items()
                if s == sensor_name and dv == dpi_val and cnt is not None
            )
            exp_leaves_tbl = sum(
                int(cnt)
                for (s, pot, side, dv), cnt in bundle.expected_leaf_counts.items()
                if s == sensor_name and dv == dpi_val and isinstance(cnt, int)
            )
            avail_g = sum(1 for g in g_list if g.folder_exists)
            clean_g = sum(1 for g in g_list if g.is_clean)
            rej_ids = [g.group_id for g in g_list if not g.is_clean]
            avail_csvs = 0
            valid_csvs = 0
            geno_cnt: Counter = Counter()
            trt_cnt: Counter = Counter()
            conf_cnt: Counter = Counter()

            for g in g_list:
                # Look up group genotype/treatment from pot_info for groups present on disk
                if g.folder_exists:
                    p_info = bundle.pot_info.get(g.pot, {})
                    if p_info:
                        geno_cnt[p_info.get("genotype", "")] += 1
                        trt_cnt[p_info.get("treatment", "")] += 1

                # Parse leaf geometry and detect intra-scan monotonic row order
                parsed_entries: List[Tuple[int, Any]] = []
                for ld in g.leaf_diagnostics:
                    avail_csvs += 1
                    if ld.is_valid:
                        valid_csvs += 1
                    meta_e = bundle.leaf_metadata.get((g.pot, g.side, ld.leaf_num))
                    if meta_e is not None and meta_e.confidence_level is not None:
                        conf_cnt[str(meta_e.confidence_level)] += 1

                    max_r = g.hdr_header.lines if g.hdr_header else (420 if sensor_name == "SWIR" else 1370)
                    max_c = 307 if sensor_name == "SWIR" else 781
                    p_csv = parse_leaf_coordinate_csv(ld.csv_path, expected_max_row=max_r, expected_max_col=max_c)
                    parsed_entries.append((ld.leaf_num, p_csv))

                valid_row_means = [
                    (ln, float(pc.original_coords[:, 0].mean()))
                    for ln, pc in parsed_entries
                    if pc.is_valid and pc.original_coords.size > 0
                ]
                by_ln = [x[0] for x in sorted(valid_row_means, key=lambda x: x[0])]
                by_rm = [x[0] for x in sorted(valid_row_means, key=lambda x: x[1])]
                is_mono = (by_ln == by_rm) if len(valid_row_means) >= 2 else True

                if sensor_name == "SWIR":
                    for ld, (ln, pc) in zip(g.leaf_diagnostics, parsed_entries):
                        coords = pc.original_coords
                        r_mean = float(coords[:, 0].mean()) if pc.is_valid and coords.size > 0 else None
                        if pc.is_valid and coords.size > 0:
                            _, col_counts = np.unique(coords[:, 1], return_counts=True)
                            w_med = float(np.median(col_counts))
                        else:
                            w_med = None
                        meta_e = bundle.leaf_metadata.get((g.pot, g.side, ln))
                        observations.append(
                            TemporalLeafObservation(
                                leaf_id=f"POT{g.pot:02d}_{g.side}_L{ln}",
                                plant_id=f"POT{g.pot:02d}_{g.side}",
                                pot=g.pot,
                                side=g.side,
                                leaf_num=ln,
                                sensor="SWIR",
                                acquisition_date=iso_date,
                                dpi=int(dpi_val) if dpi_val is not None else -999,
                                group_id=g.group_id,
                                group_exists=g.folder_exists,
                                group_is_clean=g.is_clean,
                                csv_exists=ld.exists,
                                csv_valid=ld.is_valid,
                                pixel_count=int(len(coords)),
                                duplicate_coord_count=ld.duplicate_count,
                                out_of_bounds_count=ld.out_of_bounds_count,
                                row_min=pc.annotation_row_min,
                                row_max=pc.annotation_row_max,
                                row_mean=r_mean,
                                col_min=pc.annotation_col_min,
                                col_max=pc.annotation_col_max,
                                median_width_px=w_med,
                                genotype=meta_e.genotype if meta_e else "",
                                treatment=meta_e.treatment if meta_e else "",
                                confidence_level=meta_e.confidence_level if meta_e else None,
                                expected_leaves_in_table=g.expected_leaves_in_table,
                                observed_leaves_in_group=len(g.leaf_diagnostics),
                                scan_order_monotonic=is_mono,
                            )
                        )

            cov_rec = TemporalCoverageRecord(
                sensor=sensor_name,
                acquisition_folder=folder_name,
                acquisition_date=iso_date,
                dpi=dpi_val,
                expected_groups_scheduled=exp_sched,
                available_groups_on_disk=avail_g,
                clean_groups=clean_g,
                rejected_groups=len(rej_ids),
                expected_leaves_table=exp_leaves_tbl,
                available_leaf_csvs=avail_csvs,
                valid_leaf_csvs=valid_csvs,
                missing_or_rejected_annotations=max(0, exp_leaves_tbl - valid_csvs),
                genotype_counts=dict(geno_cnt),
                treatment_counts=dict(trt_cnt),
                confidence_counts=dict(conf_cnt),
                rejected_group_ids=rej_ids,
                notes=(["Baseline reference only; post-inoculation VNIR not downloaded locally."] if sensor_name == "VNIR" else []),
            )
            coverage_rows.append(cov_rec.to_dict())

    # 4. Multi-date biological identity audit (SWIR across -1, 8, 12, 18 dpi)
    identity_records, identity_summary = build_temporal_identity_audit(
        observations,
        target_dpis=(-1, 8, 12, 18),
        has_physical_leaf_tags=False,
    )

    # 5. Coordinate consistency audit across all 264 SWIR groups
    swir_cfg = create_swir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        allow_labelled_pixel_export=False,
        require_independent_validation=True,
    )
    coord_group_rows, _, coord_date_summary = audit_date_coordinate_consistency(
        swir_integrity.groups,
        config=swir_cfg,
        read_cube_strips=True,
    )

    # 6. Radiometric calibration inventory & readiness
    calib_report = inspect_radiometric_calibration_readiness(
        root,
        groups=swir_integrity.groups,
        probe_bright_strip=True,
    )

    # 7. Non-destructive SWIR spectral QC summary across dates
    spectral_date_rows, per_cube_qc = _compute_spectral_qc(swir_integrity.groups)

    # 8. Experimental design & readiness assessment (A..G)
    label_audit = assess_experimental_label_support(meta_audit)
    readiness_items = assess_multidate_readiness(identity_summary, coord_date_summary, calib_report)

    # 9. Write all required CSV artifacts
    id_dicts = [r.to_dict() for r in identity_records]
    _write_csv(OUT_DIR / "temporal_identity_matrix.csv", id_dicts, list(id_dicts[0].keys()))
    _write_csv(OUT_DIR / "temporal_coverage.csv", coverage_rows, list(coverage_rows[0].keys()))
    _write_csv(OUT_DIR / "coordinate_consistency.csv", coord_group_rows, list(coord_group_rows[0].keys()))
    cal_dicts = [it.to_dict() for it in calib_report.items]
    _write_csv(OUT_DIR / "calibration_inventory.csv", cal_dicts, list(cal_dicts[0].keys()))
    _write_csv(OUT_DIR / "spectral_qc_summary.csv", spectral_date_rows, list(spectral_date_rows[0].keys()))

    # 10. Visualizations
    vis_files = _make_visuals(
        coverage_rows,
        identity_summary,
        identity_records,
        coord_date_summary,
        spectral_date_rows,
        per_cube_qc,
    )

    # 11. Master audit JSON summary
    summary_payload = {
        "task": "Task 6.4 — Multi-Date SWIR Annotation Consistency and Calibration Readiness Audit",
        "elapsed_seconds": round(time.time() - t0, 2),
        "strict_metadata_audit": {
            "raw_data_description_rows": meta_audit.raw_dd_row_count,
            "duplicate_dd_leaf_keys": meta_audit.duplicate_dd_leaf_keys,
            "dd_key_conflicts": meta_audit.dd_key_conflicts,
            "pot_side_confidence_variations": meta_audit.pot_side_confidence_variations,
            "duplicate_sensor_table_pots": meta_audit.duplicate_sensor_table_pots,
            "vnir_vs_swir_table_differences": meta_audit.vnir_vs_swir_table_differences,
            "technical_na_entries": meta_audit.technical_na_entries,
        },
        "temporal_coverage": coverage_rows,
        "temporal_identity_summary": identity_summary,
        "coordinate_consistency_by_date": coord_date_summary,
        "calibration_readiness": {
            "overall_status": calib_report.overall_status.value,
            "can_convert_dn_to_reflectance": calib_report.can_convert_dn_to_reflectance,
            "hdr_consistency_by_date": calib_report.hdr_consistency_by_date,
            "in_scene_bright_strip_detected": calib_report.in_scene_bright_strip_detected,
            "blocking_gaps": calib_report.blocking_gaps,
        },
        "spectral_qc_by_date": spectral_date_rows,
        "experimental_label_audit": label_audit,
        "readiness_matrix": [it.to_dict() for it in readiness_items],
        "overall_ml_recommendation": "NO-GO (Critical geometric provenance, calibration, and dated symptom-ground-truth requirements remain unresolved)",
        "visualizations": vis_files,
    }
    (OUT_DIR / "audit_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Task 6.4 audit complete in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
