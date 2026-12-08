"""
Task 6.2 — Full Independent Annotation Registration & Leaf-Level Extraction
Readiness Audit across the downloaded Wheat Septoria dataset (minor project data/).

Produces:
    - diagnostics/roi_mapping/task_6_2/registration_evidence.csv
    - diagnostics/roi_mapping/task_6_2/extraction_readiness.csv
    - diagnostics/roi_mapping/task_6_2/audit_summary.json
    - Representative VNIR & SWIR visual comparisons
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "diagnostics" / "roi_mapping"))

from generate_diagnostics import norm_stretch  # noqa: E402
from src.data.envi_loader import load_envi_cube  # noqa: E402
from src.datasets import (  # noqa: E402
    REAL_WHEAT_SEPTORIA_DIR,
    CoordinateTransformMode,
    VerificationStatus,
    assess_group_leaf_extraction_readiness,
    audit_wheat_septoria_integrity,
    create_swir_transform_config,
    create_vnir_transform_config,
    evaluate_independent_group_registration,
    extract_vertical_gradient_edges,
    parse_leaf_coordinate_csv,
)
from src.datasets.wheat_septoria_coordinates import (  # noqa: E402
    _extract_broadband_leaf_centerline,
    _extract_valid_interior_pixels,
    apply_coordinate_transform,
)

OUT_DIR = Path(__file__).resolve().parent


def _read_strip_gray(bin_path: Path, hdr: Any, parsed_leaves: List[Any], pad_r: int) -> np.ndarray:
    """Load broadband gray image only along leaf strips via memmap (payload already audited)."""
    cube = load_envi_cube(bin_path, hdr_path=hdr.hdr_path, use_memmap=True, reject_all_zero=False, reject_partial_zero=False)
    gray = np.zeros((hdr.lines, hdr.samples), dtype=np.float64)
    b_step = max(1, hdr.bands // 16)
    for _, p in parsed_leaves:
        if not p.is_valid or p.original_coords.size == 0:
            continue
        y0 = max(0, int(p.original_coords[:, 0].min() - 1) - pad_r - 2)
        y1 = min(hdr.lines, int(p.original_coords[:, 0].max() - 1) + pad_r + 3)
        gray[y0:y1, :] = cube.cube[y0:y1, :, ::b_step].mean(axis=2, dtype=np.float64)
    del cube
    return gray


def make_comparison_figure(
    sensor: str,
    title: str,
    out_path: Path,
    groups_data: List[Dict[str, Any]],
) -> None:
    """Plot 2 representative groups side-by-side (e.g., passing vs rejected)."""
    n_rows = len(groups_data)
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 5.2 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, item in enumerate(groups_data):
        gid = item["gid"]
        gray = item["gray"]
        reg = item["reg"]
        cfg = item["cfg"]
        leaves = item["leaves"]
        pad_r = 14 if sensor == "VNIR" else 5
        min_w = 3 if sensor == "VNIR" else 1

        dc_plot = reg["dc_fit"] if reg["dc_fit"] is not None else int(round(0.5 * sum(cfg.dc_range)))
        # Left panel: Fitting leaf(ves) with Otsu fitting landmarks vs transformed CSV
        ax_f = axes[r_i, 0]
        fit_nums = reg["fitting_leaf_nums"] or [l for l, _ in leaves[:1]]
        pf = next(p for ln, p in leaves if ln == fit_nums[0])
        r0 = max(0, int(pf.original_coords[:, 0].min() - 1) - pad_r)
        r1 = min(cfg.native_height, int(pf.original_coords[:, 0].max() - 1) + pad_r + 1)
        ax_f.imshow(norm_stretch(gray[r0:r1, :], 2, 98), cmap="gray", aspect="auto", extent=[0, cfg.native_width - 1, r1 - 0.5, r0 - 0.5])
        y_otsu = _extract_broadband_leaf_centerline(gray, r0 + pad_r, r1 - pad_r - 1, pad_rows=pad_r, min_width=min_w)
        xs = np.arange(cfg.native_width)
        ok_o = np.isfinite(y_otsu)
        ax_f.plot(xs[ok_o], y_otsu[ok_o], color="#ffffff", lw=1.8, label="Fit landmarks: broadband Otsu centerline")
        tr_f = apply_coordinate_transform(pf.original_coords, cfg, dc_plot)
        interior_f = _extract_valid_interior_pixels(pf.original_coords, tr_f, cfg)
        ax_f.scatter(tr_f[:, 1], tr_f[:, 0], s=0.35, color="#00ffff", alpha=0.28, label=f"Transformed CSV @ dc={dc_plot}")
        if interior_f.size > 0:
            ax_f.scatter(interior_f[:, 1], interior_f[:, 0], s=0.35, color="#00ff66", alpha=0.35, label="Trimmed+eroded interior")
        ax_f.set_title(
            f"{sensor} {gid} — Fitting Leaf {fit_nums[0]} | dc_fit={reg['dc_fit']} "
            f"(fit_rmse={reg['fit_rmse_px']}px, amb_delta={reg['fit_ambiguity_delta_px']}px)"
        )
        ax_f.set_xlabel("Native sample col")
        ax_f.set_ylabel("Native line row")
        ax_f.legend(fontsize=7.5, loc="best", framealpha=0.85)

        # Right panel: Strictly held-out Validation leaf with gradient edge landmarks
        ax_v = axes[r_i, 1]
        val_nums = reg["validation_leaf_nums"] or [l for l, _ in leaves[-1:]]
        pv = next(p for ln, p in leaves if ln == val_nums[0])
        rv0 = max(0, int(pv.original_coords[:, 0].min() - 1) - pad_r)
        rv1 = min(cfg.native_height, int(pv.original_coords[:, 0].max() - 1) + pad_r + 1)
        ax_v.imshow(norm_stretch(gray[rv0:rv1, :], 2, 98), cmap="gray", aspect="auto", extent=[0, cfg.native_width - 1, rv1 - 0.5, rv0 - 0.5])
        y_grad, _ = extract_vertical_gradient_edges(gray, rv0 + pad_r, rv1 - pad_r - 1, pad_rows=pad_r, min_width=min_w)
        ok_g = np.isfinite(y_grad)
        ax_v.plot(xs[ok_g], y_grad[ok_g], color="#ffcc00", lw=1.8, label="Val landmarks: |dI/dy| gradient edges")
        tr_v = apply_coordinate_transform(pv.original_coords, cfg, dc_plot)
        ax_v.scatter(tr_v[:, 1], tr_v[:, 0], s=0.35, color="#ff44cc", alpha=0.28, label=f"Held-out leaf transformed @ dc={dc_plot}")
        ax_v.set_title(
            f"{sensor} {gid} — Held-out Val Leaf {val_nums[0]} | Status={reg['verification_status']} ({reg['confidence']})\n"
            f"val_rmse={reg['val_rmse_px']}px, max_err={reg['val_max_error_px']}px, dc_gap={reg['fit_val_dc_gap_px']}px"
        )
        ax_v.set_xlabel("Native sample col")
        ax_v.set_ylabel("Native line row")
        ax_v.legend(fontsize=7.5, loc="best", framealpha=0.85)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    # Skip slow full-cube zero scan and combine file audit with live cube load checks
    # so exact zero/partial-zero payloads are STILL verified cleanly once per cube.
    integ = audit_wheat_septoria_integrity(REAL_WHEAT_SEPTORIA_DIR, scan_binary_payloads=True, dpi=-1)

    vnir_cfg = create_vnir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        allow_labelled_pixel_export=False,
        require_independent_validation=True,
    )
    swir_cfg = create_swir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        allow_labelled_pixel_export=False,
        require_independent_validation=True,
    )

    reg_rows: List[Dict[str, Any]] = []
    readiness_rows: List[Dict[str, Any]] = []
    vis_candidates: Dict[str, Dict[str, Any]] = {"VNIR": {}, "SWIR": {}}

    for grp in integ.groups:
        s = grp.sensor
        cfg = vnir_cfg if s == "VNIR" else swir_cfg
        pad_r = 14 if s == "VNIR" else 5
        cube_valid = (grp.payload_status == "valid_non_zero") and grp.has_hdr and grp.hdr_header is not None

        leaves_parsed = []
        if grp.hdr_header is not None:
            ann_h = grp.hdr_header.lines
        else:
            ann_h = cfg.native_height
        for ld in grp.leaf_diagnostics:
            p = parse_leaf_coordinate_csv(ld.csv_path, expected_max_row=ann_h, expected_max_col=cfg.expected_annotation_width)
            leaves_parsed.append((ld.leaf_num, p))

        gray_img = None
        if cube_valid and grp.hdr_header is not None:
            bin_path = Path(grp.folder_path) / f"{grp.group_id}.hyspex"
            gray_img = _read_strip_gray(bin_path, grp.hdr_header, leaves_parsed, pad_r=pad_r)

        reg = evaluate_independent_group_registration(leaves_parsed, cfg, gray_img)
        reg_dict = reg.to_dict()
        reg_dict["group_id"] = grp.group_id
        reg_dict["cube_valid"] = cube_valid
        reg_dict["payload_status"] = grp.payload_status
        reg_rows.append(reg_dict)

        # Evaluate leaf readiness for every leaf present (or placeholder if none)
        if leaves_parsed:
            r_list = assess_group_leaf_extraction_readiness(
                s, grp.group_id, leaves_parsed, cfg, reg, gray_img, cube_valid
            )
            for r in r_list:
                d = r.to_dict()
                meta_entry = integ.metadata_bundle.leaf_metadata.get((grp.pot, grp.side, r.leaf_num)) if integ.metadata_bundle else None
                d["genotype"] = meta_entry.genotype if meta_entry else ""
                d["treatment"] = meta_entry.treatment if meta_entry else ""
                d["confidence_level"] = meta_entry.confidence_level if meta_entry else None
                d["acquisition_date"] = grp.acquisition_date or ""
                d["dpi"] = grp.dpi
                readiness_rows.append(d)

        # Save representative samples for visualization
        if cube_valid and gray_img is not None:
            if reg.verification_status == VerificationStatus.PARTIALLY_VERIFIED and "pass" not in vis_candidates[s]:
                if grp.group_id in ("01_G", "14_D", "39_D", "02_D", "07_G", "34_G") or len(vis_candidates[s]) == 0:
                    vis_candidates[s]["pass"] = {"gid": grp.group_id, "gray": gray_img, "reg": reg_dict, "cfg": cfg, "leaves": leaves_parsed}
            elif reg.verification_status in (VerificationStatus.AMBIGUOUS, VerificationStatus.QC_FAILED) and "reject" not in vis_candidates[s]:
                if grp.group_id in ("02_D", "12_D", "01_D", "05_D") or reg.verification_status == VerificationStatus.QC_FAILED:
                    vis_candidates[s]["reject"] = {"gid": grp.group_id, "gray": gray_img, "reg": reg_dict, "cfg": cfg, "leaves": leaves_parsed}

    # Write registration_evidence.csv
    reg_csv = OUT_DIR / "registration_evidence.csv"
    with reg_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
        w.writeheader()
        w.writerows(reg_rows)

    # Write extraction_readiness.csv
    read_csv = OUT_DIR / "extraction_readiness.csv"
    with read_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(readiness_rows[0].keys()))
        w.writeheader()
        w.writerows(readiness_rows)

    # Generate summary JSON
    summary: Dict[str, Any] = {"elapsed_s": round(time.time() - t0, 2), "integrity": integ.summary(), "by_sensor": {}}
    for s in ("VNIR", "SWIR"):
        sr = [r for r in reg_rows if r["sensor"] == s]
        sl = [r for r in readiness_rows if r["sensor"] == s]
        status_cnts: Dict[str, int] = {}
        for r in sr:
            st = r["verification_status"]
            status_cnts[st] = status_cnts.get(st, 0) + 1
        conf_cnts: Dict[str, int] = {}
        for r in sr:
            c = r["confidence"]
            conf_cnts[c] = conf_cnts.get(c, 0) + 1
        val_rmses = [r["val_rmse_px"] for r in sr if r["val_rmse_px"] is not None]
        val_maxs = [r["val_max_error_px"] for r in sr if r["val_max_error_px"] is not None]
        dcs_pass = [r["dc_fit"] for r in sr if r["has_sufficient_evidence"] and r["dc_fit"] is not None]
        risk_cnts: Dict[str, int] = {}
        for r in sl:
            rk = r["contamination_risk"]
            risk_cnts[rk] = risk_cnts.get(rk, 0) + 1

        summary["by_sensor"][s] = {
            "total_groups": len(sr),
            "valid_cube_groups": sum(1 for r in sr if r["cube_valid"]),
            "independent_registration_status_counts": status_cnts,
            "confidence_counts": conf_cnts,
            "supported_groups_count": sum(1 for r in sr if r["has_sufficient_evidence"]),
            "rejected_registration_groups_count": sum(1 for r in sr if not r["has_sufficient_evidence"]),
            "dc_fit_range_supported": [min(dcs_pass), max(dcs_pass)] if dcs_pass else None,
            "val_rmse_median_px": round(float(np.median(val_rmses)), 4) if val_rmses else None,
            "val_max_err_median_px": round(float(np.median(val_maxs)), 4) if val_maxs else None,
            "total_leaf_csvs_audited": len(sl),
            "conditional_geometrically_ready_leaves": sum(1 for r in sl if r["conditional_geometrically_ready"]),
            "labelled_pixel_export_allowed_leaves": sum(1 for r in sl if r["labelled_pixel_export_allowed"]),
            "contamination_risk_counts": risk_cnts,
        }

    (OUT_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Generate representative figures
    for s in ("VNIR", "SWIR"):
        items = [v for k, v in vis_candidates[s].items()]
        if items:
            make_comparison_figure(
                s,
                f"Task 6.2 Independent Fit-vs-Validation Registration Evidence ({s})",
                OUT_DIR / f"{s.lower()}_independent_registration_comparison.png",
                items,
            )
            print(f"Saved {s.lower()}_independent_registration_comparison.png")


if __name__ == "__main__":
    main()
