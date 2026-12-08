"""Generate summary visualization 00_task_6_2_summary.png from saved CSV/JSON metrics."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    summary = json.loads((OUT_DIR / "audit_summary.json").read_text(encoding="utf-8"))
    reg_df = pd.read_csv(OUT_DIR / "registration_evidence.csv")
    read_df = pd.read_csv(OUT_DIR / "extraction_readiness.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), dpi=150)

    # Panel A: Registration status counts per sensor
    ax = axes[0]
    statuses = ["PARTIALLY_VERIFIED", "AMBIGUOUS", "QC_FAILED", "INSUFFICIENT_EVIDENCE"]
    x = np.arange(len(statuses))
    w = 0.36
    v_cnts = [summary["by_sensor"]["VNIR"]["independent_registration_status_counts"].get(s, 0) for s in statuses]
    s_cnts = [summary["by_sensor"]["SWIR"]["independent_registration_status_counts"].get(s, 0) for s in statuses]
    b1 = ax.bar(x - w / 2, v_cnts, w, label="VNIR (96 groups)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, s_cnts, w, label="SWIR (96 groups)", color="#ff7f0e")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, str(int(b.get_height())), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["PARTIALLY\nVERIFIED", "AMBIGUOUS", "QC_FAILED", "INSUFF.\nEVIDENCE"], fontsize=8)
    ax.set_ylabel("Number of group images")
    ax.set_title("A. Independent Registration Status (192 Groups)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel B: Leaf extraction readiness & contamination risk
    ax = axes[1]
    cats = ["Total Audited\nLeaves", "Confident Leaf\nAttribution", "Conditionally\nGeo-Ready", "Verified Pixel\nExport Allowed"]
    x2 = np.arange(len(cats))
    v_r = [
        len(read_df[read_df["sensor"] == "VNIR"]),
        int(read_df[read_df["sensor"] == "VNIR"]["confident_leaf_attribution"].sum()),
        int(read_df[read_df["sensor"] == "VNIR"]["conditional_geometrically_ready"].sum()),
        int(read_df[read_df["sensor"] == "VNIR"]["labelled_pixel_export_allowed"].sum()),
    ]
    s_r = [
        len(read_df[read_df["sensor"] == "SWIR"]),
        int(read_df[read_df["sensor"] == "SWIR"]["confident_leaf_attribution"].sum()),
        int(read_df[read_df["sensor"] == "SWIR"]["conditional_geometrically_ready"].sum()),
        int(read_df[read_df["sensor"] == "SWIR"]["labelled_pixel_export_allowed"].sum()),
    ]
    b1 = ax.bar(x2 - w / 2, v_r, w, label="VNIR (236 leaves)", color="#2ca02c")
    b2 = ax.bar(x2 + w / 2, s_r, w, label="SWIR (259 leaves)", color="#9467bd")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, str(int(b.get_height())), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Number of leaf CSVs")
    ax.set_title("B. Leaf Extraction Readiness (495 Leaves)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: Held-out validation RMSE vs fit ambiguity delta
    ax = axes[2]
    for s, col, mk in (("VNIR", "#1f77b4", "o"), ("SWIR", "#ff7f0e", "s")):
        sub = reg_df[(reg_df["sensor"] == s) & reg_df["val_rmse_px"].notna() & reg_df["fit_ambiguity_delta_px"].notna()]
        ax.scatter(sub["fit_ambiguity_delta_px"], sub["val_rmse_px"], c=col, marker=mk, alpha=0.65, s=28, label=s)
    ax.axhline(1.25, color="#1f77b4", ls="--", lw=1, alpha=0.6, label="VNIR max val_rmse (1.25px)")
    ax.axvline(0.12, color="#d62728", ls=":", lw=1.2, label="VNIR min amb_delta (0.12px)")
    ax.set_ylim(0, min(6.0, float(reg_df["val_rmse_px"].max()) + 0.5))
    ax.set_xlabel("Fitting ambiguity delta RMSE (px)")
    ax.set_ylabel("Held-out validation RMSE (px)")
    ax.set_title("C. Identifiability vs Held-Out Residual Error")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Task 6.2 Independent Registration & Leaf Spectral Extraction Readiness Summary", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "00_task_6_2_summary.png", dpi=150)
    plt.close(fig)
    print("Saved 00_task_6_2_summary.png")


if __name__ == "__main__":
    main()
