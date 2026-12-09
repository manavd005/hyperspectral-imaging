"""CLI entrypoint for Task 7E Grapevine Candidate Leaf Masking & Leaf-Level Spectral Analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.grapevine_leaf_analysis import run_grapevine_poc_leaf_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 7E candidate leaf masking and spectral analysis.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "datasets" / "grapevine_poc",
        help="Root directory holding the 8 verified Grapevine POC cubes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "grapevine_task_7e",
        help="Directory where Task 7E CSVs, masks, figures, and metadata JSON will be written.",
    )
    args = parser.parse_args()

    res = run_grapevine_poc_leaf_analysis(args.data_root, args.output_dir, save_masks=True)
    print(f"Completed Task 7E leaf analysis for {len(res['mask_summary_df'])} cubes -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
