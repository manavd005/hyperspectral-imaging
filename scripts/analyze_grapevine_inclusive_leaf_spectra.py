"""CLI runner for Task 7E-R2 Inclusive Grapevine Candidate Leaf Mask & Analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.grapevine_inclusive_leaf_analysis import run_grapevine_poc_inclusive_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 7E-R2 multi-cue inclusive Grapevine leaf analysis.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "datasets" / "grapevine_poc",
        help="Root directory holding the 8 verified Grapevine POC cubes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "grapevine_task_7e_r2",
        help="Directory for Task 7E-R2 CSVs, masks, figures, and report assets.",
    )
    args = parser.parse_args()

    res = run_grapevine_poc_inclusive_analysis(args.data_root, args.output_dir, save_masks=True)
    print(f"Completed Task 7E-R2 inclusive analysis for {len(res['mask_summary_df'])} cubes -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
