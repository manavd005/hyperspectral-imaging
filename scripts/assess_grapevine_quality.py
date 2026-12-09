"""CLI entrypoint for Task 7D Grapevine Hyperspectral Quality Assessment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.grapevine_quality import run_grapevine_poc_quality_assessment


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 7D quality audit on the 8-cube Grapevine POC.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "datasets" / "grapevine_poc",
        help="Root directory holding the 8 authenticated Grapevine POC cubes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "grapevine_task_7d",
        help="Directory where quality CSVs, figures, and metadata JSON will be written.",
    )
    args = parser.parse_args()

    res = run_grapevine_poc_quality_assessment(args.data_root, args.output_dir)
    print(f"Completed quality assessment for {len(res['summary_df'])} cubes -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
