"""
Reproducible training & evaluation CLI for the Wageningen UAV Potato Disease
Deep MLP & Random Forest models (Task 10F).

Usage:
    python3 -m scripts.train_potato_disease_model
"""

from __future__ import annotations

import json

from src.models.potato_disease import (
    DEFAULT_POTATO_DATA_DIR,
    DEFAULT_POTATO_META_PATH,
    DEFAULT_POTATO_MODEL_PATH,
    train_and_evaluate_potato_models,
)


def main() -> None:
    meta = train_and_evaluate_potato_models(
        dataset_root=DEFAULT_POTATO_DATA_DIR,
        model_path=DEFAULT_POTATO_MODEL_PATH,
        meta_path=DEFAULT_POTATO_META_PATH,
        random_state=42,
    )
    print(json.dumps(meta["evaluation"], indent=2))


if __name__ == "__main__":
    main()
