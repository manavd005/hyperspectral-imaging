"""
Self-contained unit tests for Task 10F Experimental Potato Disease Models
(`src/models/potato_disease.py`) and FastAPI `/api/experimental/*` routes.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image as PILImage
import pytest

import backend.main as web_backend
from src.models.potato_disease import (
    POTATO_20B_WAVELENGTHS_NM,
    extract_box_spatial_spectral_features,
    load_potato_model_artifact,
    predict_potato_tile_boxes,
    train_and_evaluate_potato_models,
)


def _create_synthetic_potato_dataset(root: Path) -> None:
    """Create tiny 5-fold synthetic 20-band potato tiles with YOLO boxes & masks."""
    rng = np.random.default_rng(7)
    wls = np.array(POTATO_20B_WAVELENGTHS_NM, dtype=np.float64)
    # Distinct synthetic 20-band curves for HLT (0), BLD (1), PVY (2)
    curves = {
        0: np.where(wls < 690, 0.08, 0.55),
        1: np.where(wls < 690, 0.16, 0.35),
        2: np.where(wls < 560, 0.14, np.where(wls < 700, 0.11, 0.42)),
    }

    for fold in ("0", "1", "2", "3", "4"):
        tdir = root / "band_subset_20b_tiles" / fold
        ldir = root / "labels" / fold
        mdir = root / "marker_mask" / fold
        udir = root / "uncertain_mask" / fold
        for d in (tdir, ldir, mdir, udir):
            d.mkdir(parents=True, exist_ok=True)

        for tile_idx in range(4):
            tid = f"000{tile_idx + 1}"
            cube = np.full((60, 60, 20), 600.0, dtype=np.float32)
            lines = []
            # Place 3 plant boxes per tile covering all 3 classes
            boxes = [
                (0, 0.25, 0.25, 0.25, 0.25),
                (1, 0.65, 0.25, 0.25, 0.25),
                (2, 0.45, 0.70, 0.25, 0.25),
            ]
            for cid, xc, yc, bw, bh in boxes:
                x1, x2 = int((xc - bw / 2) * 60), int((xc + bw / 2) * 60)
                y1, y2 = int((yc - bh / 2) * 60), int((yc + bh / 2) * 60)
                noise = rng.normal(0.0, 0.015, size=(y2 - y1, x2 - x1, 20))
                cube[y1:y2, x1:x2, :] = np.clip((curves[cid] + noise) * 5000.0, 50.0, 12000.0)
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            np.savez_compressed(tdir / f"{tid}.npz", im=cube)
            (ldir / f"{tid}.txt").write_text("\n".join(lines), encoding="utf-8")

            # Add valid 0 masks
            zero_mask = PILImage.fromarray(np.zeros((64, 64), dtype=np.uint8), mode="L")
            zero_mask.save(mdir / f"{tid}.png")
            zero_mask.save(udir / f"{tid}.png")


def test_potato_training_evaluation_and_inference_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify training on folds 0..2, held-out evaluation on fold 4, saving, reloading, and inference."""
    ds_root = tmp_path / "potato_ds"
    _create_synthetic_potato_dataset(ds_root)
    model_path = tmp_path / "models" / "potato.joblib"
    meta_path = tmp_path / "models" / "potato.json"

    meta = train_and_evaluate_potato_models(
        dataset_root=ds_root,
        model_path=model_path,
        meta_path=meta_path,
        random_state=42,
    )
    assert model_path.exists() and meta_path.exists()
    assert meta["split_protocol"]["train_folds"] == ["0", "1", "2"]
    assert meta["split_protocol"]["test_fold"] == "4"
    assert meta["evaluation"]["primary_mlp_test_fold4"]["accuracy"] >= 0.85

    loaded = load_potato_model_artifact(model_path)
    assert "primary_pipeline" in loaded

    pred = predict_potato_tile_boxes("0001", fold="4", dataset_root=ds_root, model_path=model_path)
    assert pred["total_evaluated_boxes"] == 3
    assert pred["tile_accuracy"] >= 0.66

    # Also test FastAPI /api/experimental/* routes
    monkeypatch.setenv("HYPERCROP_POTATO_DIR", str(ds_root))
    monkeypatch.setenv("HYPERCROP_POTATO_MODEL_PATH", str(model_path))
    monkeypatch.setenv("HYPERCROP_POTATO_META_PATH", str(meta_path))
    client = TestClient(web_backend.app)

    status = client.get("/api/experimental/status")
    assert status.status_code == 200
    sj = status.json()
    assert sj["pearl_millet_water_stress"]["status"] == "BLOCKED"
    assert sj["potato_disease_dl"]["available"] is True
    assert len(sj["potato_disease_dl"]["heldout_test_tiles"]) == 4

    inf_resp = client.post(
        "/api/experimental/potato/predict",
        json={"tile_id": "0001", "fold": "4", "model_choice": "primary_mlp"},
    )
    assert inf_resp.status_code == 200
    ij = inf_resp.json()
    assert ij["total_evaluated_boxes"] == 3
    assert ij["tile_image"].startswith("data:image/png;base64,")
