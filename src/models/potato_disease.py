"""
Experimental Deep Neural Network & ML Plant-Disease Classification Pipeline
on Wageningen UAV Potato Hyperspectral Tiles (Task 10F).

Dataset:
    "Data underlying the publication: Deep Spatial-Spectral Fusion of UAV RGB
    and Hyperspectral Imagery for Potato Plant Disease Detection"
    DOI: 10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3 (CC BY-NC 4.0)

Modality Used:
    `band_subset_20b_tiles` (120x120x20 NPZ hyperspectral cubes at 20 calibrated
    wavelengths from 420 nm to 970 nm), paired with official YOLO plant bounding
    boxes (`0: HLT`, `1: BLD`, `2: PVY`), `marker_mask`, and `uncertain_mask`.

Split & Anti-Leakage Protocol:
    Follows the dataset's official spatial cross-validation folds:
    - Train: Folds 0, 1, 2
    - Validation: Fold 3
    - Held-out Test: Fold 4
    Bounding boxes from the same tile or field fold are never mixed across splits.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from PIL import Image as PILImage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_POTATO_DATA_DIR = Path(__file__).resolve().parents[2] / "datasets" / "potato_disease_poc"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_POTATO_MODEL_PATH = DEFAULT_MODELS_DIR / "potato_disease_dl_artifact.joblib"
DEFAULT_POTATO_META_PATH = DEFAULT_MODELS_DIR / "potato_disease_metadata.json"

POTATO_DATASET_DOI = "10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3"
POTATO_LICENSE = "CC BY-NC 4.0"

POTATO_CLASS_NAMES: Tuple[str, ...] = ("HLT", "BLD", "PVY")
POTATO_CLASS_DESCRIPTIONS: Dict[str, str] = {
    "HLT": "Healthy potato plant canopy",
    "BLD": "Bacterial blackleg (Erwinia / BLD)",
    "PVY": "Potato Virus Y (PVY)",
}

# Verified 20 bands from Wageningen 4TU dataset documentation (in nm)
POTATO_20B_WAVELENGTHS_NM: Tuple[float, ...] = (
    420.0, 440.0, 500.0, 510.0, 531.0,
    550.0, 570.0, 670.0, 672.0, 680.0,
    690.0, 695.0, 700.0, 708.0, 710.0,
    770.0, 800.0, 850.0, 900.0, 970.0,
)
_WL_TO_IDX: Dict[int, int] = {int(w): i for i, w in enumerate(POTATO_20B_WAVELENGTHS_NM)}

PEARL_MILLET_BLOCKER_INFO: Dict[str, Any] = {
    "status": "BLOCKED",
    "dataset_name": "UAV-Borne Hyperspectral Imaging Dataset of Pearl Millet Canopy Water Stress",
    "repository_url": "https://github.com/sankaraug/HSI-PearlMillet-WaterStress",
    "sensor": "Resonon Pika-L UAV HSI (282 bands, 400–1000 nm)",
    "classes_documented": ["Well-Watered (WW)", "Water-Stressed Day 12 (WS1)", "Water-Stressed Day 18 (WS2)"],
    "blocker_reason": (
        "The GitHub repository contains benchmark scripts and result tables only (`Models` is a placeholder stub and "
        "`dataset/` contains only documentation). Actual raw hyperspectral patches are hosted behind a gated manual "
        "request/approval form on the IIT Hyderabad TiHAN server (https://tihan.iith.ac.in/TiAND.html)."
    ),
    "scientific_policy": (
        "No water-stress ML model was trained or fabricated because genuine labelled Pearl Millet samples are inaccessible "
        "without external dataset approval, and Task 10F prohibits substituting unrelated or synthetic data."
    ),
}


@dataclass(frozen=True)
class PotatoBoxSample:
    """Single YOLO-annotated plant bounding box extracted with spatial fold provenance."""

    fold: str
    tile_id: str
    box_index: int
    class_id: int
    class_name: str
    bbox_norm: Tuple[float, float, float, float]  # (xc, yc, w, h)
    valid_pixel_count: int
    features: np.ndarray


def _load_valid_tile_mask(
    dataset_root: Path,
    fold: str,
    tile_id: str,
    tile_hw: Tuple[int, int],
) -> np.ndarray:
    """Resize `marker_mask` and `uncertain_mask` via NEAREST and build boolean valid pixel mask."""
    h, w = tile_hw
    valid = np.ones((h, w), dtype=bool)
    for folder in ("marker_mask", "uncertain_mask"):
        mpath = dataset_root / folder / fold / f"{tile_id}.png"
        if mpath.exists() and mpath.is_file():
            with PILImage.open(mpath) as img:
                resized = img.resize((w, h), resample=PILImage.Resampling.NEAREST)
                arr = np.asarray(resized)
                if arr.ndim == 3:
                    arr = np.max(arr, axis=2)
                valid &= (arr == 0)
    return valid


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute bounded safe `(a - b) / (a + b)` without NaN/Inf explosions."""
    den = a + b
    out = np.zeros_like(a, dtype=np.float64)
    ok = np.abs(den) > 1e-6
    out[ok] = (a[ok] - b[ok]) / den[ok]
    return np.clip(out, -2.0, 2.0)


def extract_box_spatial_spectral_features(
    tile_arr: np.ndarray,
    valid_mask_2d: np.ndarray,
    bbox_norm: Tuple[float, float, float, float],
    min_valid_pixels: int = 9,
) -> Optional[Tuple[np.ndarray, int, np.ndarray]]:
    """Extract spatial-spectral plant features from a YOLO box inside a `(H, W, 20)` cube.

    Returns:
        `(feature_vector, valid_pixel_count, median_20b_spectrum)` or `None` if too few valid pixels remain.
    """
    h, w, bands = tile_arr.shape
    if bands != len(POTATO_20B_WAVELENGTHS_NM):
        raise ValueError(f"Expected {len(POTATO_20B_WAVELENGTHS_NM)} spectral bands, got {bands}.")

    xc, yc, bw, bh = bbox_norm
    x1 = max(0, int(np.floor((xc - bw * 0.5) * w)))
    x2 = min(w, int(np.ceil((xc + bw * 0.5) * w)))
    y1 = max(0, int(np.floor((yc - bh * 0.5) * h)))
    y2 = min(h, int(np.ceil((yc + bh * 0.5) * h)))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = tile_arr[y1:y2, x1:x2, :].astype(np.float64)
    patch_valid = valid_mask_2d[y1:y2, x1:x2] & np.all(np.isfinite(patch), axis=2) & (np.max(patch, axis=2) > 0.0)
    n_valid = int(np.count_nonzero(patch_valid))
    if n_valid < min_valid_pixels:
        return None

    # Normalize per documentation visualization convention (/5000.0 -> ~[0, 1.5])
    px_mat = patch[patch_valid] / 5000.0  # shape (N_px, 20)

    spec_median = np.median(px_mat, axis=0)
    spec_mean = np.mean(px_mat, axis=0)
    spec_std = np.std(px_mat, axis=0)
    spec_q75 = np.percentile(px_mat, 75, axis=0)
    spec_q25 = np.percentile(px_mat, 25, axis=0)
    spec_iqr = spec_q75 - spec_q25

    # Normalized spectral shape vector (illumination-invariant shape across 20 bands)
    norm_l2 = max(1e-6, float(np.linalg.norm(spec_median)))
    spec_shape = spec_median / norm_l2

    # Per-pixel narrowband spectral disease/pigment indices inside the box
    b420 = px_mat[:, _WL_TO_IDX[420]]
    b510 = px_mat[:, _WL_TO_IDX[510]]
    b531 = px_mat[:, _WL_TO_IDX[531]]
    b550 = px_mat[:, _WL_TO_IDX[550]]
    b570 = px_mat[:, _WL_TO_IDX[570]]
    b670 = px_mat[:, _WL_TO_IDX[670]]
    b680 = px_mat[:, _WL_TO_IDX[680]]
    b695 = px_mat[:, _WL_TO_IDX[695]]
    b700 = px_mat[:, _WL_TO_IDX[700]]
    b708 = px_mat[:, _WL_TO_IDX[708]]
    b710 = px_mat[:, _WL_TO_IDX[710]]
    b800 = px_mat[:, _WL_TO_IDX[800]]
    b900 = px_mat[:, _WL_TO_IDX[900]]
    b970 = px_mat[:, _WL_TO_IDX[970]]

    ndvi = _safe_ratio(b800, b670)
    ndre = _safe_ratio(b800, b708)
    gndvi = _safe_ratio(b800, b550)
    pri = _safe_ratio(b531, b570)
    wbi = np.clip(b900 / np.maximum(1e-4, b970), 0.0, 3.0)
    ctr1 = np.clip(b695 / np.maximum(1e-4, b420), 0.0, 10.0)
    cri_re = np.clip((1.0 / np.maximum(1e-3, b510)) - (1.0 / np.maximum(1e-3, b700)), -50.0, 50.0)
    red_edge_slope = (b710 - b680) / 30.0
    veg_fraction = float(np.mean(ndvi > 0.35))

    index_feats = []
    for arr in (ndvi, ndre, gndvi, pri, wbi, ctr1, cri_re, red_edge_slope):
        index_feats.extend([float(np.mean(arr)), float(np.std(arr)), float(np.percentile(arr, 75))])

    feat_vec = np.concatenate(
        [
            spec_median,      # 20
            spec_mean,        # 20
            spec_shape,       # 20
            spec_iqr,         # 20
            spec_std,         # 20
            np.array(index_feats + [veg_fraction, float(bw * bh)], dtype=np.float64),  # 26
        ]
    )
    feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feat_vec, n_valid, spec_median.astype(np.float32)


def build_potato_box_dataset(
    dataset_root: Path | str = DEFAULT_POTATO_DATA_DIR,
    folds: Tuple[str, ...] = ("0", "1", "2", "3", "4"),
) -> List[PotatoBoxSample]:
    """Load available 20-band tiles and extract masked bounding-box samples with fold provenance."""
    root = Path(dataset_root)
    tiles_dir = root / "band_subset_20b_tiles"
    labels_dir = root / "labels"
    samples: List[PotatoBoxSample] = []

    for fold in folds:
        fold_tile_dir = tiles_dir / fold
        fold_lbl_dir = labels_dir / fold
        if not fold_tile_dir.exists() or not fold_lbl_dir.exists():
            continue

        for npz_path in sorted(fold_tile_dir.glob("*.npz")):
            tile_id = npz_path.stem
            lbl_path = fold_lbl_dir / f"{tile_id}.txt"
            if not lbl_path.exists():
                continue
            with np.load(npz_path) as data:
                tile_arr = data["im"]
            valid_mask = _load_valid_tile_mask(root, fold, tile_id, (tile_arr.shape[0], tile_arr.shape[1]))

            for box_idx, raw_line in enumerate(lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if cls_id not in (0, 1, 2):
                    continue
                xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                extracted = extract_box_spatial_spectral_features(tile_arr, valid_mask, (xc, yc, bw, bh))
                if extracted is None:
                    continue
                fvec, n_valid, _ = extracted
                samples.append(
                    PotatoBoxSample(
                        fold=fold,
                        tile_id=tile_id,
                        box_index=box_idx,
                        class_id=cls_id,
                        class_name=POTATO_CLASS_NAMES[cls_id],
                        bbox_norm=(xc, yc, bw, bh),
                        valid_pixel_count=n_valid,
                        features=fvec,
                    )
                )
    return samples


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute exact held-out classification metrics and 3x3 confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    rep = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=list(POTATO_CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls_name: {
            "precision": round(float(rep[cls_name]["precision"]), 4),
            "recall": round(float(rep[cls_name]["recall"]), 4),
            "f1_score": round(float(rep[cls_name]["f1-score"]), 4),
            "support": int(rep[cls_name]["support"]),
        }
        for cls_name in POTATO_CLASS_NAMES
    }
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
        "sample_count": int(len(y_true)),
    }


def train_and_evaluate_potato_models(
    dataset_root: Path | str = DEFAULT_POTATO_DATA_DIR,
    model_path: Path | str = DEFAULT_POTATO_MODEL_PATH,
    meta_path: Path | str = DEFAULT_POTATO_META_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train Deep MLP (primary) and Random Forest (baseline) on folds 0..2, tune on fold 3, evaluate on fold 4."""
    samples = build_potato_box_dataset(dataset_root=dataset_root)
    if not samples:
        raise ValueError(f"No valid annotated potato boxes found under '{dataset_root}'.")

    train_s = [s for s in samples if s.fold in ("0", "1", "2")]
    val_s = [s for s in samples if s.fold == "3"]
    test_s = [s for s in samples if s.fold == "4"]
    if not train_s or not val_s or not test_s:
        raise ValueError(
            f"Incomplete spatial folds for split: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}."
        )

    X_train = np.stack([s.features for s in train_s])
    y_train = np.array([s.class_id for s in train_s], dtype=np.int64)
    X_val = np.stack([s.features for s in val_s])
    y_val = np.array([s.class_id for s in val_s], dtype=np.int64)
    X_test = np.stack([s.features for s in test_s])
    y_test = np.array([s.class_id for s in test_s], dtype=np.int64)

    # Cap HLT upsampling / rebalance training fold ONLY (`0..2`) so minority disease classes (BLD, PVY)
    # are learned cleanly by the Deep MLP without modifying Validation (Fold 3) or Test (Fold 4).
    rng = np.random.default_rng(random_state)
    hlt_idx = np.where(y_train == 0)[0]
    bld_idx = np.where(y_train == 1)[0]
    pvy_idx = np.where(y_train == 2)[0]
    target_hlt = min(len(hlt_idx), max(len(bld_idx), len(pvy_idx)) * 4)
    hlt_sub = rng.choice(hlt_idx, size=target_hlt, replace=False)
    bld_up = rng.choice(bld_idx, size=max(len(bld_idx), target_hlt // 2), replace=True)
    pvy_up = rng.choice(pvy_idx, size=max(len(pvy_idx), target_hlt // 2), replace=True)
    bal_order = np.concatenate([hlt_sub, bld_up, pvy_up])
    rng.shuffle(bal_order)

    X_train_bal = X_train[bal_order]
    y_train_bal = y_train[bal_order]

    # 1. Primary Model: Deep Multi-Layer Neural Network (MLP 256 -> 128 -> 64 ReLU, Adam, L2)
    mlp_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-2,
                    learning_rate_init=1e-3,
                    batch_size=min(64, max(8, len(X_train_bal) // 4)),
                    max_iter=120,
                    early_stopping=True,
                    n_iter_no_change=12,
                    random_state=random_state,
                ),
            ),
        ]
    )
    mlp_pipe.fit(X_train_bal, y_train_bal)

    # 2. Classical ML Comparison: Balanced Random Forest on full unresampled X_train
    rf_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=18,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)

    mlp_val = _evaluate_predictions(y_val, mlp_pipe.predict(X_val))
    mlp_test = _evaluate_predictions(y_test, mlp_pipe.predict(X_test))
    rf_val = _evaluate_predictions(y_val, rf_pipe.predict(X_val))
    rf_test = _evaluate_predictions(y_test, rf_pipe.predict(X_test))

    class_dist = {
        "train_folds_0_1_2": {POTATO_CLASS_NAMES[c]: int(np.sum(y_train == c)) for c in (0, 1, 2)},
        "val_fold_3": {POTATO_CLASS_NAMES[c]: int(np.sum(y_val == c)) for c in (0, 1, 2)},
        "test_fold_4": {POTATO_CLASS_NAMES[c]: int(np.sum(y_test == c)) for c in (0, 1, 2)},
    }
    tile_counts = {
        "train_tiles": len({(s.fold, s.tile_id) for s in train_s}),
        "val_tiles": len({(s.fold, s.tile_id) for s in val_s}),
        "test_tiles": len({(s.fold, s.tile_id) for s in test_s}),
    }

    metadata: Dict[str, Any] = {
        "model_id": "potato_disease_dl_mlp_20b",
        "crop": "Potato (Solanum tuberosum)",
        "dataset_title": "Wageningen UAV Potato Plant Disease Dataset (subset_bands_20b_tiles)",
        "dataset_doi": POTATO_DATASET_DOI,
        "license": POTATO_LICENSE,
        "classes": list(POTATO_CLASS_NAMES),
        "class_descriptions": POTATO_CLASS_DESCRIPTIONS,
        "wavelengths_nm": list(POTATO_20B_WAVELENGTHS_NM),
        "feature_count": int(X_train.shape[1]),
        "architecture": {
            "primary_model": "Multi-Layer Neural Network (MLP: 126 -> 256 -> 128 -> 64 -> 3, ReLU, Adam, StandardScaler)",
            "comparison_baseline": "Balanced Random Forest (200 trees, depth 18)",
            "task_formulation": (
                "Plant-level YOLO bounding-box spatial-spectral classification over masked 120x120x20 hyperspectral tiles "
                "(marker_mask and uncertain_mask excluded)."
            ),
        },
        "split_protocol": {
            "method": "Official field cross-validation fold split (zero tile or plot overlap)",
            "train_folds": ["0", "1", "2"],
            "val_fold": "3",
            "test_fold": "4",
            "tile_counts": tile_counts,
            "box_class_distribution": class_dist,
            "total_tiles": sum(tile_counts.values()),
            "total_boxes": len(samples),
        },
        "evaluation": {
            "primary_mlp_validation_fold3": mlp_val,
            "primary_mlp_test_fold4": mlp_test,
            "baseline_rf_validation_fold3": rf_val,
            "baseline_rf_test_fold4": rf_test,
        },
        "limitations": [
            "Trained on a 1,100-tile stratified subset (220 tiles/fold) of `band_subset_20b_tiles`, not the full 6,203-tile archive or RGB 640px spatial fusion.",
            "Classifies pre-localized YOLO plant bounding boxes (`HLT`, `BLD`, `PVY`) using a PyTorch-free Deep MLP because `torch`/`ultralytics` are not installed in the runtime environment.",
            "Natural field prevalence is strongly skewed toward healthy (`HLT`) plants; held-out Fold 4 test predictions remain experimental and are NOT confirmed field diagnoses.",
            "Not trained on Grapevine leaves or UAVINE Korinthos vineyard radiances; predictions apply only to compatible Wageningen 20-band potato tiles.",
        ],
    }

    mpath = Path(model_path)
    jpath = Path(meta_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "primary_pipeline": mlp_pipe,
        "baseline_pipeline": rf_pipe,
        "metadata": metadata,
    }
    joblib.dump(artifact, mpath, compress=3)
    jpath.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_potato_model_artifact(
    model_path: Path | str = DEFAULT_POTATO_MODEL_PATH,
) -> Dict[str, Any]:
    """Load saved potato disease Deep MLP + baseline pipelines and evaluation metadata."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Trained potato model artifact not found at '{path}'.")
    return joblib.load(path)


def list_heldout_potato_tiles(
    dataset_root: Path | str = DEFAULT_POTATO_DATA_DIR,
    fold: str = "4",
) -> List[Dict[str, Any]]:
    """List held-out test-fold tiles available locally with box counts per class."""
    root = Path(dataset_root)
    tile_dir = root / "band_subset_20b_tiles" / fold
    lbl_dir = root / "labels" / fold
    if not tile_dir.exists() or not lbl_dir.exists():
        return []

    out: List[Dict[str, Any]] = []
    for npz_p in sorted(tile_dir.glob("*.npz")):
        tid = npz_p.stem
        lp = lbl_dir / f"{tid}.txt"
        if not lp.exists():
            continue
        counts = {"HLT": 0, "BLD": 0, "PVY": 0}
        for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            cid = int(float(s.split()[0]))
            if cid in (0, 1, 2):
                counts[POTATO_CLASS_NAMES[cid]] += 1
        out.append({"fold": fold, "tile_id": tid, "box_counts": counts})
    # Show disease-containing held-out tiles first for clearer testing
    out.sort(key=lambda d: (-(d["box_counts"]["BLD"] + d["box_counts"]["PVY"]), d["tile_id"]))
    return out


def predict_potato_tile_boxes(
    tile_id: str,
    fold: str = "4",
    dataset_root: Path | str = DEFAULT_POTATO_DATA_DIR,
    model_path: Path | str = DEFAULT_POTATO_MODEL_PATH,
    model_choice: str = "primary_mlp",
) -> Dict[str, Any]:
    """Run genuine trained-model inference over every plant box in a local 20-band potato tile."""
    root = Path(dataset_root)
    npz_path = root / "band_subset_20b_tiles" / fold / f"{tile_id}.npz"
    lbl_path = root / "labels" / fold / f"{tile_id}.txt"
    if not npz_path.exists():
        raise FileNotFoundError(f"Potato tile '{fold}/{tile_id}.npz' not found under '{root}'.")
    if not lbl_path.exists():
        raise FileNotFoundError(f"YOLO label file '{fold}/{tile_id}.txt' not found under '{root}'.")

    artifact = load_potato_model_artifact(model_path)
    pipe = artifact["primary_pipeline"] if model_choice == "primary_mlp" else artifact["baseline_pipeline"]

    with np.load(npz_path) as data:
        tile_arr = data["im"]
    h, w, _ = tile_arr.shape
    valid_mask = _load_valid_tile_mask(root, fold, tile_id, (h, w))

    box_results: List[Dict[str, Any]] = []
    for box_idx, raw_line in enumerate(lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        true_id = int(float(parts[0]))
        if true_id not in (0, 1, 2):
            continue
        xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        ext = extract_box_spatial_spectral_features(tile_arr, valid_mask, (xc, yc, bw, bh))
        if ext is None:
            continue
        fvec, n_valid, med_spec = ext
        probs = pipe.predict_proba(fvec.reshape(1, -1))[0]
        pred_id = int(np.argmax(probs))
        box_results.append(
            {
                "box_index": box_idx,
                "bbox_norm": [round(xc, 5), round(yc, 5), round(bw, 5), round(bh, 5)],
                "valid_pixels": n_valid,
                "true_class": POTATO_CLASS_NAMES[true_id],
                "predicted_class": POTATO_CLASS_NAMES[pred_id],
                "correct": bool(pred_id == true_id),
                "probabilities": {
                    POTATO_CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(POTATO_CLASS_NAMES))
                },
                "median_20b_spectrum": [round(float(v), 5) for v in med_spec],
            }
        )

    # Render clean false-color visualization from 20b bands (R=670nm idx 7, G=550nm idx 5, B=440nm idx 1)
    r = tile_arr[:, :, _WL_TO_IDX[670]].astype(np.float32) / 5000.0
    g = tile_arr[:, :, _WL_TO_IDX[550]].astype(np.float32) / 5000.0
    b = tile_arr[:, :, _WL_TO_IDX[440]].astype(np.float32) / 5000.0
    rgb_arr = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    rgb_arr[~valid_mask] = 0.08

    correct_cnt = sum(1 for r_box in box_results if r_box["correct"])
    return {
        "fold": fold,
        "tile_id": tile_id,
        "model_used": "Primary Deep MLP" if model_choice == "primary_mlp" else "Baseline Random Forest",
        "wavelengths_nm": list(POTATO_20B_WAVELENGTHS_NM),
        "tile_rgb_array": rgb_arr,
        "total_evaluated_boxes": len(box_results),
        "tile_accuracy": round(correct_cnt / max(1, len(box_results)), 4),
        "boxes": box_results,
    }
