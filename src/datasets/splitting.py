"""
Leakage-Resistant Dataset Splitting Utilities (TASK 6).

Provides group-aware, stratified, temporal, genotype-holdout, and spatial-image
splitting utilities so repeated observations of the same leaf, plant, or source
image never span training, validation, and test partitions.

SCIENTIFIC & DATA-LEAKAGE INVARIANTS:
    - Never split repeated observations of the same leaf across train/val/test.
    - Never split patches/ROIs from the same source image across train/val/test.
    - Never fit scalers, imputers, or PCA inside dataset splitting.
    - Fail explicitly if group or class counts cannot satisfy a requested split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from src.datasets.base import LabelledDataset, SampleRecord


class SplitStrategy(str, Enum):
    GROUP_STRATIFIED = "group_stratified"
    SPATIAL_IMAGE_GROUP = "spatial_image_group"
    TEMPORAL = "temporal"
    GENOTYPE_HOLDOUT = "genotype_holdout"


class SplitError(ValueError):
    """Raised when a leakage-resistant split cannot be satisfied."""


@dataclass
class SplitConfig:
    """Configuration for leakage-resistant train/validation/test partitioning."""

    strategy: SplitStrategy = SplitStrategy.GROUP_STRATIFIED
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42
    group_by: str = "biological_group_id"  # 'biological_group_id', 'leaf_id', 'plant_id', 'source_image_id'
    require_all_classes_in_all_splits: bool = False
    # Optional explicit holdout lists for TEMPORAL / GENOTYPE_HOLDOUT
    train_dates: Optional[Sequence[str]] = None
    val_dates: Optional[Sequence[str]] = None
    test_dates: Optional[Sequence[str]] = None
    train_genotypes: Optional[Sequence[str]] = None
    val_genotypes: Optional[Sequence[str]] = None
    test_genotypes: Optional[Sequence[str]] = None


@dataclass
class DatasetSplit:
    """Resulting train/validation/test partitions with leakage audit metadata."""

    strategy: SplitStrategy
    train_records: List[SampleRecord]
    val_records: List[SampleRecord]
    test_records: List[SampleRecord]
    train_groups: Set[str]
    val_groups: Set[str]
    test_groups: Set[str]
    class_distributions: Dict[str, Dict[str, int]]
    zero_biological_group_leakage: bool
    zero_image_overlap: bool
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "train_samples": len(self.train_records),
            "val_samples": len(self.val_records),
            "test_samples": len(self.test_records),
            "train_groups": len(self.train_groups),
            "val_groups": len(self.val_groups),
            "test_groups": len(self.test_groups),
            "class_distributions": self.class_distributions,
            "zero_biological_group_leakage": self.zero_biological_group_leakage,
            "zero_image_overlap": self.zero_image_overlap,
            "warnings": list(self.warnings),
        }


def _extract_group_id(rec: SampleRecord, group_by: str) -> str:
    if group_by == "biological_group_id":
        return rec.biological_group_id
    if group_by == "leaf_id":
        return f"leaf:{rec.leaf_id}" if rec.leaf_id else rec.biological_group_id
    if group_by == "plant_id":
        return f"plant:{rec.plant_id}" if rec.plant_id else rec.biological_group_id
    if group_by == "source_image_id":
        if rec.source_image_id and str(rec.source_image_id).strip():
            return f"image:{str(rec.source_image_id).strip()}"
        if rec.file_path and str(rec.file_path).strip():
            return f"file:{str(rec.file_path).strip()}"
        return f"sample:{rec.sample_id}"
    if group_by == "spatial_block":
        blk = rec.metadata.get("spatial_block")
        if blk is not None and str(blk).strip() != "":
            return f"block:{str(blk).strip()}"
        return _extract_group_id(rec, "source_image_id")
    raise SplitError(f"Unsupported group_by field '{group_by}'.")


def _class_dist(records: Sequence[SampleRecord]) -> Dict[str, int]:
    dist: Dict[str, int] = {}
    for r in records:
        lbl = str(r.label) if r.label is not None else "<MISSING>"
        dist[lbl] = dist.get(lbl, 0) + 1
    return dist


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    if any(r < 0.0 for r in (train_ratio, val_ratio, test_ratio)):
        raise SplitError("Split ratios must be non-negative.")
    if train_ratio <= 0.0 or test_ratio <= 0.0:
        raise SplitError("train_ratio and test_ratio must be strictly positive.")
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-4):
        raise SplitError(
            f"train_ratio + val_ratio + test_ratio must equal 1.0 (got {total:.4f})."
        )


def _assign_groups_stratified(
    group_to_indices: Dict[str, List[int]],
    records: Sequence[SampleRecord],
    ratios: Tuple[float, float, float],
    random_state: int,
    require_all_classes: bool,
) -> Tuple[List[str], List[str], List[str]]:
    """Assign groups to (train, val, test) greedily preserving class balance."""
    rng = np.random.default_rng(random_state)
    all_groups = list(group_to_indices.keys())
    rng.shuffle(all_groups)

    active_splits = [0, 2] if ratios[1] == 0.0 else [0, 1, 2]
    n_needed = len(active_splits)
    if len(all_groups) < n_needed:
        raise SplitError(
            f"Cannot partition into {n_needed} splits: only {len(all_groups)} distinct group(s) exist."
        )

    total_samples = len(records)
    target_counts = {
        0: ratios[0] * total_samples,
        1: ratios[1] * total_samples,
        2: ratios[2] * total_samples,
    }

    # Global class totals
    global_class_counts = _class_dist(records)
    all_classes = sorted(global_class_counts.keys())

    # Sort groups by rarest-class priority and largest group size so minority classes distribute well
    def _group_sort_key(gid: str) -> Tuple[int, int]:
        idxs = group_to_indices[gid]
        min_cls_freq = min(global_class_counts[str(records[i].label)] for i in idxs)
        return (min_cls_freq, -len(idxs))

    ordered_groups = sorted(all_groups, key=_group_sort_key)

    split_groups: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    split_sample_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    split_class_counts: Dict[int, Dict[str, int]] = {
        0: {c: 0 for c in all_classes},
        1: {c: 0 for c in all_classes},
        2: {c: 0 for c in all_classes},
    }

    for gid in ordered_groups:
        idxs = group_to_indices[gid]
        g_size = len(idxs)
        g_classes = _class_dist([records[i] for i in idxs])

        best_split = active_splits[0]
        best_score = float("inf")

        for s_idx in active_splits:
            # Prefer splits that are still missing classes present in this group
            missing_bonus = 0.0
            class_balance_err = 0.0
            for c in all_classes:
                expected_c = global_class_counts[c] * ratios[s_idx]
                new_c = split_class_counts[s_idx][c] + g_classes.get(c, 0)
                if split_class_counts[s_idx][c] == 0 and g_classes.get(c, 0) > 0:
                    missing_bonus -= 1000.0
                if expected_c > 0:
                    class_balance_err += ((new_c - expected_c) ** 2) / expected_c

            size_err = ((split_sample_counts[s_idx] + g_size - target_counts[s_idx]) ** 2) / max(1.0, target_counts[s_idx])
            score = missing_bonus + class_balance_err + size_err
            if score < best_score:
                best_score = score
                best_split = s_idx

        split_groups[best_split].append(gid)
        split_sample_counts[best_split] += g_size
        for c, cnt in g_classes.items():
            split_class_counts[best_split][c] += cnt

    # Ensure every active split got at least 1 group
    for s_idx in active_splits:
        if len(split_groups[s_idx]) == 0:
            raise SplitError(
                "Could not populate all requested partitions without violating group integrity."
            )

    if require_all_classes:
        for s_idx in active_splits:
            missing_cls = [c for c in all_classes if split_class_counts[s_idx][c] == 0]
            if missing_cls:
                raise SplitError(
                    f"Group-constrained split could not place class(es) {missing_cls} in all partitions "
                    "(insufficient independent groups for those classes)."
                )

    return split_groups[0], split_groups[1], split_groups[2]


def split_dataset(
    dataset: LabelledDataset,
    config: Optional[SplitConfig] = None,
) -> DatasetSplit:
    """Create leakage-resistant train, validation, and test splits."""
    cfg = config or SplitConfig()
    records = dataset.records
    if len(records) == 0:
        raise SplitError("Cannot split an empty dataset.")

    unlabelled = [r.sample_id for r in records if r.label is None or str(r.label).strip() == ""]
    if unlabelled:
        raise SplitError(
            f"Cannot split dataset with missing labels ({len(unlabelled)} unlabelled record(s))."
        )

    warnings: List[str] = []

    if cfg.strategy in (SplitStrategy.GROUP_STRATIFIED, SplitStrategy.SPATIAL_IMAGE_GROUP):
        _validate_ratios(cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)
        eff_group_by = "source_image_id" if cfg.strategy == SplitStrategy.SPATIAL_IMAGE_GROUP else cfg.group_by
        group_to_indices: Dict[str, List[int]] = {}
        for i, rec in enumerate(records):
            gid = _extract_group_id(rec, eff_group_by)
            group_to_indices.setdefault(gid, []).append(i)

        tr_g, va_g, te_g = _assign_groups_stratified(
            group_to_indices=group_to_indices,
            records=records,
            ratios=(cfg.train_ratio, cfg.val_ratio, cfg.test_ratio),
            random_state=cfg.random_state,
            require_all_classes=cfg.require_all_classes_in_all_splits,
        )
        tr_set, va_set, te_set = set(tr_g), set(va_g), set(te_g)
        train_recs = [records[i] for gid in tr_g for i in group_to_indices[gid]]
        val_recs = [records[i] for gid in va_g for i in group_to_indices[gid]]
        test_recs = [records[i] for gid in te_g for i in group_to_indices[gid]]

    elif cfg.strategy == SplitStrategy.TEMPORAL:
        missing_dates = [r.sample_id for r in records if not r.acquisition_date]
        if missing_dates:
            raise SplitError(
                f"Temporal split requires acquisition_date on all records ({len(missing_dates)} missing)."
            )

        if cfg.train_dates is not None and cfg.test_dates is not None:
            tr_d = set(cfg.train_dates)
            va_d = set(cfg.val_dates or [])
            te_d = set(cfg.test_dates)
            if (tr_d & va_d) or (tr_d & te_d) or (va_d & te_d):
                raise SplitError("Explicit train_dates, val_dates, and test_dates must be disjoint.")
        else:
            _validate_ratios(cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)
            unique_dates = sorted({str(r.acquisition_date) for r in records})
            n_dates = len(unique_dates)
            needed = 2 if cfg.val_ratio == 0.0 else 3
            if n_dates < needed:
                raise SplitError(
                    f"Temporal split requires at least {needed} distinct acquisition dates (found {n_dates})."
                )
            n_tr = max(1, int(round(cfg.train_ratio * n_dates)))
            n_te = max(1, int(round(cfg.test_ratio * n_dates)))
            if cfg.val_ratio > 0.0:
                n_va = max(1, n_dates - n_tr - n_te)
                while n_tr + n_va + n_te > n_dates:
                    if n_tr > 1:
                        n_tr -= 1
                    elif n_va > 1:
                        n_va -= 1
                    else:
                        n_te -= 1
            else:
                n_va = 0
                n_tr = n_dates - n_te
            tr_d = set(unique_dates[:n_tr])
            va_d = set(unique_dates[n_tr:n_tr + n_va])
            te_d = set(unique_dates[n_tr + n_va:])

        train_recs = [r for r in records if str(r.acquisition_date) in tr_d]
        val_recs = [r for r in records if str(r.acquisition_date) in va_d]
        test_recs = [r for r in records if str(r.acquisition_date) in te_d]

    elif cfg.strategy == SplitStrategy.GENOTYPE_HOLDOUT:
        missing_geno = [r.sample_id for r in records if not r.genotype]
        if missing_geno:
            raise SplitError(
                f"Genotype holdout requires genotype metadata on all records ({len(missing_geno)} missing)."
            )
        unique_genos = sorted({str(r.genotype) for r in records})
        if cfg.train_genotypes is not None and cfg.test_genotypes is not None:
            tr_ge = set(cfg.train_genotypes)
            va_ge = set(cfg.val_genotypes or [])
            te_ge = set(cfg.test_genotypes)
            if (tr_ge & va_ge) or (tr_ge & te_ge) or (va_ge & te_ge):
                raise SplitError("Genotype holdout sets must be disjoint.")
        else:
            needed = 2 if cfg.val_ratio == 0.0 else 3
            if len(unique_genos) < needed:
                raise SplitError(
                    f"Genotype holdout for {needed} splits requires at least {needed} genotypes "
                    f"(found {len(unique_genos)}: {unique_genos})."
                )
            rng = np.random.default_rng(cfg.random_state)
            perm_g = list(unique_genos)
            rng.shuffle(perm_g)
            if cfg.val_ratio == 0.0:
                tr_ge = set(perm_g[:-1])
                va_ge = set()
                te_ge = {perm_g[-1]}
            else:
                tr_ge = set(perm_g[:-2])
                va_ge = {perm_g[-2]}
                te_ge = {perm_g[-1]}

        train_recs = [r for r in records if str(r.genotype) in tr_ge]
        val_recs = [r for r in records if str(r.genotype) in va_ge]
        test_recs = [r for r in records if str(r.genotype) in te_ge]

    else:
        raise SplitError(f"Unsupported SplitStrategy '{cfg.strategy}'.")

    # Audit biological group overlap & source image overlap
    tr_bio = {r.biological_group_id for r in train_recs}
    va_bio = {r.biological_group_id for r in val_recs}
    te_bio = {r.biological_group_id for r in test_recs}
    bio_overlap = (tr_bio & va_bio) | (tr_bio & te_bio) | (va_bio & te_bio)
    zero_bio_leakage = len(bio_overlap) == 0

    if not zero_bio_leakage:
        warnings.append(
            f"{len(bio_overlap)} biological group(s) span multiple temporal partitions (expected in pure temporal splits; "
            "combine with group filtering if strict biological independence is required)."
        )

    tr_img = {r.source_image_id for r in train_recs if r.source_image_id}
    va_img = {r.source_image_id for r in val_recs if r.source_image_id}
    te_img = {r.source_image_id for r in test_recs if r.source_image_id}
    zero_img_overlap = len((tr_img & va_img) | (tr_img & te_img) | (va_img & te_img)) == 0

    class_dists = {
        "train": _class_dist(train_recs),
        "val": _class_dist(val_recs),
        "test": _class_dist(test_recs),
    }

    return DatasetSplit(
        strategy=cfg.strategy,
        train_records=train_recs,
        val_records=val_recs,
        test_records=test_recs,
        train_groups=tr_bio,
        val_groups=va_bio,
        test_groups=te_bio,
        class_distributions=class_dists,
        zero_biological_group_leakage=zero_bio_leakage,
        zero_image_overlap=zero_img_overlap,
        warnings=warnings,
    )
