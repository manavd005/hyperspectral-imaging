"""
Dataset Integrity, Annotation Consistency, and Quality Audit (TASK 6).

Validates a LabelledDataset across file integrity, spectral metadata,
annotations, biological grouping, duplicates, repeated observations, and
class balance without silently discarding or altering records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.datasets.base import LabelledDataset, SampleRecord


class DatasetIssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class DatasetValidationIssue:
    """Single finding from dataset quality audit."""

    code: str
    severity: DatasetIssueSeverity
    message: str
    affected_ids: List[str] = field(default_factory=list)


@dataclass
class DatasetValidationReport:
    """Comprehensive quality audit report for a LabelledDataset."""

    dataset_id: str
    n_records: int
    is_valid: bool
    class_distribution: Dict[str, int]
    imbalance_ratio: Optional[float]
    unique_biological_groups: int
    repeated_observation_groups: Dict[str, int]
    missing_label_count: int
    invalid_label_count: int
    duplicate_sample_ids: List[str]
    duplicate_observations: List[str]
    missing_wavelength_ids: List[str]
    invalid_spectral_dim_ids: List[str]
    unreadable_file_ids: List[str]
    missing_acquisition_date_ids: List[str]
    inconsistent_metadata_messages: List[str]
    issues: List[DatasetValidationIssue] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "n_records": self.n_records,
            "is_valid": self.is_valid,
            "class_distribution": dict(self.class_distribution),
            "imbalance_ratio": round(self.imbalance_ratio, 2) if self.imbalance_ratio is not None else None,
            "unique_biological_groups": self.unique_biological_groups,
            "repeated_observation_group_count": len(self.repeated_observation_groups),
            "missing_label_count": self.missing_label_count,
            "invalid_label_count": self.invalid_label_count,
            "duplicate_sample_count": len(self.duplicate_sample_ids),
            "duplicate_observation_count": len(self.duplicate_observations),
            "missing_wavelength_count": len(self.missing_wavelength_ids),
            "invalid_spectral_dim_count": len(self.invalid_spectral_dim_ids),
            "unreadable_file_count": len(self.unreadable_file_ids),
            "missing_acquisition_date_count": len(self.missing_acquisition_date_ids),
            "inconsistent_metadata_count": len(self.inconsistent_metadata_messages),
            "error_count": sum(1 for i in self.issues if i.severity == DatasetIssueSeverity.ERROR),
            "warning_count": sum(1 for i in self.issues if i.severity == DatasetIssueSeverity.WARNING),
        }


def validate_dataset(
    dataset: LabelledDataset,
    check_files_on_disk: bool = True,
    imbalance_warning_ratio: float = 3.0,
    require_acquisition_dates: bool = True,
    require_wavelengths: bool = True,
) -> DatasetValidationReport:
    """Run all scientific, spectral, annotation, and grouping audits on a LabelledDataset."""
    records = dataset.records
    schema = dataset.label_schema
    issues: List[DatasetValidationIssue] = []

    if len(records) == 0:
        issues.append(
            DatasetValidationIssue(
                code="EMPTY_DATASET",
                severity=DatasetIssueSeverity.ERROR,
                message="Dataset contains 0 records.",
            )
        )
        return DatasetValidationReport(
            dataset_id=dataset.provenance.dataset_id,
            n_records=0,
            is_valid=False,
            class_distribution={},
            imbalance_ratio=None,
            unique_biological_groups=0,
            repeated_observation_groups={},
            missing_label_count=0,
            invalid_label_count=0,
            duplicate_sample_ids=[],
            duplicate_observations=[],
            missing_wavelength_ids=[],
            invalid_spectral_dim_ids=[],
            unreadable_file_ids=[],
            missing_acquisition_date_ids=[],
            inconsistent_metadata_messages=[],
            issues=issues,
        )

    seen_sample_ids: Dict[str, int] = {}
    duplicate_sample_ids: List[str] = []
    seen_obs_keys: Dict[Tuple[str, str, str], str] = {}
    duplicate_observations: List[str] = []

    missing_label_ids: List[str] = []
    invalid_label_ids: List[str] = []
    missing_wl_ids: List[str] = []
    invalid_dim_ids: List[str] = []
    unreadable_file_ids: List[str] = []
    missing_date_ids: List[str] = []

    group_obs_counts: Dict[str, int] = {}
    leaf_genotypes: Dict[str, set] = {}
    plant_genotypes: Dict[str, set] = {}
    leaf_treatments: Dict[str, set] = {}
    class_counts: Dict[str, int] = {}

    for rec in records:
        sid = rec.sample_id
        seen_sample_ids[sid] = seen_sample_ids.get(sid, 0) + 1
        if seen_sample_ids[sid] > 1:
            duplicate_sample_ids.append(sid)

        # Repeated observation tracking
        bio_gid = rec.biological_group_id
        group_obs_counts[bio_gid] = group_obs_counts.get(bio_gid, 0) + 1

        # Duplicate observation detection: same bio group + same date + same spectral range (+ patch bounds if localized)
        if rec.acquisition_date:
            obs_key = (
                bio_gid,
                str(rec.acquisition_date).strip(),
                rec.spectral_range.strip(),
                str(rec.spatial_patch_bounds) if rec.spatial_patch_bounds is not None else "",
            )
            if obs_key in seen_obs_keys:
                duplicate_observations.append(f"{sid} (matches {seen_obs_keys[obs_key]})")
            else:
                seen_obs_keys[obs_key] = sid

        # Label validation
        if rec.label is None or str(rec.label).strip() == "":
            missing_label_ids.append(sid)
        else:
            ok, _ = schema.validate_label(rec.label)
            clean_lbl = str(rec.label).strip()
            if not ok:
                invalid_label_ids.append(sid)
            else:
                class_counts[clean_lbl] = class_counts.get(clean_lbl, 0) + 1

        # File readability check
        if check_files_on_disk and rec.file_path:
            fpath = Path(rec.file_path)
            if not fpath.exists() or not fpath.is_file() or fpath.stat().st_size == 0:
                unreadable_file_ids.append(sid)

        # Spectral dimension & wavelength checks
        n_bands = rec.cube.bands if rec.cube is not None else rec.num_bands
        wls = rec.cube.wavelengths if rec.cube is not None else rec.wavelengths_nm

        if n_bands is not None and n_bands <= 0:
            invalid_dim_ids.append(sid)
        if wls is None or len(wls) == 0:
            if require_wavelengths:
                missing_wl_ids.append(sid)
        else:
            wl_arr = np.asarray(wls, dtype=np.float64)
            if n_bands is not None and len(wl_arr) != n_bands:
                invalid_dim_ids.append(sid)
            elif not np.all(np.isfinite(wl_arr)) or np.any(wl_arr <= 0):
                invalid_dim_ids.append(sid)

        # Acquisition date check
        if require_acquisition_dates and (rec.acquisition_date is None or str(rec.acquisition_date).strip() == ""):
            missing_date_ids.append(sid)

        # Consistency of genotype/treatment per biological identifier
        if rec.leaf_id and rec.genotype:
            leaf_genotypes.setdefault(rec.leaf_id, set()).add(rec.genotype)
        if rec.plant_id and rec.genotype:
            plant_genotypes.setdefault(rec.plant_id, set()).add(rec.genotype)
        if rec.leaf_id and rec.treatment:
            leaf_treatments.setdefault(rec.leaf_id, set()).add(rec.treatment)

    inconsistent_msgs: List[str] = []
    for lid, gset in leaf_genotypes.items():
        if len(gset) > 1:
            inconsistent_msgs.append(f"leaf_id '{lid}' has conflicting genotypes: {sorted(gset)}.")
    for pid, gset in plant_genotypes.items():
        if len(gset) > 1:
            inconsistent_msgs.append(f"plant_id '{pid}' has conflicting genotypes: {sorted(gset)}.")
    for lid, tset in leaf_treatments.items():
        if len(tset) > 1:
            inconsistent_msgs.append(f"leaf_id '{lid}' has conflicting treatments: {sorted(tset)}.")

    # Assemble structured issues
    if unreadable_file_ids:
        issues.append(
            DatasetValidationIssue(
                code="CORRUPT_OR_MISSING_FILES",
                severity=DatasetIssueSeverity.ERROR,
                message=f"{len(unreadable_file_ids)} sample(s) reference missing, empty, or unreadable files.",
                affected_ids=unreadable_file_ids,
            )
        )
    if invalid_dim_ids:
        issues.append(
            DatasetValidationIssue(
                code="INVALID_SPECTRAL_DIMENSIONS",
                severity=DatasetIssueSeverity.ERROR,
                message=f"{len(invalid_dim_ids)} sample(s) have invalid band counts or non-finite/mismatched wavelengths.",
                affected_ids=invalid_dim_ids,
            )
        )
    if missing_wl_ids:
        issues.append(
            DatasetValidationIssue(
                code="MISSING_WAVELENGTHS",
                severity=DatasetIssueSeverity.ERROR,
                message=f"{len(missing_wl_ids)} sample(s) lack calibrated wavelength metadata.",
                affected_ids=missing_wl_ids,
            )
        )
    if missing_label_ids:
        issues.append(
            DatasetValidationIssue(
                code="MISSING_ANNOTATIONS",
                severity=DatasetIssueSeverity.ERROR,
                message=f"{len(missing_label_ids)} sample(s) are missing ground-truth labels.",
                affected_ids=missing_label_ids,
            )
        )
    if invalid_label_ids:
        issues.append(
            DatasetValidationIssue(
                code="INVALID_LABELS",
                severity=DatasetIssueSeverity.ERROR,
                message=f"{len(invalid_label_ids)} sample(s) have labels outside allowed classes {schema.allowed_classes}.",
                affected_ids=invalid_label_ids,
            )
        )
    if duplicate_sample_ids:
        issues.append(
            DatasetValidationIssue(
                code="DUPLICATE_SAMPLE_IDS",
                severity=DatasetIssueSeverity.ERROR,
                message=f"Duplicate sample_id entries detected: {sorted(set(duplicate_sample_ids))}.",
                affected_ids=sorted(set(duplicate_sample_ids)),
            )
        )
    if duplicate_observations:
        issues.append(
            DatasetValidationIssue(
                code="DUPLICATE_OBSERVATIONS",
                severity=DatasetIssueSeverity.WARNING,
                message=f"{len(duplicate_observations)} potential duplicate (group, date, range) observation(s) detected.",
                affected_ids=duplicate_observations,
            )
        )
    if missing_date_ids:
        issues.append(
            DatasetValidationIssue(
                code="MISSING_ACQUISITION_DATES",
                severity=DatasetIssueSeverity.WARNING,
                message=f"{len(missing_date_ids)} sample(s) are missing acquisition dates.",
                affected_ids=missing_date_ids,
            )
        )
    if inconsistent_msgs:
        issues.append(
            DatasetValidationIssue(
                code="INCONSISTENT_METADATA",
                severity=DatasetIssueSeverity.ERROR,
                message="; ".join(inconsistent_msgs),
            )
        )

    repeated_groups = {gid: cnt for gid, cnt in group_obs_counts.items() if cnt > 1}
    if repeated_groups:
        issues.append(
            DatasetValidationIssue(
                code="REPEATED_OBSERVATIONS_PRESENT",
                severity=DatasetIssueSeverity.INFO,
                message=(
                    f"{len(repeated_groups)} biological group(s) have repeated observations across dates/acquisitions. "
                    "Group-aware splitting is required to prevent data leakage."
                ),
                affected_ids=sorted(repeated_groups.keys())[:25],
            )
        )

    imbalance_ratio: Optional[float] = None
    if len(class_counts) >= 2:
        max_c = max(class_counts.values())
        min_c = min(class_counts.values())
        imbalance_ratio = (max_c / min_c) if min_c > 0 else float("inf")
        if imbalance_ratio >= imbalance_warning_ratio:
            issues.append(
                DatasetValidationIssue(
                    code="CLASS_IMBALANCE",
                    severity=DatasetIssueSeverity.WARNING,
                    message=(
                        f"Class imbalance detected (ratio {imbalance_ratio:.2f}:1 across {class_counts}). "
                        "Use stratified group splits and balanced metrics."
                    ),
                )
            )
    elif len(class_counts) == 1:
        issues.append(
            DatasetValidationIssue(
                code="SINGLE_CLASS_ONLY",
                severity=DatasetIssueSeverity.WARNING,
                message=f"Only one valid class present: {class_counts}. Supervised classification requires >= 2 classes.",
            )
        )

    has_errors = any(i.severity == DatasetIssueSeverity.ERROR for i in issues)
    return DatasetValidationReport(
        dataset_id=dataset.provenance.dataset_id,
        n_records=len(records),
        is_valid=not has_errors,
        class_distribution=class_counts,
        imbalance_ratio=imbalance_ratio,
        unique_biological_groups=len(group_obs_counts),
        repeated_observation_groups=repeated_groups,
        missing_label_count=len(missing_label_ids),
        invalid_label_count=len(invalid_label_ids),
        duplicate_sample_ids=sorted(set(duplicate_sample_ids)),
        duplicate_observations=duplicate_observations,
        missing_wavelength_ids=missing_wl_ids,
        invalid_spectral_dim_ids=invalid_dim_ids,
        unreadable_file_ids=unreadable_file_ids,
        missing_acquisition_date_ids=missing_date_ids,
        inconsistent_metadata_messages=inconsistent_msgs,
        issues=issues,
    )
