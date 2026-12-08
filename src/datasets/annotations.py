"""
Annotation Inspection and Standardized Parsing Utilities (TASK 6).

Provides tools to inspect real annotation CSV files without guessing unknown
schemas, and to parse verified annotation tables into standardized SampleRecord
objects while preserving biological grouping identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import pandas as pd

from src.datasets.base import SampleRecord
from src.datasets.label_schema import LabelGranularity


@dataclass
class AnnotationInspectionResult:
    """Read-only inspection summary of an annotation CSV file on disk."""

    file_path: str
    exists: bool
    row_count: int = 0
    columns: List[str] = field(default_factory=list)
    dtypes: Dict[str, str] = field(default_factory=dict)
    missing_value_counts: Dict[str, int] = field(default_factory=dict)
    sample_preview_rows: List[Dict[str, Any]] = field(default_factory=list)
    error_message: str = ""


def inspect_annotation_csv(
    csv_path: str | Path,
    sep: Optional[str] = None,
    preview_rows: int = 5,
) -> AnnotationInspectionResult:
    """Inspect an actual CSV/TSV annotation file without assuming column names."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        return AnnotationInspectionResult(
            file_path=str(path),
            exists=False,
            error_message=f"Annotation file not found: {path}",
        )

    try:
        # Infer delimiter cleanly if not specified
        if sep is None:
            df = pd.read_csv(path, sep=None, engine="python")
        else:
            df = pd.read_csv(path, sep=sep)
    except Exception as exc:
        return AnnotationInspectionResult(
            file_path=str(path),
            exists=True,
            error_message=f"Failed to parse annotation file '{path}': {exc}",
        )

    return AnnotationInspectionResult(
        file_path=str(path),
        exists=True,
        row_count=int(len(df)),
        columns=[str(c) for c in df.columns],
        dtypes={str(c): str(df[c].dtype) for c in df.columns},
        missing_value_counts={str(c): int(df[c].isna().sum()) for c in df.columns},
        sample_preview_rows=df.head(preview_rows).to_dict(orient="records"),
    )


def parse_annotations_dataframe(
    df: pd.DataFrame,
    column_mapping: Dict[str, str],
    default_granularity: LabelGranularity = LabelGranularity.LEAF_LEVEL,
    default_radiometric_status: str = "Unknown",
) -> List[SampleRecord]:
    """Convert a verified annotation DataFrame into SampleRecord objects.

    Requires an explicit `column_mapping` mapping canonical fields
    (`sample_id`, `label`, and optional `source_image_id`, `leaf_id`, `plant_id`,
    `genotype`, `treatment`, `acquisition_date`, `days_post_inoculation`,
    `file_path`, `spectral_range`) to actual verified DataFrame column names.
    Never guesses unmapped columns.
    """
    if "sample_id" not in column_mapping or "label" not in column_mapping:
        raise ValueError(
            "column_mapping must explicitly map both 'sample_id' and 'label' "
            "to verified annotation columns."
        )

    missing_cols = [
        src_col for src_col in column_mapping.values() if src_col not in df.columns
    ]
    if missing_cols:
        raise ValueError(
            f"Mapped annotation column(s) {missing_cols} not found in DataFrame columns {list(df.columns)}."
        )

    def _opt_str(row: pd.Series, field_key: str) -> Optional[str]:
        col = column_mapping.get(field_key)
        if col is None:
            return None
        val = row[col]
        if pd.isna(val):
            return None
        s = str(val).strip()
        return s if s != "" else None

    def _opt_float(row: pd.Series, field_key: str) -> Optional[float]:
        col = column_mapping.get(field_key)
        if col is None:
            return None
        val = row[col]
        if pd.isna(val):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    records: List[SampleRecord] = []
    mapped_cols = set(column_mapping.values())

    for idx, row in df.iterrows():
        sid_col = column_mapping["sample_id"]
        sid_raw = row[sid_col]
        sample_id = f"row_{idx}" if pd.isna(sid_raw) or str(sid_raw).strip() == "" else str(sid_raw).strip()

        label = _opt_str(row, "label")
        dpi = _opt_float(row, "days_post_inoculation")

        is_pre_symp: Optional[bool] = None
        if "is_pre_symptomatic" in column_mapping:
            raw_pre = row[column_mapping["is_pre_symptomatic"]]
            if not pd.isna(raw_pre):
                is_pre_symp = bool(raw_pre)

        extra_meta = {
            str(k): (None if pd.isna(row[k]) else row[k])
            for k in df.columns
            if k not in mapped_cols
        }

        records.append(
            SampleRecord(
                sample_id=sample_id,
                label=label,
                label_granularity=default_granularity,
                source_image_id=_opt_str(row, "source_image_id") or "",
                leaf_id=_opt_str(row, "leaf_id"),
                plant_id=_opt_str(row, "plant_id"),
                genotype=_opt_str(row, "genotype"),
                treatment=_opt_str(row, "treatment"),
                acquisition_date=_opt_str(row, "acquisition_date"),
                days_post_inoculation=dpi,
                is_pre_symptomatic=is_pre_symp,
                file_path=_opt_str(row, "file_path"),
                spectral_range=_opt_str(row, "spectral_range") or "",
                radiometric_status=_opt_str(row, "radiometric_status") or default_radiometric_status,
                metadata=extra_meta,
            )
        )

    return records
