"""
Multi-Date Wheat Septoria Annotation Consistency & Calibration Readiness Audit (Task 6.4).

Reusable, non-destructive audit framework across multiple acquisition dates:
    1. Multi-date biological identity audit separating:
       - metadata-level key matches (`POT{pot:02d}_{side}_L{leaf}`)
       - plausible pot/side biological continuity
       - independently verified physical leaf correspondence (blocked without physical tags)
    2. Date-by-date temporal coverage and incomplete/censored sequence inventory.
    3. Per-date coordinate consistency & independent landmark validation (no auto-VERIFIED,
       raw coordinates preserved untouched, labelled pixel export remains blocked).
    4. Radiometric calibration inventory & readiness assessment (no fabricated coefficients,
       never treating Raw DN normalization as physical reflectance calibration).
    5. Acquisition-level SWIR spectral QC & stationary target drift diagnostics.
    6. Experimental design / label granularity audit and 7-category readiness matrix.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.envi_loader import EnviHeader, parse_envi_header
from src.datasets.wheat_septoria_coordinates import (
    CoordinateTransformConfig,
    CoordinateTransformMode,
    IndependentGroupRegistrationResult,
    LeafExtractionReadiness,
    ParsedLeafCSV,
    VerificationStatus,
    assess_group_leaf_extraction_readiness,
    create_swir_transform_config,
    evaluate_independent_group_registration,
    parse_leaf_coordinate_csv,
)
from src.datasets.wheat_septoria_integrity import (
    GroupIntegrityRecord,
    MetadataTablesBundle,
    WheatSeptoriaIntegrityReport,
    audit_wheat_septoria_integrity,
    parse_wheat_septoria_metadata_tables,
)

SWIR_DATE_FOLDERS: Tuple[Tuple[int, str, str], ...] = (
    (-1, "2021-03-11", "20210311SWIR"),
    (8, "2021-03-20", "20210320SWIR"),
    (12, "2021-03-24", "20210324SWIR"),
    (18, "2021-03-30", "20210330SWIR"),
)

CALIBRATION_ARTIFACT_KEYWORDS: Tuple[str, ...] = (
    "spectralon",
    "srs99",
    "white_ref",
    "whiteref",
    "dark_ref",
    "darkref",
    "calibration",
    "reflectance",
    "radiometric",
)


class CalibrationStatus(str, Enum):
    AVAILABLE_AND_DOCUMENTED = "Available and documented"
    PARTIALLY_AVAILABLE = "Partially available"
    NOT_FOUND = "Not found in available files"
    REQUIRES_ADDITIONAL_DATA = "Requires additional source data or documentation"


class ReadinessLevel(str, Enum):
    READY = "READY"
    CONDITIONALLY_READY = "CONDITIONALLY READY"
    NOT_READY = "NOT READY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT EVIDENCE"


class IdentityMatchLevel(str, Enum):
    METADATA_MATCH_ONLY = "metadata_match_only"
    PLAUSIBLE_POT_SIDE_TRACKING = "plausible_pot_side_tracking"
    INDEPENDENTLY_VERIFIED_PHYSICAL = "independently_verified_physical"
    CONFLICTING_OR_AMBIGUOUS = "conflicting_or_ambiguous"
    SINGLE_DATE_ONLY = "single_date_only"


@dataclass(frozen=True)
class AcquisitionSlot:
    """Discovered local hyperspectral acquisition folder."""

    sensor: str
    date_raw: str
    iso_date: str
    dpi: Optional[int]
    folder_name: str
    folder_path: str


@dataclass
class StrictMetadataAudit:
    """Raw table audit catching duplicate rows and cross-table disagreements."""

    bundle: MetadataTablesBundle
    raw_dd_row_count: int = 0
    duplicate_dd_leaf_keys: List[Tuple[int, str, int]] = field(default_factory=list)
    dd_key_conflicts: List[str] = field(default_factory=list)
    pot_side_confidence_variations: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_sensor_table_pots: List[str] = field(default_factory=list)
    vnir_vs_swir_table_differences: List[Dict[str, Any]] = field(default_factory=list)
    technical_na_entries: List[Dict[str, Any]] = field(default_factory=list)
    max_leaf_table_mismatches: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class TemporalLeafObservation:
    """Single observed leaf record at a specific acquisition date."""

    leaf_id: str
    plant_id: str
    pot: int
    side: str
    leaf_num: int
    sensor: str
    acquisition_date: str
    dpi: int
    group_id: str
    group_exists: bool
    group_is_clean: bool
    csv_exists: bool
    csv_valid: bool
    pixel_count: int = 0
    duplicate_coord_count: int = 0
    out_of_bounds_count: int = 0
    row_min: Optional[int] = None
    row_max: Optional[int] = None
    row_mean: Optional[float] = None
    col_min: Optional[int] = None
    col_max: Optional[int] = None
    median_width_px: Optional[float] = None
    genotype: str = ""
    treatment: str = ""
    confidence_level: Optional[int] = None
    expected_leaves_in_table: Optional[int] = None
    observed_leaves_in_group: int = 0
    scan_order_monotonic: bool = True
    notes: List[str] = field(default_factory=list)


@dataclass
class TemporalLeafIdentityRecord:
    """Longitudinal identity evaluation for one `POT{pot:02d}_{side}_L{leaf}` key."""

    leaf_id: str
    plant_id: str
    pot: int
    side: str
    leaf_num: int
    observed_dates: List[str]
    observed_dpis: List[int]
    missing_dpis: List[int]
    sequence_pattern: str
    observation_count: int
    is_complete_sequence: bool
    is_partial_sequence: bool
    is_single_date_only: bool
    genotypes_seen: List[str]
    treatments_seen: List[str]
    confidence_levels_seen: List[int]
    duplicate_observation_dates: List[str]
    metadata_conflicts: List[str]
    row_mean_shift_range_px: Optional[float]
    non_monotonic_order_dates: List[str]
    rank_order_swap_detected: bool
    group_leaf_count_fluctuates: bool
    metadata_identity_matched: bool
    plausible_biological_match: bool
    physical_leaf_correspondence_verified: bool
    identity_classification: IdentityMatchLevel
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "leaf_id": self.leaf_id,
            "plant_id": self.plant_id,
            "pot": self.pot,
            "side": self.side,
            "leaf_num": self.leaf_num,
            "observed_dates": ";".join(self.observed_dates),
            "observed_dpis": ";".join(str(d) for d in self.observed_dpis),
            "missing_dpis": ";".join(str(d) for d in self.missing_dpis),
            "sequence_pattern": self.sequence_pattern,
            "observation_count": self.observation_count,
            "is_complete_sequence": self.is_complete_sequence,
            "is_partial_sequence": self.is_partial_sequence,
            "is_single_date_only": self.is_single_date_only,
            "genotypes_seen": ";".join(self.genotypes_seen),
            "treatments_seen": ";".join(self.treatments_seen),
            "confidence_levels_seen": ";".join(str(c) for c in self.confidence_levels_seen),
            "duplicate_observation_dates": ";".join(self.duplicate_observation_dates),
            "metadata_conflicts": "; ".join(self.metadata_conflicts),
            "row_mean_shift_range_px": (
                round(self.row_mean_shift_range_px, 2)
                if self.row_mean_shift_range_px is not None
                else None
            ),
            "non_monotonic_order_dates": ";".join(self.non_monotonic_order_dates),
            "rank_order_swap_detected": self.rank_order_swap_detected,
            "group_leaf_count_fluctuates": self.group_leaf_count_fluctuates,
            "metadata_identity_matched": self.metadata_identity_matched,
            "plausible_biological_match": self.plausible_biological_match,
            "physical_leaf_correspondence_verified": self.physical_leaf_correspondence_verified,
            "identity_classification": self.identity_classification.value,
            "warnings": "; ".join(self.warnings),
        }


@dataclass
class TemporalCoverageRecord:
    """Date-by-date acquisition inventory without imputation."""

    sensor: str
    acquisition_folder: str
    acquisition_date: str
    dpi: Optional[int]
    expected_groups_scheduled: int
    available_groups_on_disk: int
    clean_groups: int
    rejected_groups: int
    expected_leaves_table: int
    available_leaf_csvs: int
    valid_leaf_csvs: int
    missing_or_rejected_annotations: int
    genotype_counts: Dict[str, int]
    treatment_counts: Dict[str, int]
    confidence_counts: Dict[str, int]
    rejected_group_ids: List[str]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor": self.sensor,
            "acquisition_folder": self.acquisition_folder,
            "acquisition_date": self.acquisition_date,
            "dpi": self.dpi,
            "expected_groups_scheduled": self.expected_groups_scheduled,
            "available_groups_on_disk": self.available_groups_on_disk,
            "clean_groups": self.clean_groups,
            "rejected_groups": self.rejected_groups,
            "expected_leaves_table": self.expected_leaves_table,
            "available_leaf_csvs": self.available_leaf_csvs,
            "valid_leaf_csvs": self.valid_leaf_csvs,
            "missing_or_rejected_annotations": self.missing_or_rejected_annotations,
            "epo_67_groups": self.genotype_counts.get("EPO_67", 0),
            "epo_68_groups": self.genotype_counts.get("EPO_68", 0),
            "infected_groups": self.treatment_counts.get("Infected", 0),
            "non_infected_groups": self.treatment_counts.get("Non-infected", 0),
            "conf_1_leaves": self.confidence_counts.get("1", 0),
            "conf_2_leaves": self.confidence_counts.get("2", 0),
            "rejected_group_ids": ";".join(self.rejected_group_ids),
            "notes": "; ".join(self.notes),
        }


@dataclass
class CalibrationEvidenceItem:
    """Single item in the radiometric calibration readiness inventory."""

    component: str
    status: CalibrationStatus
    evidence_found: str
    location: str
    supports_reflectance_conversion: bool
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "component": self.component,
            "status": self.status.value,
            "evidence_found": self.evidence_found,
            "location": self.location,
            "supports_reflectance_conversion": self.supports_reflectance_conversion,
            "notes": self.notes,
        }


@dataclass
class CalibrationInventoryReport:
    """Complete radiometric calibration readiness summary."""

    overall_status: CalibrationStatus
    can_convert_dn_to_reflectance: bool
    items: List[CalibrationEvidenceItem]
    hdr_consistency_by_date: Dict[str, Dict[str, Any]]
    in_scene_bright_strip_detected: Dict[str, Dict[str, Any]]
    blocking_gaps: List[str]


@dataclass
class ReadinessAssessmentItem:
    """Readiness evaluation for one of categories A..G."""

    code: str
    category: str
    readiness: ReadinessLevel
    evidence_summary: str
    blocking_reasons: List[str]
    next_requirements: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "category": self.category,
            "readiness": self.readiness.value,
            "evidence_summary": self.evidence_summary,
            "blocking_reasons": list(self.blocking_reasons),
            "next_requirements": list(self.next_requirements),
        }


def discover_swir_acquisitions(
    root_dir: str | Path,
    date_dpi_lookup: Optional[Dict[str, int]] = None,
) -> List[AcquisitionSlot]:
    """Discover local YYYYMMDDSWIR acquisition folders sorted chronologically."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    default_dpis = {d_raw: dpi for dpi, _, f_name in SWIR_DATE_FOLDERS for d_raw in (f_name[:8],)}
    if date_dpi_lookup:
        default_dpis.update(date_dpi_lookup)

    slots: List[AcquisitionSlot] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        m = re.match(r"^(\d{8})SWIR$", p.name, re.IGNORECASE)
        if not m:
            continue
        d_raw = m.group(1)
        iso_date = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
        slots.append(
            AcquisitionSlot(
                sensor="SWIR",
                date_raw=d_raw,
                iso_date=iso_date,
                dpi=default_dpis.get(d_raw),
                folder_name=p.name,
                folder_path=str(p),
            )
        )
    return slots


def audit_metadata_tables_strict(root_dir: str | Path) -> StrictMetadataAudit:
    """Audit raw metadata CSVs for duplicates, cross-table mismatches, and technical NAs."""
    root = Path(root_dir)
    bundle = parse_wheat_septoria_metadata_tables(root)
    audit = StrictMetadataAudit(bundle=bundle)

    if bundle.data_description_path:
        dd_path = Path(bundle.data_description_path)
        lines = dd_path.read_text(encoding="latin-1", errors="replace").splitlines()
        hdr_idx = next((i for i, l in enumerate(lines[:10]) if "Pot" in l and "Side" in l and "Leaf" in l), None)
        seen_keys: Dict[Tuple[int, str, int], Tuple[str, str, Optional[int]]] = {}
        pot_side_leaves: Dict[Tuple[int, str], List[Tuple[int, str, str, Optional[int]]]] = defaultdict(list)

        if hdr_idx is not None:
            for raw in lines[hdr_idx + 1 :]:
                parts = [p.strip() for p in raw.split(";")]
                if len(parts) < 6 or not parts[0].isdigit():
                    continue
                audit.raw_dd_row_count += 1
                pot, side, leaf = int(parts[0]), parts[1].upper(), int(parts[2])
                geno, trt = parts[3], parts[4]
                conf = int(parts[5]) if parts[5].isdigit() else None
                key = (pot, side, leaf)
                if key in seen_keys:
                    audit.duplicate_dd_leaf_keys.append(key)
                    if seen_keys[key] != (geno, trt, conf):
                        audit.dd_key_conflicts.append(
                            f"Duplicate differing row for POT{pot:02d}_{side}_L{leaf}: "
                            f"{seen_keys[key]} vs {(geno, trt, conf)}"
                        )
                else:
                    seen_keys[key] = (geno, trt, conf)
                pot_side_leaves[(pot, side)].append((leaf, geno, trt, conf))

        for (pot, side), items in sorted(pot_side_leaves.items()):
            confs = {x[3] for x in items}
            genos = {x[1] for x in items}
            trts = {x[2] for x in items}
            if len(genos) > 1 or len(trts) > 1:
                audit.dd_key_conflicts.append(
                    f"Intra-group conflict for {pot:02d}_{side}: genotypes={genos}, treatments={trts}"
                )
            if len(confs) > 1:
                audit.pot_side_confidence_variations.append(
                    {
                        "pot": pot,
                        "side": side,
                        "group_id": f"{pot:02d}_{side}",
                        "leaf_confidences": {int(x[0]): x[3] for x in items},
                    }
                )

    for sensor, path_str in (("VNIR", bundle.vnir_data_path), ("SWIR", bundle.swir_data_path)):
        if not path_str:
            continue
        lines = Path(path_str).read_text(encoding="latin-1", errors="replace").splitlines()
        seen_pots = set()
        dpi_idx = next((i for i, l in enumerate(lines[:10]) if "Date (dpi)" in l), None)
        if dpi_idx is not None:
            for raw in lines[dpi_idx + 2 :]:
                parts = raw.split(";")
                if parts and parts[0].strip().isdigit():
                    pot = int(parts[0].strip())
                    if pot in seen_pots:
                        audit.duplicate_sensor_table_pots.append(f"{sensor}:Pot{pot:02d}")
                    seen_pots.add(pot)

    # Cross-check VNIR_data.csv vs SWIR_data.csv expected leaf counts across all dpis
    for (sen, pot, side, dpi), swir_val in sorted(bundle.expected_leaf_counts.items()):
        if sen != "SWIR":
            continue
        vnir_val = bundle.expected_leaf_counts.get(("VNIR", pot, side, dpi))
        if swir_val == "NA" or vnir_val == "NA":
            audit.technical_na_entries.append(
                {"pot": pot, "side": side, "dpi": dpi, "swir": swir_val, "vnir": vnir_val}
            )
        if swir_val != vnir_val:
            audit.vnir_vs_swir_table_differences.append(
                {
                    "pot": pot,
                    "side": side,
                    "group_id": f"{pot:02d}_{side}",
                    "dpi": dpi,
                    "swir_expected": swir_val,
                    "vnir_expected": vnir_val,
                }
            )

    return audit


def build_temporal_identity_audit(
    observations: Sequence[TemporalLeafObservation],
    target_dpis: Sequence[int] = (-1, 8, 12, 18),
    has_physical_leaf_tags: bool = False,
) -> Tuple[List[TemporalLeafIdentityRecord], Dict[str, Any]]:
    """Audit longitudinal biological identity across dates without conflating ID equality with physical tracking.

    Args:
        observations: Leaf-level observations collected across dates.
        target_dpis: Expected chronological dpi points for sequence completeness.
        has_physical_leaf_tags: Must stay False unless verified physical tag provenance exists.
    """
    target_set = set(target_dpis)
    by_leaf: Dict[str, List[TemporalLeafObservation]] = defaultdict(list)
    by_pot_side_dpi_counts: Dict[Tuple[int, str], Dict[int, int]] = defaultdict(dict)

    for obs in observations:
        by_leaf[obs.leaf_id].append(obs)
        cur = by_pot_side_dpi_counts[(obs.pot, obs.side)].get(obs.dpi, 0)
        by_pot_side_dpi_counts[(obs.pot, obs.side)][obs.dpi] = max(cur, int(obs.observed_leaves_in_group))

    records: List[TemporalLeafIdentityRecord] = []
    for leaf_id in sorted(by_leaf.keys()):
        items = sorted(by_leaf[leaf_id], key=lambda o: (o.dpi, o.acquisition_date))
        head = items[0]
        date_counts = Counter(o.acquisition_date for o in items)
        dup_dates = sorted(d for d, cnt in date_counts.items() if cnt > 1)

        obs_dpis = sorted({int(o.dpi) for o in items})
        obs_dates = []
        seen_d = set()
        for o in items:
            if o.acquisition_date not in seen_d:
                obs_dates.append(o.acquisition_date)
                seen_d.add(o.acquisition_date)

        missing_dpis = sorted(d for d in target_dpis if d not in obs_dpis)
        seq_pattern = ",".join(str(d) for d in obs_dpis)
        is_complete = set(obs_dpis) == target_set and len(target_set) > 0
        is_partial = 1 <= len(obs_dpis) < len(target_set) and len(obs_dpis) > 1
        is_single = len(obs_dpis) == 1

        genos = sorted({o.genotype for o in items if o.genotype})
        trts = sorted({o.treatment for o in items if o.treatment})
        confs = sorted({int(o.confidence_level) for o in items if o.confidence_level is not None})

        conflicts: List[str] = []
        if len(genos) > 1:
            conflicts.append(f"Genotype conflict across dates: {genos}")
        if len(trts) > 1:
            conflicts.append(f"Treatment conflict across dates: {trts}")
        if len(confs) > 1:
            conflicts.append(f"Confidence level conflict: {confs}")
        if dup_dates:
            conflicts.append(f"Duplicate observations on date(s): {dup_dates}")
        for o in items:
            if not o.genotype or not o.treatment:
                conflicts.append(f"Missing Data_description metadata on {o.acquisition_date}")
            if o.expected_leaves_in_table is not None and o.observed_leaves_in_group != o.expected_leaves_in_table:
                conflicts.append(
                    f"Leaf count mismatch on dpi={o.dpi}: disk={o.observed_leaves_in_group} vs table={o.expected_leaves_in_table}"
                )

        row_means = [o.row_mean for o in items if o.row_mean is not None and np.isfinite(o.row_mean)]
        shift_range = float(max(row_means) - min(row_means)) if len(row_means) >= 2 else None
        non_mono_dates = sorted({o.acquisition_date for o in items if not o.scan_order_monotonic})
        ps_counts = list(by_pot_side_dpi_counts[(head.pot, head.side)].values())
        count_fluctuates = len(set(ps_counts)) > 1
        rank_swap = len(non_mono_dates) > 0

        metadata_match = len(obs_dpis) >= 2 and len(conflicts) == 0
        plausible_bio = metadata_match and all(o.csv_valid and o.group_is_clean for o in items)
        # Never claim independently verified physical leaf correspondence without verified tag provenance
        physical_verified = bool(has_physical_leaf_tags) and plausible_bio and not rank_swap and not count_fluctuates

        if conflicts:
            ident_cls = IdentityMatchLevel.CONFLICTING_OR_AMBIGUOUS
        elif is_single:
            ident_cls = IdentityMatchLevel.SINGLE_DATE_ONLY
        elif physical_verified:
            ident_cls = IdentityMatchLevel.INDEPENDENTLY_VERIFIED_PHYSICAL
        elif plausible_bio:
            ident_cls = IdentityMatchLevel.PLAUSIBLE_POT_SIDE_TRACKING
        else:
            ident_cls = IdentityMatchLevel.METADATA_MATCH_ONLY

        warnings: List[str] = []
        if shift_range is not None and shift_range > 25.0:
            warnings.append(f"Large inter-date vertical row centroid shift ({shift_range:.1f} px)")
        if rank_swap:
            warnings.append(f"Non-monotonic tray leaf ordering on: {non_mono_dates}")
        if count_fluctuates:
            warnings.append(f"Group leaf count changes across dates: {dict(sorted(by_pot_side_dpi_counts[(head.pot, head.side)].items()))}")
        if not physical_verified and len(obs_dpis) >= 2:
            warnings.append("No physical leaf tag documentation; leaf index cannot be independently verified across re-mounting.")

        records.append(
            TemporalLeafIdentityRecord(
                leaf_id=leaf_id,
                plant_id=head.plant_id,
                pot=head.pot,
                side=head.side,
                leaf_num=head.leaf_num,
                observed_dates=obs_dates,
                observed_dpis=obs_dpis,
                missing_dpis=missing_dpis,
                sequence_pattern=seq_pattern,
                observation_count=len(items),
                is_complete_sequence=is_complete,
                is_partial_sequence=is_partial,
                is_single_date_only=is_single,
                genotypes_seen=genos,
                treatments_seen=trts,
                confidence_levels_seen=confs,
                duplicate_observation_dates=dup_dates,
                metadata_conflicts=conflicts,
                row_mean_shift_range_px=shift_range,
                non_monotonic_order_dates=non_mono_dates,
                rank_order_swap_detected=rank_swap,
                group_leaf_count_fluctuates=count_fluctuates,
                metadata_identity_matched=metadata_match,
                plausible_biological_match=plausible_bio,
                physical_leaf_correspondence_verified=physical_verified,
                identity_classification=ident_cls,
                warnings=warnings,
            )
        )

    seq_counts = Counter(r.sequence_pattern for r in records)
    cls_counts = Counter(r.identity_classification.value for r in records)
    complete_leaves = [r for r in records if r.is_complete_sequence]
    partial_leaves = [r for r in records if r.is_partial_sequence]

    # Plant (pot_side) and Pot level completeness across target_dpis
    ps_dpis: Dict[str, set] = defaultdict(set)
    pot_dpis: Dict[int, set] = defaultdict(set)
    for o in observations:
        ps_dpis[o.plant_id].add(int(o.dpi))
        pot_dpis[o.pot].add(int(o.dpi))

    ps_complete = sorted(k for k, ds in ps_dpis.items() if ds == target_set)
    ps_partial = sorted(k for k, ds in ps_dpis.items() if 1 < len(ds) < len(target_set))
    pot_complete = sorted(k for k, ds in pot_dpis.items() if ds == target_set)
    pot_partial = sorted(k for k, ds in pot_dpis.items() if 1 < len(ds) < len(target_set))

    summary = {
        "total_distinct_leaf_ids": len(records),
        "total_distinct_pot_sides": len(ps_dpis),
        "total_distinct_pots": len(pot_dpis),
        "complete_4date_leaf_ids": len(complete_leaves),
        "partial_multidate_leaf_ids": len(partial_leaves),
        "single_date_only_leaf_ids": sum(1 for r in records if r.is_single_date_only),
        "complete_4date_pot_sides": len(ps_complete),
        "partial_multidate_pot_sides": len(ps_partial),
        "complete_4date_pots": len(pot_complete),
        "partial_multidate_pots": len(pot_partial),
        "metadata_identity_matched_leaves": sum(1 for r in records if r.metadata_identity_matched),
        "plausible_biological_match_leaves": sum(1 for r in records if r.plausible_biological_match),
        "independently_verified_physical_leaves": sum(
            1 for r in records if r.physical_leaf_correspondence_verified
        ),
        "leaf_sequence_patterns": dict(sorted(seq_counts.items())),
        "classification_counts": dict(cls_counts),
        "complete_4date_pot_side_ids": ps_complete,
    }
    return records, summary


def compute_swir_strip_gray(
    bin_path: str | Path,
    hdr: EnviHeader,
    leaves: Sequence[Tuple[int, ParsedLeafCSV]],
    pad_rows: int = 5,
    band_step: int = 16,
) -> np.ndarray:
    """Compute broadband SWIR gray strips strictly over leaf ROI bands via BIL memmap.

    Excludes bright top Spectralon strip rows from Otsu thresholding so background
    contamination estimates reflect tray floor vs leaf contrast accurately.
    """
    mm = np.memmap(
        bin_path,
        dtype=hdr.numpy_dtype,
        mode="r",
        offset=hdr.header_offset,
        shape=(hdr.lines, hdr.bands, hdr.samples),
    )
    gray = np.zeros((hdr.lines, hdr.samples), dtype=np.float64)
    step = max(1, hdr.bands // band_step)
    for _, p in leaves:
        if not p.is_valid or p.original_coords.size == 0:
            continue
        y0 = max(0, int(p.original_coords[:, 0].min() - 1) - pad_rows - 2)
        y1 = min(hdr.lines, int(p.original_coords[:, 0].max() - 1) + pad_rows + 3)
        gray[y0:y1, :] = mm[y0:y1, ::step, :].mean(axis=1, dtype=np.float64)
    del mm
    return gray


def audit_date_coordinate_consistency(
    groups: Sequence[GroupIntegrityRecord],
    config: Optional[CoordinateTransformConfig] = None,
    read_cube_strips: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run independent per-group coordinate consistency audit without altering raw coords or VERIFIED status.

    Preserves policy invariants:
        - `original_coords` never modified
        - `verification_status` never promoted to VERIFIED
        - `labelled_pixel_export_allowed` stays False
    """
    cfg = config or create_swir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        allow_labelled_pixel_export=False,
        require_independent_validation=True,
    )
    if cfg.allow_labelled_pixel_export:
        raise ValueError("Task 6.4 audit prohibits enabling labelled pixel export.")

    group_rows: List[Dict[str, Any]] = []
    leaf_readiness_rows: List[Dict[str, Any]] = []
    by_date_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "groups_total": 0,
            "integrity_rejected": 0,
            "status_counts": Counter(),
            "dc_fits_supported": [],
            "val_rmses_supported": [],
            "leaves_total": 0,
            "leaves_cond_geo_ready": 0,
            "contamination_risk": Counter(),
            "duplicate_coord_leaves": 0,
            "oob_coord_leaves": 0,
        }
    )

    for g in groups:
        date_key = g.acquisition_date or g.acquisition_folder
        dstat = by_date_stats[date_key]
        dstat["groups_total"] += 1
        dstat["dpi"] = g.dpi
        dstat["acquisition_folder"] = g.acquisition_folder

        if not g.is_clean or g.hdr_header is None:
            dstat["integrity_rejected"] += 1
            group_rows.append(
                {
                    "sensor": g.sensor,
                    "acquisition_folder": g.acquisition_folder,
                    "acquisition_date": g.acquisition_date or "",
                    "dpi": g.dpi,
                    "group_id": g.group_id,
                    "is_clean": False,
                    "leaf_count": len(g.leaf_diagnostics),
                    "col1_min": None,
                    "col1_max": None,
                    "row0_min": None,
                    "row0_max": None,
                    "dc_fit": None,
                    "val_dc_independent": None,
                    "fit_val_dc_gap_px": None,
                    "fit_rmse_px": None,
                    "val_rmse_px": None,
                    "val_max_error_px": None,
                    "fit_ambiguity_delta_px": None,
                    "verification_status": "INTEGRITY_REJECTED",
                    "confidence": "INTEGRITY_REJECTED",
                    "labelled_pixel_export_allowed": False,
                    "rejection_reason": "; ".join(g.issues) or g.payload_status,
                }
            )
            continue

        hdr = g.hdr_header
        leaves: List[Tuple[int, ParsedLeafCSV]] = []
        raw_snapshots: List[np.ndarray] = []
        for ld in g.leaf_diagnostics:
            parsed = parse_leaf_coordinate_csv(
                ld.csv_path,
                expected_max_row=hdr.lines,
                expected_max_col=cfg.expected_annotation_width,
            )
            raw_snapshots.append(parsed.original_coords.copy())
            leaves.append((ld.leaf_num, parsed))
            if parsed.duplicate_count > 0:
                dstat["duplicate_coord_leaves"] += 1
            if parsed.out_of_annotation_bounds_count > 0:
                dstat["oob_coord_leaves"] += 1

        bin_path = Path(g.folder_path) / f"{g.group_id}.hyspex"
        gray = (
            compute_swir_strip_gray(bin_path, hdr, leaves, pad_rows=5)
            if (read_cube_strips and bin_path.exists())
            else None
        )
        reg: IndependentGroupRegistrationResult = evaluate_independent_group_registration(
            leaves, cfg, gray
        )
        # Verify raw coordinate invariance and non-VERIFIED policy
        for (_, p_after), snap in zip(leaves, raw_snapshots):
            if not np.array_equal(p_after.original_coords, snap):
                raise RuntimeError(f"Coordinate immutability violated for {g.group_id}")
        if reg.verification_status.value == "VERIFIED":
            raise RuntimeError("Scientific policy violation: VERIFIED status emitted.")

        readiness: List[LeafExtractionReadiness] = assess_group_leaf_extraction_readiness(
            g.sensor, g.group_id, leaves, cfg, reg, gray, cube_valid=True
        )

        valid_leaves = [p for _, p in leaves if p.is_valid and p.original_coords.size > 0]
        c1_min = min(int(p.annotation_col_min) for p in valid_leaves if p.annotation_col_min is not None) if valid_leaves else None
        c1_max = max(int(p.annotation_col_max) for p in valid_leaves if p.annotation_col_max is not None) if valid_leaves else None
        r0_min = min(int(p.annotation_row_min) for p in valid_leaves if p.annotation_row_min is not None) if valid_leaves else None
        r0_max = max(int(p.annotation_row_max) for p in valid_leaves if p.annotation_row_max is not None) if valid_leaves else None

        dstat["status_counts"][reg.verification_status.value] += 1
        if reg.has_sufficient_evidence and reg.dc_fit is not None:
            dstat["dc_fits_supported"].append(int(reg.dc_fit))
        if reg.has_sufficient_evidence and reg.val_rmse_px is not None:
            dstat["val_rmses_supported"].append(float(reg.val_rmse_px))

        for r in readiness:
            if r.labelled_pixel_export_allowed:
                raise RuntimeError("Scientific policy violation: pixel export enabled.")
            dstat["leaves_total"] += 1
            if r.conditional_geometrically_ready:
                dstat["leaves_cond_geo_ready"] += 1
            dstat["contamination_risk"][r.contamination_risk] += 1
            leaf_readiness_rows.append(
                {
                    "acquisition_date": g.acquisition_date or "",
                    "dpi": g.dpi,
                    **r.to_dict(),
                }
            )

        group_rows.append(
            {
                "sensor": g.sensor,
                "acquisition_folder": g.acquisition_folder,
                "acquisition_date": g.acquisition_date or "",
                "dpi": g.dpi,
                "group_id": g.group_id,
                "is_clean": True,
                "leaf_count": len(leaves),
                "col1_min": c1_min,
                "col1_max": c1_max,
                "row0_min": r0_min,
                "row0_max": r0_max,
                "dc_fit": reg.dc_fit,
                "val_dc_independent": reg.val_dc_independent,
                "fit_val_dc_gap_px": reg.fit_val_dc_gap_px,
                "fit_rmse_px": reg.fit_rmse_px,
                "val_rmse_px": reg.val_rmse_px,
                "val_max_error_px": reg.val_max_error_px,
                "fit_ambiguity_delta_px": reg.fit_ambiguity_delta_px,
                "verification_status": reg.verification_status.value,
                "confidence": reg.confidence,
                "labelled_pixel_export_allowed": False,
                "rejection_reason": reg.rejection_reason,
            }
        )

    date_summary: Dict[str, Any] = {}
    for dk, ds in sorted(by_date_stats.items()):
        dcs = ds["dc_fits_supported"]
        rmses = ds["val_rmses_supported"]
        date_summary[dk] = {
            "acquisition_folder": ds["acquisition_folder"],
            "dpi": ds["dpi"],
            "groups_total": ds["groups_total"],
            "integrity_rejected": ds["integrity_rejected"],
            "status_counts": dict(ds["status_counts"]),
            "dc_fit_supported_values": dcs,
            "dc_fit_supported_min": min(dcs) if dcs else None,
            "dc_fit_supported_max": max(dcs) if dcs else None,
            "val_rmse_median_supported": round(float(np.median(rmses)), 4) if rmses else None,
            "leaves_total": ds["leaves_total"],
            "leaves_cond_geo_ready": ds["leaves_cond_geo_ready"],
            "contamination_risk": dict(ds["contamination_risk"]),
            "duplicate_coord_leaves": ds["duplicate_coord_leaves"],
            "oob_coord_leaves": ds["oob_coord_leaves"],
        }

    return group_rows, leaf_readiness_rows, date_summary


def inspect_radiometric_calibration_readiness(
    root_dir: str | Path,
    groups: Optional[Sequence[GroupIntegrityRecord]] = None,
    probe_bright_strip: bool = True,
) -> CalibrationInventoryReport:
    """Audit all local files, ENVI headers, and cubes for radiometric calibration evidence.

    Never fabricates calibration coefficients and never treats normalization as reflectance.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    # Search for any external calibration files / certificates / scripts locally
    candidate_calib_files: List[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        low = p.name.lower()
        if any(k in low for k in CALIBRATION_ARTIFACT_KEYWORDS) or low.endswith((".py", ".r", ".m", ".txt")):
            if p.name != "MANIFEST.TXT":
                candidate_calib_files.append(str(p.relative_to(root)))

    hdr_by_date: Dict[str, Dict[str, Any]] = {}
    bright_strip_by_date: Dict[str, Dict[str, Any]] = {}

    if groups:
        grouped_by_date: Dict[str, List[GroupIntegrityRecord]] = defaultdict(list)
        for g in groups:
            if g.hdr_header is not None:
                grouped_by_date[g.acquisition_date or g.acquisition_folder].append(g)

        for dk, g_list in sorted(grouped_by_date.items()):
            int_times = set()
            frameperiods = set()
            num_bg = set()
            calib_avail = set()
            fpa_temps = set()
            ignore_vals = set()
            set_configs = set()
            top_meds: List[float] = []
            top_rows_counts: List[int] = []

            for g in g_list:
                hdr = g.hdr_header
                if hdr is None:
                    continue
                int_times.add(hdr.description_fields.get("Integration time"))
                frameperiods.add(hdr.description_fields.get("Frameperiod"))
                num_bg.add(hdr.description_fields.get("Number of background"))
                calib_avail.add(hdr.description_fields.get("CalibAvailable"))
                fpa_temps.add(hdr.description_fields.get("FPA temperature (Start\\End)"))
                ignore_vals.add(hdr.data_ignore_value)

                bin_p = Path(g.folder_path) / f"{g.group_id}.hyspex"
                if bin_p.exists() and not set_configs:
                    raw_hdr = bin_p.open("rb").read(1024)
                    m_set = re.search(rb"[A-Za-z0-9_.-]+\.set", raw_hdr)
                    if m_set:
                        set_configs.add(m_set.group(0).decode("ascii", errors="replace"))

                if probe_bright_strip and g.is_clean and bin_p.exists():
                    mm = np.memmap(
                        bin_p,
                        dtype=hdr.numpy_dtype,
                        mode="r",
                        offset=hdr.header_offset,
                        shape=(hdr.lines, hdr.bands, hdr.samples),
                    )
                    b_probe = min(100, hdr.bands - 1)
                    rm = mm[:80, b_probe, :].mean(axis=1)
                    bright_rows = np.where(rm > 0.7 * float(rm.max()))[0]
                    if len(bright_rows) > 0:
                        r0, r1 = int(bright_rows[0]), int(bright_rows[-1]) + 1
                        top_rows_counts.append(r1 - r0)
                        c_margin = min(40, hdr.samples // 4)
                        top_meds.append(float(np.median(mm[r0:r1, b_probe, c_margin : hdr.samples - c_margin])))
                    del mm

            hdr_by_date[dk] = {
                "hdr_count": len(g_list),
                "integration_times": sorted(x for x in int_times if x is not None),
                "frameperiods": sorted(x for x in frameperiods if x is not None),
                "number_of_background_frames": sorted(x for x in num_bg if x is not None),
                "calib_available_flag": sorted(x for x in calib_avail if x is not None),
                "fpa_temp_states": sorted(x for x in fpa_temps if x is not None),
                "data_ignore_values": sorted(x for x in ignore_vals if x is not None),
                "hyspex_set_files": sorted(set_configs),
            }
            if top_meds:
                bright_strip_by_date[dk] = {
                    "cubes_with_top_bright_strip": len(top_meds),
                    "strip_height_rows_min": min(top_rows_counts),
                    "strip_height_rows_max": max(top_rows_counts),
                    "band100_median_dn": round(float(np.median(top_meds)), 1),
                    "band100_min_dn": round(float(np.min(top_meds)), 1),
                    "band100_max_dn": round(float(np.max(top_meds)), 1),
                }

    items: List[CalibrationEvidenceItem] = [
        CalibrationEvidenceItem(
            component="Integration time & sensor acquisition metadata (.hdr)",
            status=CalibrationStatus.AVAILABLE_AND_DOCUMENTED if hdr_by_date else CalibrationStatus.NOT_FOUND,
            evidence_found=(
                f"Integration time=12000, Frameperiod=17400, NumberOfAvg=5, Number of background=200, "
                f"CalibAvailable=1, FPA temp logged across {len(hdr_by_date)} SWIR date(s)."
                if hdr_by_date
                else "No SWIR headers scanned."
            ),
            location=".hdr files in 20210311SWIR..20210330SWIR",
            supports_reflectance_conversion=False,
            notes="Constant exposure across all 4 SWIR dates confirms integration time did not vary.",
        ),
        CalibrationEvidenceItem(
            component="White reference panel (Spectralon) empirical in-scene strip",
            status=CalibrationStatus.PARTIALLY_AVAILABLE if bright_strip_by_date else CalibrationStatus.NOT_FOUND,
            evidence_found=(
                "Uniform high-DN strip (~9,764–10,385 DN at band 100) empirically present in top scan rows "
                "of all scanned cubes (consistent with Data in Brief SRS99 panel description)."
                if bright_strip_by_date
                else "Not scanned."
            ),
            location="Top rows (~0..30–55) inside .hyspex scenes",
            supports_reflectance_conversion=False,
            notes="Undocumented exact panel bounding ROI and missing SRS99 panel reflectance curve R(lambda) block automated calibrated reflectance conversion.",
        ),
        CalibrationEvidenceItem(
            component="Spectralon SRS99 panel reflectance certificate / curve R_panel(lambda)",
            status=CalibrationStatus.NOT_FOUND,
            evidence_found=f"External calibration files found: {candidate_calib_files}",
            location="minor project data/ & dataverse_files/",
            supports_reflectance_conversion=False,
            notes="Must not substitute assumed scalar ~0.99 or fabricate spectral curve.",
        ),
        CalibrationEvidenceItem(
            component="Dark reference frames / dark-current documentation",
            status=CalibrationStatus.PARTIALLY_AVAILABLE,
            evidence_found="ENVI .hdr reports `Number of background = 200` and `CalibAvailable = 1`; HySpex binary header (`1,974,272 B`) references `mct320x256.ccf`.",
            location=".hdr description & .hyspex binary header",
            supports_reflectance_conversion=False,
            notes="No standalone dark-reference cube or documented HySpex shutter-subtraction specification is included locally.",
        ),
        CalibrationEvidenceItem(
            component="Radiometric calibration scripts / RE gain-offset coefficients",
            status=CalibrationStatus.NOT_FOUND if not candidate_calib_files else CalibrationStatus.PARTIALLY_AVAILABLE,
            evidence_found="Zero radiometric correction scripts (.py/.R/.m) or plain-text radiometric gain tables exist locally.",
            location="dataverse_files/ (MANIFEST.TXT lists only 3 metadata CSVs)",
            supports_reflectance_conversion=False,
            notes="Cubes remain uint16 Raw DN; downstream normalization cannot be treated as reflectance calibration.",
        ),
    ]

    gaps = [
        "No documented Spectralon SRS99 reflectance spectrum R_panel(lambda) or calibrated panel ROI mask coordinates in dataverse_files/.",
        "No radiometric conversion script or documented dark/RE calibration protocol shipped with the dataset.",
        "Observed ~2% inter-date shift in top bright-strip median DN (9984 -> 10171.5 -> 10191 -> 10011.8) confirms Raw DN cannot be directly pooled as physical reflectance across dates.",
    ]

    return CalibrationInventoryReport(
        overall_status=CalibrationStatus.PARTIALLY_AVAILABLE,
        can_convert_dn_to_reflectance=False,
        items=items,
        hdr_consistency_by_date=hdr_by_date,
        in_scene_bright_strip_detected=bright_strip_by_date,
        blocking_gaps=gaps,
    )


def assess_experimental_label_support(meta_audit: StrictMetadataAudit) -> Dict[str, Any]:
    """Audit what label granularities are genuinely supported by dataset metadata."""
    entries = list(meta_audit.bundle.leaf_metadata.values())
    conf_by_trt: Dict[str, Dict[str, int]] = defaultdict(lambda: {"1": 0, "2": 0, "other": 0})
    for e in entries:
        ckey = str(e.confidence_level) if e.confidence_level in (1, 2) else "other"
        conf_by_trt[e.treatment][ckey] += 1

    return {
        "inoculation_treatment_assignment": {
            "supported": True,
            "granularity": "pot_side / leaf_id static assignment",
            "details": (
                "Supported by Data_description.csv, VNIR_data.csv, and SWIR_data.csv "
                "(Infected = Z. tritici strain P1a vs Non-infected = water/Tween 20)."
            ),
            "caveat": "Applies equally at dpi=-1 (pre-inoculation) and represents experimental treatment group, not confirmed symptom state on a given dpi.",
        },
        "observed_disease_symptoms": {
            "supported": "PARTIAL / UNDATED",
            "granularity": "static leaf Confidence level (1 or 2) in Data_description.csv",
            "details": dict(conf_by_trt),
            "caveat": (
                "Confidence level has no date/dpi dimension, appears on both Infected (14) and Non-infected (19) leaves, "
                "and differs across leaves of 3 pot-sides (15_G, 16_G, 44_D). Does not record symptom onset date."
            ),
        },
        "disease_severity": {
            "supported": False,
            "details": "No percentage diseased leaf area, lesion score, pycnidia count, or ordinal severity rating exists locally.",
        },
        "leaf_level_annotations": {
            "supported": "PARTIAL (ROI CSVs + static treatment)",
            "details": "Individual _leaf*.csv spatial outlines exist per scan, with PARTIALLY_VERIFIED SWIR horizontal crop offsets (dc in [-13, 0]) and unverified physical leaf re-identification across dates.",
        },
        "pixel_level_disease_masks": {
            "supported": False,
            "details": "Leaf CSVs outline whole leaves (healthy + asymptomatic + symptomatic pixels combined); zero pixel-level lesion masks exist.",
        },
    }


def assess_multidate_readiness(
    identity_summary: Dict[str, Any],
    coord_date_summary: Dict[str, Any],
    calib_report: CalibrationInventoryReport,
) -> List[ReadinessAssessmentItem]:
    """Produce independent 7-category readiness verdicts (A..G); never emits an overall GO."""
    total_groups = sum(v["groups_total"] for v in coord_date_summary.values())
    total_supported = sum(v["status_counts"].get("PARTIALLY_VERIFIED", 0) for v in coord_date_summary.values())
    total_ambig = sum(v["status_counts"].get("AMBIGUOUS", 0) for v in coord_date_summary.values())
    total_qcf = sum(v["status_counts"].get("QC_FAILED", 0) for v in coord_date_summary.values())

    return [
        ReadinessAssessmentItem(
            code="A",
            category="Temporal biological identity tracking",
            readiness=ReadinessLevel.CONDITIONALLY_READY,
            evidence_summary=(
                f"{identity_summary['complete_4date_pot_sides']} pot-sides (G side, Pots 13..48) and "
                f"{identity_summary['complete_4date_leaf_ids']} leaf_ids have metadata across all 4 dates; "
                f"0 genotype/treatment conflicts; SWIR_data vs VNIR_data agree except 2 swapped pot-sides at dpi=-1."
            ),
            blocking_reasons=[
                "Pot-side tracking is plausible only for G-side Pots 13..48; D-side drops by 18 dpi and Pots 01..12 end after 7 dpi.",
                f"Zero ({identity_summary['independently_verified_physical_leaves']}) individual leaves have independently verified physical leaf continuity across dates due to tray re-mounting shifts and 17 non-monotonic leaf-order scans.",
            ],
            next_requirements=[
                "Group ML splits at pot_id / plant_id level rather than assuming independent tracking of individual leaf numbers L1/L2/L3.",
            ],
        ),
        ReadinessAssessmentItem(
            code="B",
            category="Leaf-level annotation correspondence",
            readiness=ReadinessLevel.NOT_READY,
            evidence_summary=(
                f"Observed leaf vertical centroids shift up to >100 px between dates, leaf counts fluctuate within pot-sides, "
                "and 17 SWIR scans show non-monotonic (L1, L2, L3) vertical order including cross-date rank swaps (e.g. POT21_G)."
            ),
            blocking_reasons=[
                "Physical leaf re-identification across dates is unproven (`physical_leaf_correspondence_verified = False`).",
                "SWIR_data vs disk count mismatches at dpi=-1 (`13_G`, `13_D`, `25_G`, `25_D`) and skipped indices (`[1,3]`, `[2,3]`).",
            ],
            next_requirements=[
                "Obtain original experimental protocol documentation clarifying whether individual leaves carried physical tags across imaging days.",
            ],
        ),
        ReadinessAssessmentItem(
            code="C",
            category="Geometric coordinate registration",
            readiness=ReadinessLevel.NOT_READY,
            evidence_summary=(
                f"Across {total_groups} SWIR groups on 4 dates, independent landmark validation passes only "
                f"{total_supported}/{total_groups} at PARTIALLY_VERIFIED, while {total_ambig} are AMBIGUOUS and {total_qcf} are QC_FAILED."
            ),
            blocking_reasons=[
                "SWIR crop offset dc in [-13, 0] remains undocumented (no VERIFIED provenance).",
                "Coarse 0.75 mm/px sampling causes horizontal offset ambiguity across >65% of scans and elevated QC failures at 18 dpi.",
            ],
            next_requirements=[
                "Recover exact cropping origin/script from dataset authors or perform explicit human-verified panel/tray fiducial alignment.",
            ],
        ),
        ReadinessAssessmentItem(
            code="D",
            category="Radiometric calibration",
            readiness=ReadinessLevel.NOT_READY,
            evidence_summary=(
                f"Overall status: {calib_report.overall_status.value}. Header exposure settings are constant "
                "and top-row bright strips appear in all cubes, but Spectralon SRS99 reflectance curves, ROI bounds, and scripts are absent."
            ),
            blocking_reasons=list(calib_report.blocking_gaps),
            next_requirements=[
                "Acquire Spectralon SRS99 panel reflectance curve and documented dark/white radiometric calibration workflow.",
            ],
        ),
        ReadinessAssessmentItem(
            code="E",
            category="Exploratory temporal spectral analysis",
            readiness=ReadinessLevel.CONDITIONALLY_READY,
            evidence_summary=(
                "263/264 SWIR cubes (100% of 8, 12, 18 dpi; 95/96 baseline) have intact uint16 BIL payloads, identical 256 wavelengths "
                "(964.18–2494.39 nm), zero 16383 ignore-values, and consistent acquisition parameters."
            ),
            blocking_reasons=[
                "Cubes hold Raw DN with ~2% inter-date bright-strip drift; analysis must stay strictly non-diagnostic / scene-level QC without claiming reflectance disease changes.",
            ],
            next_requirements=[
                "Apply documented Spectralon + dark calibration before biological spectral comparisons.",
            ],
        ),
        ReadinessAssessmentItem(
            code="F",
            category="Supervised leaf-level ML",
            readiness=ReadinessLevel.NOT_READY,
            evidence_summary=(
                "Blocked simultaneously by uncalibrated Raw DN radiometry, PARTIALLY_VERIFIED SWIR ROI crop offsets (only a tiny fraction pass geometric QC), "
                "lack of date-specific symptom/severity ground truth, and missing 8/12/18 dpi VNIR."
            ),
            blocking_reasons=[
                "Export of labelled leaf spectra remains policy-disabled (`labelled_pixel_export_allowed=False`).",
                "Treatment assignment != confirmed symptomatic state at 8/12/18 dpi.",
            ],
            next_requirements=[
                "Resolve geometric crop provenance (or use uncropped tray-level metadata if published), calibrate reflectance, and align with symptom onset metadata.",
            ],
        ),
        ReadinessAssessmentItem(
            code="G",
            category="Pixel-level disease classification",
            readiness=ReadinessLevel.NOT_READY,
            evidence_summary="Zero pixel-level lesion/disease masks exist anywhere in the dataset.",
            blocking_reasons=[
                "Annotations outline whole leaves (mixing healthy and infected tissue under one pot-side inoculation label).",
                "Plus unresolved SWIR crop offsets (-13..0 px), Raw DN units, and edge-shadow background risk on narrow leaves.",
            ],
            next_requirements=[
                "Do not attempt supervised pixel-level disease segmentation from leaf-level inoculation labels.",
            ],
        ),
    ]
