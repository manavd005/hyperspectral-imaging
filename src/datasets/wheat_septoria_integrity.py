"""
Wheat Septoria Metadata Integration & Comprehensive File Integrity Audit (Task 6.1).

Integrates:
    - Data_description.csv (pot, side, leaf, genotype, treatment, confidence level)
    - VNIR_data.csv & SWIR_data.csv (expected leaf counts per pot, side, and dpi)
    - Real ENVI .hdr + .hyspex binary payload validation
    - Leaf ROI coordinate CSV validation (null bytes, duplicates, bounds)
    - Folder placement verification (misplaced foreign files vs missing groups)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.data.envi_loader import (
    BinaryPayloadInspection,
    EnviHeader,
    inspect_envi_binary,
    parse_envi_header,
)
from src.datasets.wheat_septoria_coordinates import parse_leaf_coordinate_csv

KNOWN_SENSOR_SPECS: Dict[str, Dict[str, int]] = {
    "VNIR": {"lines": 1370, "samples": 1024, "bands": 216, "header_offset": 3547136, "data_type": 12, "byte_order": 0},
    "SWIR": {"lines": 420, "samples": 320, "bands": 256, "header_offset": 1974272, "data_type": 12, "byte_order": 0},
}

_GROUP_FOLDER_RE = re.compile(r"^(\d{2})_([GD])$", re.IGNORECASE)
_SENSOR_DIR_RE = re.compile(r"^(\d{8})(VNIR|SWIR)$", re.IGNORECASE)


@dataclass(frozen=True)
class LeafMetadataEntry:
    """Metadata row parsed from Data_description.csv + VNIR/SWIR tables."""

    pot: int
    side: str
    leaf: int
    genotype: str
    treatment: str
    confidence_level: Optional[int]

    @property
    def leaf_id(self) -> str:
        return f"POT{self.pot:02d}_{self.side}_L{self.leaf}"

    @property
    def plant_id(self) -> str:
        return f"POT{self.pot:02d}_{self.side}"

    @property
    def canonical_label(self) -> Optional[str]:
        t = self.treatment.strip().lower()
        if t == "infected":
            return "infected"
        if t in ("non-infected", "non infected", "healthy", "control"):
            return "healthy"
        return None


@dataclass
class MetadataTablesBundle:
    """Parsed Wheat Septoria metadata CSV bundle with cross-table checks."""

    data_description_path: Optional[str]
    vnir_data_path: Optional[str]
    swir_data_path: Optional[str]
    leaf_metadata: Dict[Tuple[int, str, int], LeafMetadataEntry] = field(default_factory=dict)
    pot_info: Dict[int, Dict[str, str]] = field(default_factory=dict)
    expected_leaf_counts: Dict[Tuple[str, int, str, int], Any] = field(default_factory=dict)
    dpi_values: List[int] = field(default_factory=list)
    cross_table_warnings: List[str] = field(default_factory=list)


@dataclass
class LeafFileDiagnostic:
    """Integrity status for a single leaf coordinate CSV within an acquisition group."""

    leaf_num: int
    csv_path: str
    exists: bool
    is_valid: bool
    has_null_bytes: bool = False
    is_empty: bool = False
    pixel_count: int = 0
    duplicate_count: int = 0
    out_of_bounds_count: int = 0
    col_min: Optional[int] = None
    col_max: Optional[int] = None
    has_metadata: bool = False
    issue_code: str = ""
    error_message: str = ""


@dataclass
class GroupIntegrityRecord:
    """Comprehensive integrity summary for one (sensor, group_id) folder."""

    sensor: str
    group_id: str
    pot: int
    side: str
    folder_path: str
    acquisition_folder: str
    acquisition_date: Optional[str]
    dpi: Optional[int]
    folder_exists: bool
    has_hdr: bool
    has_binary: bool
    has_jpg: bool
    hdr_header: Optional[EnviHeader] = None
    binary_inspection: Optional[BinaryPayloadInspection] = None
    payload_status: str = "unknown"  # valid_non_zero, all_zero, partial_zero, truncated, missing_binary, missing_hdr, missing_folder
    expected_leaves_in_table: Optional[int] = None
    table_technical_na: bool = False
    leaf_diagnostics: List[LeafFileDiagnostic] = field(default_factory=list)
    misplaced_foreign_files: List[str] = field(default_factory=list)
    missing_metadata_leaves: List[int] = field(default_factory=list)
    is_clean: bool = False
    issues: List[str] = field(default_factory=list)


@dataclass
class WheatSeptoriaIntegrityReport:
    """Dataset-wide file, payload, metadata, and placement integrity report."""

    root_dir: str
    metadata_bundle: Optional[MetadataTablesBundle]
    sensor_folders: Dict[str, str] = field(default_factory=dict)
    groups: List[GroupIntegrityRecord] = field(default_factory=list)
    missing_groups: List[str] = field(default_factory=list)
    missing_hdr_groups: List[str] = field(default_factory=list)
    missing_binary_groups: List[str] = field(default_factory=list)
    truncated_binary_groups: List[str] = field(default_factory=list)
    all_zero_groups: List[str] = field(default_factory=list)
    partial_zero_groups: List[str] = field(default_factory=list)
    null_byte_csv_files: List[str] = field(default_factory=list)
    missing_annotation_csvs: List[str] = field(default_factory=list)
    duplicate_coord_csvs: List[str] = field(default_factory=list)
    out_of_bounds_csvs: List[str] = field(default_factory=list)
    missing_metadata_keys: List[str] = field(default_factory=list)
    misplaced_files: List[str] = field(default_factory=list)
    valid_clean_groups: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "total_groups_audited": len(self.groups),
            "valid_clean_groups": len(self.valid_clean_groups),
            "missing_groups": list(self.missing_groups),
            "missing_hdr_groups": list(self.missing_hdr_groups),
            "missing_binary_groups": list(self.missing_binary_groups),
            "truncated_binary_groups": list(self.truncated_binary_groups),
            "all_zero_groups": list(self.all_zero_groups),
            "partial_zero_groups": list(self.partial_zero_groups),
            "null_byte_csv_count": len(self.null_byte_csv_files),
            "missing_annotation_csv_count": len(self.missing_annotation_csvs),
            "duplicate_coord_csv_count": len(self.duplicate_coord_csvs),
            "out_of_bounds_csv_count": len(self.out_of_bounds_csvs),
            "missing_metadata_count": len(self.missing_metadata_keys),
            "misplaced_files": list(self.misplaced_files),
        }

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for g in self.groups:
            valid_csvs = sum(1 for ld in g.leaf_diagnostics if ld.is_valid)
            null_csvs = sum(1 for ld in g.leaf_diagnostics if ld.has_null_bytes)
            rows.append(
                {
                    "sensor": g.sensor,
                    "group_id": g.group_id,
                    "pot": g.pot,
                    "side": g.side,
                    "acquisition_date": g.acquisition_date or "",
                    "dpi": g.dpi,
                    "folder_exists": g.folder_exists,
                    "has_hdr": g.has_hdr,
                    "has_binary": g.has_binary,
                    "has_jpg": g.has_jpg,
                    "payload_status": g.payload_status,
                    "zero_lines": g.binary_inspection.zero_lines_count if g.binary_inspection else 0,
                    "expected_leaves": g.expected_leaves_in_table,
                    "valid_leaf_csvs": valid_csvs,
                    "null_byte_csvs": null_csvs,
                    "misplaced_foreign_files": "; ".join(g.misplaced_foreign_files),
                    "is_clean": g.is_clean,
                    "issues": "; ".join(g.issues),
                }
            )
        return pd.DataFrame(rows)


def _find_file(root: Path, filename: str) -> Optional[Path]:
    direct = root / filename
    if direct.exists() and direct.is_file():
        return direct
    matches = sorted(p for p in root.rglob(filename) if p.is_file())
    return matches[0] if matches else None


def _parse_data_description(path: Path) -> Dict[Tuple[int, str, int], LeafMetadataEntry]:
    lines = path.read_text(encoding="latin-1", errors="replace").splitlines()
    entries: Dict[Tuple[int, str, int], LeafMetadataEntry] = {}
    header_idx: Optional[int] = None
    for i, line in enumerate(lines[:10]):
        if "Pot" in line and "Side" in line and "Leaf" in line:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Unrecognized Data_description.csv header in '{path}'.")

    for line in lines[header_idx + 1 :]:
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 6 or not parts[0]:
            continue
        try:
            pot = int(parts[0])
            side = parts[1].upper()
            leaf = int(parts[2])
        except ValueError:
            continue
        genotype = parts[3]
        treatment = parts[4]
        try:
            conf: Optional[int] = int(parts[5]) if parts[5] else None
        except ValueError:
            conf = None
        entries[(pot, side, leaf)] = LeafMetadataEntry(
            pot=pot,
            side=side,
            leaf=leaf,
            genotype=genotype,
            treatment=treatment,
            confidence_level=conf,
        )
    return entries


def _parse_sensor_count_table(
    path: Path,
    sensor: str,
) -> Tuple[List[int], Dict[int, Dict[str, str]], Dict[Tuple[str, int, str, int], Any]]:
    lines = path.read_text(encoding="latin-1", errors="replace").splitlines()
    dpi_row_idx: Optional[int] = None
    for i, line in enumerate(lines[:10]):
        if "Date (dpi)" in line:
            dpi_row_idx = i
            break
    if dpi_row_idx is None or dpi_row_idx + 1 >= len(lines):
        raise ValueError(f"Could not locate 'Date (dpi)' header row in '{path}'.")

    dpi_tokens = lines[dpi_row_idx].split(";")
    side_tokens = lines[dpi_row_idx + 1].split(";")
    col_map: List[Tuple[int, int, str]] = []
    current_dpi: Optional[int] = None
    dpis_seen: List[int] = []

    for col_i in range(3, len(side_tokens)):
        d_tok = dpi_tokens[col_i].strip() if col_i < len(dpi_tokens) else ""
        if d_tok:
            try:
                current_dpi = int(d_tok)
                if current_dpi not in dpis_seen:
                    dpis_seen.append(current_dpi)
            except ValueError:
                pass
        s_raw = side_tokens[col_i].strip().upper()
        s_tok = s_raw.split()[0] if s_raw else ""
        if s_tok in ("G", "D") and current_dpi is not None:
            col_map.append((col_i, current_dpi, s_tok))

    pot_info: Dict[int, Dict[str, str]] = {}
    counts: Dict[Tuple[str, int, str, int], Any] = {}

    for line in lines[dpi_row_idx + 2 :]:
        parts = line.split(";")
        if len(parts) < 4:
            continue
        pot_str = parts[0].strip()
        if not pot_str or not pot_str.isdigit():
            continue
        pot = int(pot_str)
        pot_info[pot] = {"genotype": parts[1].strip(), "treatment": parts[2].strip()}
        for col_i, dpi_val, side in col_map:
            cell = parts[col_i].strip() if col_i < len(parts) else ""
            if cell == "":
                counts[(sensor, pot, side, dpi_val)] = None
            elif cell.upper() == "NA":
                counts[(sensor, pot, side, dpi_val)] = "NA"
            else:
                try:
                    counts[(sensor, pot, side, dpi_val)] = int(cell)
                except ValueError:
                    counts[(sensor, pot, side, dpi_val)] = cell

    return dpis_seen, pot_info, counts


def parse_wheat_septoria_metadata_tables(root_dir: str | Path) -> MetadataTablesBundle:
    """Discover and parse Data_description.csv, VNIR_data.csv, and SWIR_data.csv."""
    root = Path(root_dir)
    dd_path = _find_file(root, "Data_description.csv")
    vnir_path = _find_file(root, "VNIR_data.csv")
    swir_path = _find_file(root, "SWIR_data.csv")

    leaf_meta: Dict[Tuple[int, str, int], LeafMetadataEntry] = {}
    pot_info: Dict[int, Dict[str, str]] = {}
    expected_counts: Dict[Tuple[str, int, str, int], Any] = {}
    dpis: List[int] = []
    warnings: List[str] = []

    if dd_path is not None:
        leaf_meta = _parse_data_description(dd_path)
    else:
        warnings.append("Missing Data_description.csv metadata file.")

    for sensor, path_obj in (("VNIR", vnir_path), ("SWIR", swir_path)):
        if path_obj is None:
            warnings.append(f"Missing {sensor}_data.csv acquisition schedule file.")
            continue
        s_dpis, s_pots, s_counts = _parse_sensor_count_table(path_obj, sensor)
        if not dpis:
            dpis = s_dpis
        pot_info.update(s_pots)
        expected_counts.update(s_counts)

    # Cross-check genotype and treatment agreement between Data_description and VNIR/SWIR tables
    for (pot, _side, _leaf), entry in leaf_meta.items():
        if pot in pot_info:
            if entry.genotype != pot_info[pot]["genotype"] or entry.treatment != pot_info[pot]["treatment"]:
                warnings.append(
                    f"Metadata mismatch for Pot {pot:02d}: Data_description=({entry.genotype}, {entry.treatment}) "
                    f"vs table=({pot_info[pot]['genotype']}, {pot_info[pot]['treatment']})."
                )

    return MetadataTablesBundle(
        data_description_path=str(dd_path) if dd_path else None,
        vnir_data_path=str(vnir_path) if vnir_path else None,
        swir_data_path=str(swir_path) if swir_path else None,
        leaf_metadata=leaf_meta,
        pot_info=pot_info,
        expected_leaf_counts=expected_counts,
        dpi_values=dpis,
        cross_table_warnings=warnings,
    )


def _discover_sensor_folders(root: Path) -> List[Tuple[str, Optional[str], Path]]:
    """Find VNIR/SWIR acquisition folders (e.g., 20210311VNIR, 20210311SWIR)."""
    found: List[Tuple[str, Optional[str], Path]] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        m = _SENSOR_DIR_RE.match(p.name)
        if m:
            d_raw, sensor = m.group(1), m.group(2).upper()
            iso_date = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
            found.append((sensor, iso_date, p))
        elif p.name.upper() in ("VNIR", "SWIR"):
            found.append((p.name.upper(), None, p))
    return found


def _expected_groups_for_folder(
    sensor: str,
    folder: Path,
    meta: MetadataTablesBundle,
    dpi: Optional[int],
) -> List[str]:
    """Build expected Pot_Side list from metadata count table + any directories on disk."""
    keys: List[Tuple[int, str]] = []
    if dpi is not None and meta.expected_leaf_counts:
        for (s, pot, side, d_val), cnt in meta.expected_leaf_counts.items():
            if s == sensor and d_val == dpi and cnt is not None:
                keys.append((pot, side))
    for sub in folder.iterdir():
        if sub.is_dir():
            m = _GROUP_FOLDER_RE.match(sub.name)
            if m:
                pair = (int(m.group(1)), m.group(2).upper())
                if pair not in keys:
                    keys.append(pair)
    keys.sort(key=lambda x: (x[0], 0 if x[1] == "G" else 1))
    return [f"{pot:02d}_{side}" for pot, side in keys]


def _synthetic_fallback_header(sensor: str, hdr_path: Path) -> EnviHeader:
    spec = KNOWN_SENSOR_SPECS[sensor]
    return EnviHeader(
        hdr_path=str(hdr_path),
        samples=spec["samples"],
        lines=spec["lines"],
        bands=spec["bands"],
        data_type=spec["data_type"],
        interleave="bil",
        header_offset=spec["header_offset"],
        byte_order=spec["byte_order"],
    )


def audit_wheat_septoria_integrity(
    root_dir: str | Path,
    scan_binary_payloads: bool = True,
    dpi: Optional[int] = -1,
    folder_filter: Optional[Sequence[str]] = None,
    date_dpi_map: Optional[Dict[str, int]] = None,
) -> WheatSeptoriaIntegrityReport:
    """Run exhaustive file, header, binary, CSV, metadata, and placement audit."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Wheat Septoria root directory not found: {root}")

    meta = parse_wheat_septoria_metadata_tables(root)
    sensor_folders = _discover_sensor_folders(root)
    if folder_filter is not None:
        allowed = set(folder_filter)
        sensor_folders = [sf for sf in sensor_folders if sf[2].name in allowed]

    report = WheatSeptoriaIntegrityReport(
        root_dir=str(root),
        metadata_bundle=meta,
        sensor_folders={f"{s}:{p.name}": str(p) for s, _, p in sensor_folders},
    )
    if meta.cross_table_warnings:
        report.notes.extend(meta.cross_table_warnings)

    for sensor, acq_date_folder, s_dir in sensor_folders:
        eff_dpi = (
            date_dpi_map.get(acq_date_folder, dpi)
            if (date_dpi_map is not None and acq_date_folder is not None)
            else dpi
        )
        group_ids = _expected_groups_for_folder(sensor, s_dir, meta, dpi=eff_dpi)
        for gid in group_ids:
            pot = int(gid[:2])
            side = gid[3].upper()
            g_dir = s_dir / gid
            qual_id = f"{sensor}:{gid}"

            raw_exp = meta.expected_leaf_counts.get((sensor, pot, side, eff_dpi)) if eff_dpi is not None else None
            tech_na = raw_exp == "NA"
            exp_leaves = int(raw_exp) if isinstance(raw_exp, int) else None

            if not g_dir.exists() or not g_dir.is_dir():
                rec = GroupIntegrityRecord(
                    sensor=sensor,
                    group_id=gid,
                    pot=pot,
                    side=side,
                    folder_path=str(g_dir),
                    acquisition_folder=s_dir.name,
                    acquisition_date=acq_date_folder,
                    dpi=eff_dpi,
                    folder_exists=False,
                    has_hdr=False,
                    has_binary=False,
                    has_jpg=False,
                    payload_status="missing_folder",
                    expected_leaves_in_table=exp_leaves,
                    table_technical_na=tech_na,
                    is_clean=False,
                    issues=["Missing group directory"],
                )
                report.groups.append(rec)
                report.missing_groups.append(qual_id)
                continue

            hdr_path = g_dir / f"{gid}.hdr"
            bin_path = g_dir / f"{gid}.hyspex"
            jpg_path = g_dir / f"{gid}.jpg"
            has_hdr = hdr_path.exists() and hdr_path.is_file()
            has_bin = bin_path.exists() and bin_path.is_file()
            has_jpg = jpg_path.exists() and jpg_path.is_file()

            issues: List[str] = []
            hdr_obj: Optional[EnviHeader] = None
            if has_hdr:
                try:
                    hdr_obj = parse_envi_header(hdr_path)
                except Exception as exc:
                    issues.append(f"Corrupt .hdr ({exc})")
            else:
                issues.append("Missing .hdr file")
                report.missing_hdr_groups.append(qual_id)

            bin_insp: Optional[BinaryPayloadInspection] = None
            if not has_bin:
                payload_status = "missing_binary"
                issues.append("Missing .hyspex binary")
                report.missing_binary_groups.append(qual_id)
            else:
                probe_hdr = hdr_obj if hdr_obj is not None else _synthetic_fallback_header(sensor, hdr_path)
                bin_insp = inspect_envi_binary(bin_path, probe_hdr, scan_zero_lines=scan_binary_payloads)
                if bin_insp.is_truncated:
                    payload_status = "truncated"
                    issues.append(bin_insp.error_message)
                    report.truncated_binary_groups.append(qual_id)
                elif bin_insp.is_all_zero:
                    payload_status = "all_zero"
                    issues.append(f"All-zero binary payload ({bin_insp.zero_lines_count}/{bin_insp.total_lines} lines zero)")
                    report.all_zero_groups.append(qual_id)
                elif bin_insp.is_partial_zero:
                    payload_status = "partial_zero"
                    issues.append(f"Partial zero-filled lines ({bin_insp.zero_lines_count}/{bin_insp.total_lines} lines zero)")
                    report.partial_zero_groups.append(qual_id)
                elif not has_hdr:
                    payload_status = "missing_hdr"
                else:
                    payload_status = "valid_non_zero"

            # Check misplaced files belonging to another group_id inside g_dir
            foreign: List[str] = []
            for entry in sorted(g_dir.iterdir()):
                if not entry.is_file():
                    continue
                name = entry.name
                if not (name.startswith(f"{gid}.") or name.startswith(f"{gid}_leaf")):
                    foreign.append(name)
                    report.misplaced_files.append(f"{sensor}/{gid}/{name}")
            if foreign:
                issues.append(f"Misplaced foreign file(s): {foreign}")

            # Check leaf annotation CSVs actually present + count discrepancy vs metadata table
            max_rows = hdr_obj.lines if hdr_obj else KNOWN_SENSOR_SPECS[sensor]["lines"]
            exp_ann_cols = 781 if sensor == "VNIR" else 307
            leaf_diags: List[LeafFileDiagnostic] = []
            missing_meta_leaves: List[int] = []
            actual_csv_map: Dict[int, Path] = {}
            for f in sorted(g_dir.glob(f"{gid}_leaf*.csv")):
                m_l = re.search(r"_leaf(\d+)\.csv$", f.name, re.IGNORECASE)
                if m_l:
                    actual_csv_map[int(m_l.group(1))] = f

            for lnum in sorted(actual_csv_map.keys()):
                csv_p = actual_csv_map[lnum]
                has_meta_key = (pot, side, lnum) in meta.leaf_metadata
                if not has_meta_key:
                    missing_meta_leaves.append(lnum)
                    report.missing_metadata_keys.append(f"{qual_id}_leaf{lnum}")

                parsed = parse_leaf_coordinate_csv(
                    csv_p, expected_max_row=max_rows, expected_max_col=exp_ann_cols
                )
                code = ""
                if parsed.has_null_bytes:
                    code = "null_byte_csv"
                    report.null_byte_csv_files.append(f"{qual_id}/{csv_p.name}")
                    issues.append(f"Null-byte corrupt CSV: {csv_p.name}")
                elif parsed.is_empty:
                    code = "empty_csv"
                    issues.append(f"Empty CSV: {csv_p.name}")
                elif parsed.out_of_annotation_bounds_count > 0:
                    code = "out_of_bounds"
                    report.out_of_bounds_csvs.append(f"{qual_id}/{csv_p.name}")
                    issues.append(f"Out-of-bounds coords in {csv_p.name}: {parsed.out_of_annotation_bounds_count}")
                if parsed.duplicate_count > 0:
                    report.duplicate_coord_csvs.append(f"{qual_id}/{csv_p.name}")
                    issues.append(f"Duplicate coords in {csv_p.name}: {parsed.duplicate_count}")

                leaf_diags.append(
                    LeafFileDiagnostic(
                        leaf_num=lnum,
                        csv_path=str(csv_p),
                        exists=True,
                        is_valid=parsed.is_valid and has_meta_key,
                        has_null_bytes=parsed.has_null_bytes,
                        is_empty=parsed.is_empty,
                        pixel_count=int(len(parsed.original_coords)),
                        duplicate_count=parsed.duplicate_count,
                        out_of_bounds_count=parsed.out_of_annotation_bounds_count,
                        col_min=parsed.annotation_col_min,
                        col_max=parsed.annotation_col_max,
                        has_metadata=has_meta_key,
                        issue_code=code,
                        error_message=parsed.error_message,
                    )
                )

            if exp_leaves is not None and len(actual_csv_map) < exp_leaves:
                missing_cnt = exp_leaves - len(actual_csv_map)
                report.missing_annotation_csvs.append(f"{qual_id} (missing {missing_cnt} of {exp_leaves})")
                issues.append(f"Missing {missing_cnt} expected annotation CSV(s) (found {len(actual_csv_map)}/{exp_leaves})")
            elif exp_leaves is not None:
                valid_cnt = sum(1 for ld in leaf_diags if ld.is_valid)
                if valid_cnt < exp_leaves:
                    issues.append(f"Valid leaf CSV count ({valid_cnt}) < expected ({exp_leaves})")

            # Misplaced foreign files in an otherwise valid host (e.g. VNIR/31_G, SWIR/18_G)
            # are flagged in issues/misplaced_files, while own cube cleanliness tracks own payload+CSVs.
            own_payload_ok = payload_status == "valid_non_zero" and has_hdr
            own_csvs_ok = len(leaf_diags) > 0 and all(ld.is_valid for ld in leaf_diags)
            if exp_leaves is not None:
                own_csvs_ok = own_csvs_ok and sum(1 for ld in leaf_diags if ld.is_valid) >= exp_leaves
            is_clean = own_payload_ok and own_csvs_ok and len(missing_meta_leaves) == 0
            if is_clean:
                report.valid_clean_groups.append(qual_id)

            hdr_date = hdr_obj.acquisition_date if hdr_obj and hdr_obj.acquisition_date else acq_date_folder
            report.groups.append(
                GroupIntegrityRecord(
                    sensor=sensor,
                    group_id=gid,
                    pot=pot,
                    side=side,
                    folder_path=str(g_dir),
                    acquisition_folder=s_dir.name,
                    acquisition_date=hdr_date,
                    dpi=eff_dpi,
                    folder_exists=True,
                    has_hdr=has_hdr,
                    has_binary=has_bin,
                    has_jpg=has_jpg,
                    hdr_header=hdr_obj,
                    binary_inspection=bin_insp,
                    payload_status=payload_status,
                    expected_leaves_in_table=exp_leaves,
                    table_technical_na=tech_na,
                    leaf_diagnostics=leaf_diags,
                    misplaced_foreign_files=foreign,
                    missing_metadata_leaves=missing_meta_leaves,
                    is_clean=is_clean,
                    issues=issues,
                )
            )

    return report
