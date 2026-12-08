"""
Wheat Septoria Leaf ROI Coordinate Parsing, Sensor Transform Config & QC (Task 6.1).

Strictly distinguishes:
    1. Original CSV annotation coordinates (col0, col1), preserved unchanged.
    2. Transformed native-cube coordinates (cube_row, cube_col).
    3. Valid extracted pixel coordinates after QC, bounds checking, and interior erosion.

Audit provenance:
    - VNIR: cube_row = col0 - 1; cube_col = (col1 - 1) + dc; unflipped; 781-px crop
      inside 1024-sample cube; empirical geometric dc spans ~95..120 px (PARTIALLY_VERIFIED).
    - SWIR: cube_row = col0 - 1; cube_col = (320 - col1) + dc; flipped; 307-px crop
      inside 320-sample cube; candidate dc spans -13..0 px (PARTIALLY_VERIFIED).

Policy:
    - Never silently assume a single universal fixed crop offset.
    - Support a conservative diagnostic_only registration mode by default.
    - Never export labelled pixel samples from unresolved or QC-failed mappings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class VerificationStatus(str, Enum):
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    AMBIGUOUS = "AMBIGUOUS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNRESOLVED = "UNRESOLVED"
    QC_FAILED = "QC_FAILED"


class CoordinateTransformMode(str, Enum):
    DIAGNOSTIC_ONLY = "diagnostic_only"
    PER_IMAGE_GEOMETRIC_FIT = "per_image_geometric_fit"
    EXPLICIT_FIXED = "explicit_fixed"


@dataclass(frozen=True)
class CoordinateTransformConfig:
    """Explicit, sensor-specific coordinate transform & QC policy."""

    sensor: str
    native_height: int
    native_width: int
    expected_annotation_width: int
    row_offset: int = -1
    horizontal_flip: bool = False
    mode: CoordinateTransformMode = CoordinateTransformMode.DIAGNOSTIC_ONLY
    dc_range: Tuple[int, int] = (0, 0)
    fixed_dc: Optional[int] = None
    verification_status: VerificationStatus = VerificationStatus.PARTIALLY_VERIFIED
    trim_margin_x_px: int = 15
    erode_margin_y_px: int = 1
    max_rmse_y_px: float = 1.5
    min_corr_y: float = 0.70
    min_valid_fraction: float = 0.85
    allow_labelled_pixel_export: bool = False
    # Task 6.2 independent fit-vs-validation and contamination readiness settings
    require_independent_validation: bool = False
    min_fit_landmarks: int = 200
    min_val_landmarks: int = 120
    min_fit_ambiguity_delta_px: float = 0.15
    min_val_y_std_px: float = 3.0
    max_val_rmse_px: float = 1.25
    max_val_max_error_px: float = 4.0
    max_fit_val_dc_gap_px: int = 12
    ambiguity_shift_margin_px: int = 10
    min_extracted_pixels: int = 500
    max_bg_contamination_frac: float = 0.05
    min_adjacent_leaf_gap_px: int = 5

    def __post_init__(self) -> None:
        if self.mode == CoordinateTransformMode.EXPLICIT_FIXED and self.fixed_dc is None:
            raise ValueError(
                f"{self.sensor} transform mode 'explicit_fixed' requires an explicit integer 'fixed_dc'; "
                "silent fixed offsets are prohibited."
            )
        if self.dc_range[0] > self.dc_range[1]:
            raise ValueError(f"Invalid dc_range {self.dc_range}: min > max.")
        # Never allow partially verified configs to mark verification_status as VERIFIED
        st_str = (
            self.verification_status.value
            if hasattr(self.verification_status, "value")
            else str(self.verification_status)
        )
        if st_str == "VERIFIED":
            raise ValueError("Crop offsets are undocumented; cannot assert VERIFIED status.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor": self.sensor,
            "native_height": self.native_height,
            "native_width": self.native_width,
            "expected_annotation_width": self.expected_annotation_width,
            "row_offset": self.row_offset,
            "horizontal_flip": self.horizontal_flip,
            "mode": self.mode.value,
            "dc_range": list(self.dc_range),
            "fixed_dc": self.fixed_dc,
            "verification_status": self.verification_status.value,
            "trim_margin_x_px": self.trim_margin_x_px,
            "erode_margin_y_px": self.erode_margin_y_px,
            "max_rmse_y_px": self.max_rmse_y_px,
            "min_corr_y": self.min_corr_y,
            "min_valid_fraction": self.min_valid_fraction,
            "allow_labelled_pixel_export": self.allow_labelled_pixel_export,
            "require_independent_validation": self.require_independent_validation,
        }


def create_vnir_transform_config(
    mode: CoordinateTransformMode = CoordinateTransformMode.DIAGNOSTIC_ONLY,
    fixed_dc: Optional[int] = None,
    dc_range: Tuple[int, int] = (90, 125),
    allow_labelled_pixel_export: bool = False,
    require_independent_validation: bool = False,
) -> CoordinateTransformConfig:
    """Create separate explicit VNIR transformation configuration (unflipped, dc ~95-120 px)."""
    return CoordinateTransformConfig(
        sensor="VNIR",
        native_height=1370,
        native_width=1024,
        expected_annotation_width=781,
        row_offset=-1,
        horizontal_flip=False,
        mode=mode,
        dc_range=dc_range,
        fixed_dc=fixed_dc,
        verification_status=VerificationStatus.PARTIALLY_VERIFIED,
        trim_margin_x_px=20,
        erode_margin_y_px=2,
        max_rmse_y_px=1.5,
        min_corr_y=0.70,
        min_valid_fraction=0.85,
        allow_labelled_pixel_export=allow_labelled_pixel_export,
        require_independent_validation=require_independent_validation,
        min_fit_landmarks=300,
        min_val_landmarks=200,
        min_fit_ambiguity_delta_px=0.12,
        min_val_y_std_px=3.0,
        max_val_rmse_px=1.25,
        max_val_max_error_px=4.5,
        max_fit_val_dc_gap_px=12,
        ambiguity_shift_margin_px=10,
        min_extracted_pixels=500,
        max_bg_contamination_frac=0.05,
        min_adjacent_leaf_gap_px=5,
    )


def create_swir_transform_config(
    mode: CoordinateTransformMode = CoordinateTransformMode.DIAGNOSTIC_ONLY,
    fixed_dc: Optional[int] = None,
    dc_range: Tuple[int, int] = (-13, 0),
    allow_labelled_pixel_export: bool = False,
    require_independent_validation: bool = False,
) -> CoordinateTransformConfig:
    """Create separate explicit SWIR transformation configuration (flipped, dc ~ -13..0 px)."""
    return CoordinateTransformConfig(
        sensor="SWIR",
        native_height=420,
        native_width=320,
        expected_annotation_width=307,
        row_offset=-1,
        horizontal_flip=True,
        mode=mode,
        dc_range=dc_range,
        fixed_dc=fixed_dc,
        verification_status=VerificationStatus.PARTIALLY_VERIFIED,
        trim_margin_x_px=15,
        erode_margin_y_px=1,
        max_rmse_y_px=2.0,
        min_corr_y=0.65,
        min_valid_fraction=0.85,
        allow_labelled_pixel_export=allow_labelled_pixel_export,
        require_independent_validation=require_independent_validation,
        min_fit_landmarks=150,
        min_val_landmarks=100,
        min_fit_ambiguity_delta_px=0.10,
        min_val_y_std_px=1.8,
        max_val_rmse_px=1.50,
        max_val_max_error_px=3.5,
        max_fit_val_dc_gap_px=5,
        ambiguity_shift_margin_px=5,
        min_extracted_pixels=100,
        max_bg_contamination_frac=0.05,
        min_adjacent_leaf_gap_px=2,
    )


@dataclass
class ParsedLeafCSV:
    """Raw parsed leaf ROI CSV preserving original untouched coordinates and quality checks."""

    csv_path: str
    exists: bool
    is_valid: bool
    has_null_bytes: bool = False
    is_empty: bool = False
    original_coords: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    duplicate_count: int = 0
    out_of_annotation_bounds_count: int = 0
    annotation_row_min: Optional[int] = None
    annotation_row_max: Optional[int] = None
    annotation_col_min: Optional[int] = None
    annotation_col_max: Optional[int] = None
    error_message: str = ""


@dataclass
class LeafCoordinateMappingResult:
    """Explicit separation of original, transformed, and valid extracted coordinates."""

    csv_path: str
    sensor: str
    original_coords: np.ndarray
    transformed_coords: Optional[np.ndarray]
    valid_extracted_coords: np.ndarray
    transform_config: Dict[str, Any]
    applied_dc: Optional[int]
    dc_source: str
    residual_rmse_px: Optional[float]
    centerline_corr_y: Optional[float]
    in_bounds_fraction: float
    verification_status: VerificationStatus
    qc_passed: bool
    pixel_extraction_allowed: bool
    rejection_reason: str = ""

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "csv_path": self.csv_path,
            "sensor": self.sensor,
            "original_pixel_count": int(len(self.original_coords)),
            "transformed_pixel_count": int(len(self.transformed_coords))
            if self.transformed_coords is not None
            else 0,
            "valid_extracted_pixel_count": int(len(self.valid_extracted_coords)),
            "applied_dc": self.applied_dc,
            "dc_source": self.dc_source,
            "residual_rmse_px": self.residual_rmse_px,
            "centerline_corr_y": self.centerline_corr_y,
            "in_bounds_fraction": round(self.in_bounds_fraction, 4),
            "verification_status": self.verification_status.value,
            "qc_passed": self.qc_passed,
            "pixel_extraction_allowed": self.pixel_extraction_allowed,
            "rejection_reason": self.rejection_reason,
            "transform_config": self.transform_config,
        }


def parse_leaf_coordinate_csv(
    csv_path: str | Path,
    expected_max_row: Optional[int] = None,
    expected_max_col: Optional[int] = None,
) -> ParsedLeafCSV:
    """Parse leaf coordinate CSV strictly, preserving raw coordinates and flagging corruption."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        return ParsedLeafCSV(
            csv_path=str(path),
            exists=False,
            is_valid=False,
            error_message=f"Annotation CSV file not found: {path}",
        )

    raw_bytes = path.read_bytes()
    if len(raw_bytes) == 0:
        return ParsedLeafCSV(
            csv_path=str(path),
            exists=True,
            is_valid=False,
            is_empty=True,
            error_message=f"Annotation CSV file is empty (0 bytes): {path.name}",
        )

    if b"\x00" in raw_bytes:
        return ParsedLeafCSV(
            csv_path=str(path),
            exists=True,
            is_valid=False,
            has_null_bytes=True,
            error_message=f"Annotation CSV contains null bytes (corrupt payload): {path.name}",
        )

    text = raw_bytes.decode("utf-8", errors="replace")
    parsed_rows: List[Tuple[int, int]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(",")
        if len(parts) < 2:
            continue
        try:
            r = int(float(parts[0].strip()))
            c = int(float(parts[1].strip()))
        except ValueError:
            continue
        parsed_rows.append((r, c))

    if not parsed_rows:
        return ParsedLeafCSV(
            csv_path=str(path),
            exists=True,
            is_valid=False,
            is_empty=True,
            error_message=f"Annotation CSV contains no parseable integer coordinate rows: {path.name}",
        )

    coords = np.asarray(parsed_rows, dtype=np.int32)
    # Count exact duplicate (col0, col1) coordinate pairs without modifying raw coords
    unique_coords = np.unique(coords, axis=0)
    dup_count = int(len(coords) - len(unique_coords))

    oob_mask = (coords[:, 0] < 1) | (coords[:, 1] < 1)
    if expected_max_row is not None:
        oob_mask |= coords[:, 0] > int(expected_max_row)
    if expected_max_col is not None:
        oob_mask |= coords[:, 1] > int(expected_max_col)
    oob_count = int(np.count_nonzero(oob_mask))

    return ParsedLeafCSV(
        csv_path=str(path),
        exists=True,
        is_valid=(oob_count == 0),
        original_coords=coords,
        duplicate_count=dup_count,
        out_of_annotation_bounds_count=oob_count,
        annotation_row_min=int(coords[:, 0].min()),
        annotation_row_max=int(coords[:, 0].max()),
        annotation_col_min=int(coords[:, 1].min()),
        annotation_col_max=int(coords[:, 1].max()),
        error_message=(
            f"{oob_count} out-of-bounds annotation coordinate(s) in {path.name}"
            if oob_count > 0
            else ""
        ),
    )


def apply_coordinate_transform(
    original_coords: np.ndarray,
    config: CoordinateTransformConfig,
    dc: int,
) -> np.ndarray:
    """Map raw (col0, col1) CSV coords to (cube_row, cube_col) without altering input."""
    if original_coords.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    col0 = original_coords[:, 0].astype(np.int32)
    col1 = original_coords[:, 1].astype(np.int32)
    cube_row = col0 + int(config.row_offset)
    if config.horizontal_flip:
        cube_col = int(config.native_width) - col1 + int(dc)
    else:
        cube_col = (col1 - 1) + int(dc)
    return np.column_stack([cube_row, cube_col]).astype(np.int32)


def _otsu_gray_threshold(values: np.ndarray) -> float:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 0.0
    lo, hi = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.0))
    if hi <= lo:
        return lo
    hist, edges = np.histogram(np.clip(vals, lo, hi), bins=256, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(centers[int(np.argmax(between))])


def _extract_broadband_leaf_centerline(
    gray_img: np.ndarray,
    r_min_0b: int,
    r_max_0b: int,
    pad_rows: int,
    min_width: int,
) -> np.ndarray:
    """Extract NDVI-independent leaf centerline y_phys(x) across native width."""
    h, w = gray_img.shape
    y0 = max(0, r_min_0b - pad_rows)
    y1 = min(h, r_max_0b + pad_rows + 1)
    strip = gray_img[y0:y1, :]
    if strip.shape[0] < 3:
        return np.full(w, np.nan, dtype=np.float64)

    border = np.concatenate([strip[: min(4, strip.shape[0]), :], strip[-min(4, strip.shape[0]) :, :]], axis=0)
    bg_med = float(np.median(border))
    thr = max(_otsu_gray_threshold(strip), bg_med * 1.35)
    mask = strip > thr
    y_phys = np.full(w, np.nan, dtype=np.float64)
    strip_mid = 0.5 * (y1 - y0)

    for x in range(w):
        ys = np.where(mask[:, x])[0]
        if ys.size < min_width:
            continue
        splits = np.where(np.diff(ys) > 2)[0] + 1
        runs = np.split(ys, splits)
        best = max(runs, key=lambda r: (len(r) >= min_width, -abs(np.mean(r) - strip_mid), len(r)))
        if len(best) < min_width or (best[0] == 0 and best[-1] == (y1 - y0 - 1)):
            continue
        weights = np.maximum(strip[best, x] - bg_med, 1e-6)
        y_phys[x] = y0 + float(np.sum(best * weights) / np.sum(weights))
    return y_phys


def _extract_csv_centerline(original_coords: np.ndarray, row_offset: int, min_count: int) -> Tuple[np.ndarray, np.ndarray]:
    col1 = original_coords[:, 1]
    rows_0b = (original_coords[:, 0] + int(row_offset)).astype(np.float64)
    c_min, c_max = int(col1.min()), int(col1.max())
    cols = np.arange(c_min, c_max + 1, dtype=np.int32)
    y_csv = np.full(cols.shape, np.nan, dtype=np.float64)
    order = np.argsort(col1)
    c_sorted = col1[order]
    r_sorted = rows_0b[order]
    uniq_c, starts = np.unique(c_sorted, return_index=True)
    for uc, rs in zip(uniq_c, np.split(r_sorted, starts[1:])):
        if rs.size >= min_count:
            y_csv[int(uc - c_min)] = float(np.mean(rs))
    return cols, y_csv


def _evaluate_leaf_fit(
    gray_img: np.ndarray,
    parsed_leaves: Sequence[ParsedLeafCSV],
    config: CoordinateTransformConfig,
    candidate_dcs: Sequence[int],
) -> Tuple[Optional[int], Optional[float], Optional[float]]:
    """Evaluate broadband geometric centerline RMSE_y and corr_y over candidate dc values."""
    valid_leaves = [p for p in parsed_leaves if p.is_valid and p.original_coords.size > 0]
    if not valid_leaves:
        return None, None, None

    is_swir = config.sensor.upper() == "SWIR"
    pad_rows = 5 if is_swir else 14
    min_w = 1 if is_swir else 3
    min_cnt = 1 if is_swir else 2

    leaf_pairs = []
    for p in valid_leaves:
        r0 = max(0, int(p.original_coords[:, 0].min() + config.row_offset))
        r1 = min(config.native_height - 1, int(p.original_coords[:, 0].max() + config.row_offset))
        y_phys = _extract_broadband_leaf_centerline(gray_img, r0, r1, pad_rows=pad_rows, min_width=min_w)
        cols, y_csv = _extract_csv_centerline(p.original_coords, config.row_offset, min_count=min_cnt)
        leaf_pairs.append((cols, y_csv, y_phys))

    best_dc: Optional[int] = None
    best_rmse = float("inf")
    best_corr: Optional[float] = None

    for dc in candidate_dcs:
        sq_errs: List[float] = []
        corrs: List[float] = []
        overlaps: List[float] = []
        for cols, y_csv, y_phys in leaf_pairs:
            ok_c = np.isfinite(y_csv)
            if not np.any(ok_c):
                continue
            xs = (config.native_width - cols + dc) if config.horizontal_flip else ((cols - 1) + dc)
            inb = (xs >= 0) & (xs < config.native_width) & ok_c
            if np.sum(inb) < max(5, int(0.5 * np.sum(ok_c))):
                continue
            yp = y_phys[xs[inb]]
            yc = y_csv[inb]
            both = np.isfinite(yp)
            overlaps.append(float(np.sum(both)) / float(np.sum(inb)))
            if np.sum(both) < 5:
                continue
            dy = yc[both] - yp[both]
            sq_errs.append(float(np.mean(dy ** 2)))
            if np.std(yc[both]) > 0.25 and np.std(yp[both]) > 0.25:
                corrs.append(float(np.corrcoef(yc[both], yp[both])[0, 1]))

        if not sq_errs or (overlaps and float(np.mean(overlaps)) < 0.70):
            continue
        grp_rmse = float(np.sqrt(np.mean(sq_errs)))
        if grp_rmse < best_rmse:
            best_rmse = grp_rmse
            best_dc = int(dc)
            best_corr = float(np.mean(corrs)) if corrs else None

    if best_dc is None or not np.isfinite(best_rmse):
        return None, None, None
    return best_dc, round(best_rmse, 4), (round(best_corr, 4) if best_corr is not None else None)


def _extract_valid_interior_pixels(
    original_coords: np.ndarray,
    transformed_coords: np.ndarray,
    config: CoordinateTransformConfig,
) -> np.ndarray:
    """Filter transformed coordinates to native cube bounds + safe interior margin."""
    if transformed_coords.size == 0:
        return np.empty((0, 2), dtype=np.int32)

    r = transformed_coords[:, 0]
    c = transformed_coords[:, 1]
    in_bounds = (
        (r >= 0)
        & (r < config.native_height)
        & (c >= 0)
        & (c < config.native_width)
    )
    if config.trim_margin_x_px > 0 and original_coords.size > 0:
        cmin = int(original_coords[:, 1].min()) + config.trim_margin_x_px
        cmax = int(original_coords[:, 1].max()) - config.trim_margin_x_px
        if cmin <= cmax:
            in_bounds &= (original_coords[:, 1] >= cmin) & (original_coords[:, 1] <= cmax)

    pts = transformed_coords[in_bounds]
    if pts.size == 0 or config.erode_margin_y_px <= 0:
        return np.unique(pts, axis=0) if pts.size > 0 else np.empty((0, 2), dtype=np.int32)

    # Vertical interior erosion per native column
    margin = int(config.erode_margin_y_px)
    order = np.argsort(pts[:, 1])
    pts_s = pts[order]
    uniq_c, starts = np.unique(pts_s[:, 1], return_index=True)
    kept: List[np.ndarray] = []
    for grp in np.split(pts_s, starts[1:]):
        r_min, r_max = int(grp[:, 0].min()), int(grp[:, 0].max())
        interior = grp[(grp[:, 0] >= r_min + margin) & (grp[:, 0] <= r_max - margin)]
        if interior.size > 0:
            kept.append(interior)
    if not kept:
        return np.empty((0, 2), dtype=np.int32)
    return np.unique(np.vstack(kept), axis=0)


def map_group_leaf_coordinates(
    parsed_leaves: Sequence[ParsedLeafCSV],
    config: CoordinateTransformConfig,
    cube_array: Optional[np.ndarray] = None,
) -> List[LeafCoordinateMappingResult]:
    """Map parsed leaf CSVs according to explicit transform config & strict QC.

    Preserves raw original coordinates regardless of mode. When mode is
    diagnostic_only, refuses to assume dc or generate valid extracted pixels.
    """
    cfg_dict = config.to_dict()

    if config.mode == CoordinateTransformMode.DIAGNOSTIC_ONLY:
        results: List[LeafCoordinateMappingResult] = []
        for parsed in parsed_leaves:
            results.append(
                LeafCoordinateMappingResult(
                    csv_path=parsed.csv_path,
                    sensor=config.sensor,
                    original_coords=parsed.original_coords.copy(),
                    transformed_coords=None,
                    valid_extracted_coords=np.empty((0, 2), dtype=np.int32),
                    transform_config=cfg_dict,
                    applied_dc=None,
                    dc_source="diagnostic_only_uncalibrated",
                    residual_rmse_px=None,
                    centerline_corr_y=None,
                    in_bounds_fraction=0.0,
                    verification_status=VerificationStatus.PARTIALLY_VERIFIED,
                    qc_passed=False,
                    pixel_extraction_allowed=False,
                    rejection_reason=(
                        "Diagnostic-only mode: crop offset dc is PARTIALLY_VERIFIED; "
                        "pixel-level label export disabled until explicit offset/QC registration."
                    ),
                )
            )
        return results

    # Resolve applied dc and optional geometric fit quality metrics
    gray_img: Optional[np.ndarray]
    if cube_array is None:
        gray_img = None
    elif cube_array.ndim == 2:
        gray_img = cube_array.astype(np.float64)
    else:
        gray_img = cube_array.mean(axis=2, dtype=np.float64)

    if config.mode == CoordinateTransformMode.EXPLICIT_FIXED:
        assert config.fixed_dc is not None
        applied_dc: Optional[int] = int(config.fixed_dc)
        dc_source = "explicit_fixed_config"
        if gray_img is not None:
            _, rmse_px, corr_y = _evaluate_leaf_fit(gray_img, parsed_leaves, config, [applied_dc])
        else:
            rmse_px, corr_y = None, None
    else:  # PER_IMAGE_GEOMETRIC_FIT
        if gray_img is None:
            return [
                LeafCoordinateMappingResult(
                    csv_path=p.csv_path,
                    sensor=config.sensor,
                    original_coords=p.original_coords.copy(),
                    transformed_coords=None,
                    valid_extracted_coords=np.empty((0, 2), dtype=np.int32),
                    transform_config=cfg_dict,
                    applied_dc=None,
                    dc_source="per_image_geometric_fit_missing_cube",
                    residual_rmse_px=None,
                    centerline_corr_y=None,
                    in_bounds_fraction=0.0,
                    verification_status=VerificationStatus.UNRESOLVED,
                    qc_passed=False,
                    pixel_extraction_allowed=False,
                    rejection_reason="Cannot perform per-image geometric registration without cube array.",
                )
                for p in parsed_leaves
            ]
        if config.mode == CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT and config.require_independent_validation:
            reg = evaluate_independent_group_registration(
                [(idx + 1, p) for idx, p in enumerate(parsed_leaves)],
                config,
                gray_img,
            )
            return _map_from_independent_registration(parsed_leaves, config, reg)

        cand = range(int(config.dc_range[0]), int(config.dc_range[1]) + 1)
        applied_dc, rmse_px, corr_y = _evaluate_leaf_fit(gray_img, parsed_leaves, config, cand)
        dc_source = "per_image_geometric_fit"

    results = []
    for parsed in parsed_leaves:
        if not parsed.is_valid or parsed.original_coords.size == 0 or applied_dc is None:
            results.append(
                LeafCoordinateMappingResult(
                    csv_path=parsed.csv_path,
                    sensor=config.sensor,
                    original_coords=parsed.original_coords.copy(),
                    transformed_coords=None,
                    valid_extracted_coords=np.empty((0, 2), dtype=np.int32),
                    transform_config=cfg_dict,
                    applied_dc=applied_dc,
                    dc_source=dc_source,
                    residual_rmse_px=rmse_px,
                    centerline_corr_y=corr_y,
                    in_bounds_fraction=0.0,
                    verification_status=VerificationStatus.QC_FAILED if applied_dc is not None else VerificationStatus.UNRESOLVED,
                    qc_passed=False,
                    pixel_extraction_allowed=False,
                    rejection_reason=parsed.error_message or "Failed to resolve valid crop offset dc.",
                )
            )
            continue

        transformed = apply_coordinate_transform(parsed.original_coords, config, applied_dc)
        in_b = (
            (transformed[:, 0] >= 0)
            & (transformed[:, 0] < config.native_height)
            & (transformed[:, 1] >= 0)
            & (transformed[:, 1] < config.native_width)
        )
        in_frac = float(np.mean(in_b)) if len(transformed) > 0 else 0.0

        reasons: List[str] = []
        if in_frac < config.min_valid_fraction:
            reasons.append(f"in_bounds_fraction={in_frac:.3f} < {config.min_valid_fraction}")
        if gray_img is not None and rmse_px is None:
            reasons.append("No physical leaf structure matched inside ROI strip against cube intensity.")
        if rmse_px is not None and rmse_px > config.max_rmse_y_px:
            reasons.append(f"residual_rmse_px={rmse_px:.3f} > {config.max_rmse_y_px}")
        if corr_y is not None and corr_y < config.min_corr_y:
            reasons.append(f"centerline_corr_y={corr_y:.3f} < {config.min_corr_y}")

        qc_ok = len(reasons) == 0
        export_ok = qc_ok and bool(config.allow_labelled_pixel_export)
        valid_pts = (
            _extract_valid_interior_pixels(parsed.original_coords, transformed, config)
            if export_ok
            else np.empty((0, 2), dtype=np.int32)
        )
        if export_ok and valid_pts.size == 0:
            qc_ok = False
            export_ok = False
            reasons.append("No interior pixels remain after edge trimming/erosion.")

        results.append(
            LeafCoordinateMappingResult(
                csv_path=parsed.csv_path,
                sensor=config.sensor,
                original_coords=parsed.original_coords.copy(),
                transformed_coords=transformed,
                valid_extracted_coords=valid_pts,
                transform_config=cfg_dict,
                applied_dc=applied_dc,
                dc_source=dc_source,
                residual_rmse_px=rmse_px,
                centerline_corr_y=corr_y,
                in_bounds_fraction=in_frac,
                verification_status=(
                    VerificationStatus.PARTIALLY_VERIFIED if qc_ok else VerificationStatus.QC_FAILED
                ),
                qc_passed=qc_ok,
                pixel_extraction_allowed=export_ok,
                rejection_reason="; ".join(reasons)
                if reasons
                else ("" if export_ok else "allow_labelled_pixel_export=False"),
            )
        )
    return results


# -----------------------------------------------------------------------------
# Task 6.2: Independent Landmark Registration & Leaf Extraction Readiness
# -----------------------------------------------------------------------------


@dataclass
class IndependentGroupRegistrationResult:
    """Audit result separating disjoint fitting vs validation landmarks per image."""

    sensor: str
    dc_fit: Optional[int]
    fit_rmse_px: Optional[float]
    fit_ambiguity_delta_px: Optional[float]
    fitting_landmark_count: int
    fitting_landmark_type: str
    fitting_leaf_nums: List[int]
    val_dc_independent: Optional[int]
    fit_val_dc_gap_px: Optional[int]
    val_rmse_px: Optional[float]
    val_max_error_px: Optional[float]
    val_corr_y: Optional[float]
    val_y_std_px: Optional[float]
    val_ambiguity_delta_px: Optional[float]
    validation_landmark_count: int
    validation_landmark_type: str
    validation_leaf_nums: List[int]
    has_sufficient_evidence: bool
    confidence: str  # HIGH_GEOMETRIC, MODERATE_GEOMETRIC, LOW_AMBIGUOUS, INSUFFICIENT_EVIDENCE, FAILED
    verification_status: VerificationStatus
    rejection_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor": self.sensor,
            "dc_fit": self.dc_fit,
            "fit_rmse_px": self.fit_rmse_px,
            "fit_ambiguity_delta_px": self.fit_ambiguity_delta_px,
            "fitting_landmark_count": self.fitting_landmark_count,
            "fitting_landmark_type": self.fitting_landmark_type,
            "fitting_leaf_nums": list(self.fitting_leaf_nums),
            "val_dc_independent": self.val_dc_independent,
            "fit_val_dc_gap_px": self.fit_val_dc_gap_px,
            "val_rmse_px": self.val_rmse_px,
            "val_max_error_px": self.val_max_error_px,
            "val_corr_y": self.val_corr_y,
            "val_y_std_px": self.val_y_std_px,
            "val_ambiguity_delta_px": self.val_ambiguity_delta_px,
            "validation_landmark_count": self.validation_landmark_count,
            "validation_landmark_type": self.validation_landmark_type,
            "validation_leaf_nums": list(self.validation_leaf_nums),
            "has_sufficient_evidence": self.has_sufficient_evidence,
            "confidence": self.confidence,
            "verification_status": self.verification_status.value,
            "rejection_reason": self.rejection_reason,
        }


@dataclass
class LeafExtractionReadiness:
    """Comprehensive per-leaf extraction readiness assessment (Task 6.2)."""

    sensor: str
    group_id: str
    leaf_num: int
    cube_valid: bool
    csv_valid: bool
    transformation_supported: bool
    within_cube_bounds: bool
    confident_leaf_attribution: bool
    adjacent_leaf_min_gap_px: Optional[float]
    worst_case_bg_contamination_frac: Optional[float]
    contamination_risk: str  # LOW, MEDIUM, HIGH, UNKNOWN
    trimmed_eroded_pixel_count: int
    sufficient_pixels: bool
    conditional_geometrically_ready: bool
    labelled_pixel_export_allowed: bool
    verification_status: VerificationStatus
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor": self.sensor,
            "group_id": self.group_id,
            "leaf_num": self.leaf_num,
            "cube_valid": self.cube_valid,
            "csv_valid": self.csv_valid,
            "transformation_supported": self.transformation_supported,
            "within_cube_bounds": self.within_cube_bounds,
            "confident_leaf_attribution": self.confident_leaf_attribution,
            "adjacent_leaf_min_gap_px": self.adjacent_leaf_min_gap_px,
            "worst_case_bg_contamination_frac": self.worst_case_bg_contamination_frac,
            "contamination_risk": self.contamination_risk,
            "trimmed_eroded_pixel_count": self.trimmed_eroded_pixel_count,
            "sufficient_pixels": self.sufficient_pixels,
            "conditional_geometrically_ready": self.conditional_geometrically_ready,
            "labelled_pixel_export_allowed": self.labelled_pixel_export_allowed,
            "verification_status": self.verification_status.value,
            "rejection_reasons": "; ".join(self.rejection_reasons),
        }


def extract_vertical_gradient_edges(
    gray_img: np.ndarray,
    r_min_0b: int,
    r_max_0b: int,
    pad_rows: int,
    min_width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract independent leaf edge midpoint & width using |dI/dy| (never Otsu!)."""
    h, w = gray_img.shape
    y0 = max(0, r_min_0b - pad_rows)
    y1 = min(h, r_max_0b + pad_rows + 1)
    strip = gray_img[y0:y1, :]
    sh = strip.shape[0]
    y_mid = np.full(w, np.nan, dtype=np.float64)
    w_grad = np.zeros(w, dtype=np.float64)
    if sh < 6:
        return y_mid, w_grad

    d_y = np.gradient(strip, axis=0)
    noise_scale = float(np.percentile(np.abs(d_y), 50.0)) + 1e-6
    mid_r = sh // 2

    for x in range(w):
        col_dy = d_y[:, x]
        top_slice = col_dy[:mid_r]
        bot_slice = col_dy[mid_r:]
        if top_slice.size == 0 or bot_slice.size == 0:
            continue
        it = int(np.argmax(top_slice))
        ib = mid_r + int(np.argmin(bot_slice))
        if top_slice[it] < 4.0 * noise_scale or (-col_dy[ib]) < 4.0 * noise_scale:
            continue
        width = float(ib - it)
        if width < min_width or width > sh - 2:
            continue
        y_mid[x] = y0 + 0.5 * (it + ib)
        w_grad[x] = width
    return y_mid, w_grad


def _eval_centerline_grid(
    cols: np.ndarray,
    y_csv: np.ndarray,
    y_phys: np.ndarray,
    native_w: int,
    horizontal_flip: bool,
    dc_vals: Sequence[int],
    min_pts: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ok_c = np.isfinite(y_csv)
    n = len(dc_vals)
    rmses = np.full(n, np.nan, dtype=np.float64)
    max_errs = np.full(n, np.nan, dtype=np.float64)
    corrs = np.full(n, np.nan, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int32)

    for i, dc in enumerate(dc_vals):
        xs = (native_w - cols + dc) if horizontal_flip else ((cols - 1) + dc)
        inb = (xs >= 0) & (xs < native_w) & ok_c
        if np.sum(inb) < min_pts:
            continue
        yp = y_phys[xs[inb]]
        yc = y_csv[inb]
        both = np.isfinite(yp)
        cnt = int(np.sum(both))
        counts[i] = cnt
        if cnt < max(min_pts, int(0.4 * np.sum(inb))):
            continue
        abs_err = np.abs(yc[both] - yp[both])
        rmses[i] = float(np.sqrt(np.mean(abs_err ** 2)))
        max_errs[i] = float(np.max(abs_err))
        if np.std(yc[both]) > 0.25 and np.std(yp[both]) > 0.25:
            corrs[i] = float(np.corrcoef(yc[both], yp[both])[0, 1])
    return rmses, max_errs, corrs, counts


def evaluate_independent_group_registration(
    leaves_with_nums: Sequence[Tuple[int, ParsedLeafCSV]],
    config: CoordinateTransformConfig,
    gray_img: Optional[np.ndarray],
) -> IndependentGroupRegistrationResult:
    """Validate horizontal crop registration using strictly disjoint fit & validation landmarks.

    Fitting landmarks: broadband Otsu centerlines on fitting leaf subset (L_0, plus L_2 if >=3 leaves).
    Validation landmarks: vertical intensity-gradient boundaries (argmax/argmin dI/dy) on held-out leaf L_1.
    Never sets VERIFIED status; returns PARTIALLY_VERIFIED only when non-ambiguous & validated.
    """
    is_swir = config.sensor.upper() == "SWIR"
    pad_rows = 5 if is_swir else 14
    min_w = 1 if is_swir else 3
    min_cnt = 1 if is_swir else 2
    min_pts = max(8, min(20, config.expected_annotation_width // 4))

    valid_entries: List[Tuple[int, ParsedLeafCSV, np.ndarray, np.ndarray, float]] = []
    for lnum, p in leaves_with_nums:
        if p.is_valid and p.original_coords.size > 0:
            cols, y_csv = _extract_csv_centerline(p.original_coords, config.row_offset, min_count=min_cnt)
            y_std = float(np.nanstd(y_csv)) if np.any(np.isfinite(y_csv)) else 0.0
            valid_entries.append((lnum, p, cols, y_csv, y_std))

    if gray_img is None or len(valid_entries) < 2:
        return IndependentGroupRegistrationResult(
            sensor=config.sensor,
            dc_fit=None,
            fit_rmse_px=None,
            fit_ambiguity_delta_px=None,
            fitting_landmark_count=0,
            fitting_landmark_type="broadband_otsu_centerline",
            fitting_leaf_nums=[],
            val_dc_independent=None,
            fit_val_dc_gap_px=None,
            val_rmse_px=None,
            val_max_error_px=None,
            val_corr_y=None,
            val_y_std_px=None,
            val_ambiguity_delta_px=None,
            validation_landmark_count=0,
            validation_landmark_type="vertical_intensity_gradient_edges",
            validation_leaf_nums=[],
            has_sufficient_evidence=False,
            confidence="INSUFFICIENT_EVIDENCE",
            verification_status=VerificationStatus.INSUFFICIENT_EVIDENCE,
            rejection_reason=(
                "Cube array unavailable for geometric landmark extraction."
                if gray_img is None
                else f"Fewer than 2 valid leaves ({len(valid_entries)}) for disjoint cross-leaf validation."
            ),
        )

    ordered = sorted(valid_entries, key=lambda item: item[4], reverse=True)
    fit_items = [ordered[0]] + ([ordered[2]] if len(ordered) >= 3 else [])
    val_item = ordered[1]
    fit_nums = [it[0] for it in fit_items]
    val_nums = [val_item[0]]

    dc_vals = list(range(int(config.dc_range[0]), int(config.dc_range[1]) + 1))
    fit_sq = np.zeros(len(dc_vals), dtype=np.float64)
    fit_counts = np.zeros(len(dc_vals), dtype=np.int32)
    for _, pf, cols_f, y_csv_f, _ in fit_items:
        r0 = max(0, int(pf.original_coords[:, 0].min() + config.row_offset))
        r1 = min(config.native_height - 1, int(pf.original_coords[:, 0].max() + config.row_offset))
        y_otsu = _extract_broadband_leaf_centerline(gray_img, r0, r1, pad_rows=pad_rows, min_width=min_w)
        rm, _, _, cnts = _eval_centerline_grid(
            cols_f, y_csv_f, y_otsu, config.native_width, config.horizontal_flip, dc_vals, min_pts=min_pts
        )
        fit_sq += np.where(np.isfinite(rm), rm ** 2, 1e6)
        fit_counts += cnts

    fit_rmse_curve = np.sqrt(fit_sq / len(fit_items))
    if not np.any(fit_rmse_curve < 500.0):
        return IndependentGroupRegistrationResult(
            sensor=config.sensor,
            dc_fit=None,
            fit_rmse_px=None,
            fit_ambiguity_delta_px=None,
            fitting_landmark_count=0,
            fitting_landmark_type="broadband_otsu_centerline",
            fitting_leaf_nums=fit_nums,
            val_dc_independent=None,
            fit_val_dc_gap_px=None,
            val_rmse_px=None,
            val_max_error_px=None,
            val_corr_y=None,
            val_y_std_px=round(val_item[4], 3),
            val_ambiguity_delta_px=None,
            validation_landmark_count=0,
            validation_landmark_type="vertical_intensity_gradient_edges",
            validation_leaf_nums=val_nums,
            has_sufficient_evidence=False,
            confidence="INSUFFICIENT_EVIDENCE",
            verification_status=VerificationStatus.INSUFFICIENT_EVIDENCE,
            rejection_reason="Fitting landmarks failed to segment physical leaf inside cube strip.",
        )

    bi = int(np.argmin(fit_rmse_curve))
    dc_fit = dc_vals[bi]
    fit_rmse = float(fit_rmse_curve[bi])
    fit_lm_count = int(fit_counts[bi])
    far_mask = np.array([abs(d - dc_fit) >= config.ambiguity_shift_margin_px for d in dc_vals])
    far_min = float(np.min(fit_rmse_curve[far_mask])) if np.any(far_mask) else fit_rmse
    fit_amb_delta = max(0.0, far_min - fit_rmse)

    # Strictly held-out validation leaf using vertical edge-gradient detector
    _, pv, cols_v, y_csv_v, val_y_std = val_item
    r0v = max(0, int(pv.original_coords[:, 0].min() + config.row_offset))
    r1v = min(config.native_height - 1, int(pv.original_coords[:, 0].max() + config.row_offset))
    y_grad_mid, _ = extract_vertical_gradient_edges(gray_img, r0v, r1v, pad_rows=pad_rows, min_width=min_w)
    v_rmses, v_maxs, v_corrs, v_cnts = _eval_centerline_grid(
        cols_v, y_csv_v, y_grad_mid, config.native_width, config.horizontal_flip, dc_vals, min_pts=min_pts
    )

    val_lm_count = int(v_cnts[bi])
    val_rmse = float(v_rmses[bi]) if np.isfinite(v_rmses[bi]) else None
    val_max_err = float(v_maxs[bi]) if np.isfinite(v_maxs[bi]) else None
    val_corr = float(v_corrs[bi]) if np.isfinite(v_corrs[bi]) else None

    if np.any(np.isfinite(v_rmses)):
        v_bi = int(np.nanargmin(v_rmses))
        val_dc_ind = dc_vals[v_bi]
        dc_gap = abs(dc_fit - val_dc_ind)
        v_far = far_mask & np.isfinite(v_rmses)
        val_amb_delta = max(0.0, float(np.min(v_rmses[v_far]) - v_rmses[v_bi])) if np.any(v_far) else 0.0
    else:
        val_dc_ind = None
        dc_gap = None
        val_amb_delta = None

    # Decision gates: landmarks count, residuals/agreement, non-ambiguity
    landmark_ok = fit_lm_count >= config.min_fit_landmarks and val_lm_count >= config.min_val_landmarks
    resid_reasons: List[str] = []
    if val_rmse is None:
        resid_reasons.append("Validation gradient edge landmarks unavailable at fitted dc")
    else:
        if val_rmse > config.max_val_rmse_px:
            resid_reasons.append(f"val_rmse={val_rmse:.3f}px > {config.max_val_rmse_px}px")
        if val_max_err is not None and val_max_err > config.max_val_max_error_px:
            resid_reasons.append(f"val_max_err={val_max_err:.2f}px > {config.max_val_max_error_px}px")

    ambig_reasons: List[str] = []
    if dc_gap is not None and dc_gap > config.max_fit_val_dc_gap_px:
        ambig_reasons.append(f"fit_val_dc_gap={dc_gap}px > {config.max_fit_val_dc_gap_px}px")
    if fit_amb_delta < config.min_fit_ambiguity_delta_px:
        ambig_reasons.append(
            f"fit_ambiguity_delta={fit_amb_delta:.3f}px < {config.min_fit_ambiguity_delta_px}px (flat/weak curve)"
        )
    if val_y_std < config.min_val_y_std_px:
        ambig_reasons.append(f"val_leaf_y_std={val_y_std:.2f}px < {config.min_val_y_std_px}px")

    if not landmark_ok:
        status = VerificationStatus.INSUFFICIENT_EVIDENCE
        conf = "INSUFFICIENT_EVIDENCE"
        sufficient = False
        reason = (
            f"Insufficient landmarks (fit={fit_lm_count}<{config.min_fit_landmarks} "
            f"or val={val_lm_count}<{config.min_val_landmarks})"
        )
    elif resid_reasons:
        status = VerificationStatus.QC_FAILED
        conf = "FAILED"
        sufficient = False
        reason = "; ".join(resid_reasons)
    elif ambig_reasons:
        status = VerificationStatus.AMBIGUOUS
        conf = "LOW_AMBIGUOUS"
        sufficient = False
        reason = "; ".join(ambig_reasons)
    else:
        status = VerificationStatus.PARTIALLY_VERIFIED
        assert val_rmse is not None and dc_gap is not None
        conf = (
            "HIGH_GEOMETRIC"
            if (fit_amb_delta >= 0.25 and dc_gap <= 6 and val_rmse <= 0.6)
            else "MODERATE_GEOMETRIC"
        )
        sufficient = True
        reason = ""

    return IndependentGroupRegistrationResult(
        sensor=config.sensor,
        dc_fit=dc_fit,
        fit_rmse_px=round(fit_rmse, 4),
        fit_ambiguity_delta_px=round(fit_amb_delta, 4),
        fitting_landmark_count=fit_lm_count,
        fitting_landmark_type="broadband_otsu_centerline",
        fitting_leaf_nums=fit_nums,
        val_dc_independent=val_dc_ind,
        fit_val_dc_gap_px=dc_gap,
        val_rmse_px=round(val_rmse, 4) if val_rmse is not None else None,
        val_max_error_px=round(val_max_err, 4) if val_max_err is not None else None,
        val_corr_y=round(val_corr, 4) if val_corr is not None else None,
        val_y_std_px=round(val_y_std, 3),
        val_ambiguity_delta_px=round(val_amb_delta, 4) if val_amb_delta is not None else None,
        validation_landmark_count=val_lm_count,
        validation_landmark_type="vertical_intensity_gradient_edges",
        validation_leaf_nums=val_nums,
        has_sufficient_evidence=sufficient,
        confidence=conf,
        verification_status=status,
        rejection_reason=reason,
    )


def _map_from_independent_registration(
    parsed_leaves: Sequence[ParsedLeafCSV],
    config: CoordinateTransformConfig,
    reg: IndependentGroupRegistrationResult,
) -> List[LeafCoordinateMappingResult]:
    """Convert IndependentGroupRegistrationResult into per-leaf mapping outputs."""
    cfg_dict = config.to_dict()
    results: List[LeafCoordinateMappingResult] = []
    for parsed in parsed_leaves:
        if not reg.has_sufficient_evidence or reg.dc_fit is None or not parsed.is_valid:
            results.append(
                LeafCoordinateMappingResult(
                    csv_path=parsed.csv_path,
                    sensor=config.sensor,
                    original_coords=parsed.original_coords.copy(),
                    transformed_coords=None,
                    valid_extracted_coords=np.empty((0, 2), dtype=np.int32),
                    transform_config=cfg_dict,
                    applied_dc=reg.dc_fit,
                    dc_source="independent_fit_validation",
                    residual_rmse_px=reg.val_rmse_px,
                    centerline_corr_y=reg.val_corr_y,
                    in_bounds_fraction=0.0,
                    verification_status=reg.verification_status,
                    qc_passed=False,
                    pixel_extraction_allowed=False,
                    rejection_reason=parsed.error_message or reg.rejection_reason,
                )
            )
            continue

        transformed = apply_coordinate_transform(parsed.original_coords, config, reg.dc_fit)
        in_b = (
            (transformed[:, 0] >= 0)
            & (transformed[:, 0] < config.native_height)
            & (transformed[:, 1] >= 0)
            & (transformed[:, 1] < config.native_width)
        )
        in_frac = float(np.mean(in_b)) if len(transformed) > 0 else 0.0
        qc_ok = in_frac >= config.min_valid_fraction
        # Section 7/9 rule: never enable labelled-pixel extraction for PARTIALLY_VERIFIED mappings
        export_ok = False
        valid_pts = np.empty((0, 2), dtype=np.int32)
        results.append(
            LeafCoordinateMappingResult(
                csv_path=parsed.csv_path,
                sensor=config.sensor,
                original_coords=parsed.original_coords.copy(),
                transformed_coords=transformed,
                valid_extracted_coords=valid_pts,
                transform_config=cfg_dict,
                applied_dc=reg.dc_fit,
                dc_source="independent_fit_validation",
                residual_rmse_px=reg.val_rmse_px,
                centerline_corr_y=reg.val_corr_y,
                in_bounds_fraction=in_frac,
                verification_status=VerificationStatus.PARTIALLY_VERIFIED if qc_ok else VerificationStatus.QC_FAILED,
                qc_passed=qc_ok,
                pixel_extraction_allowed=export_ok,
                rejection_reason=(
                    f"in_bounds_fraction={in_frac:.3f} < {config.min_valid_fraction}"
                    if not qc_ok
                    else "PARTIALLY_VERIFIED crop offset: labelled pixel extraction disabled by scientific policy."
                ),
            )
        )
    return results


def assess_group_leaf_extraction_readiness(
    sensor: str,
    group_id: str,
    leaves_with_nums: Sequence[Tuple[int, ParsedLeafCSV]],
    config: CoordinateTransformConfig,
    reg: IndependentGroupRegistrationResult,
    gray_img: Optional[np.ndarray],
    cube_valid: bool,
) -> List[LeafExtractionReadiness]:
    """Evaluate per-leaf extraction readiness, contamination risk, and label policy."""
    # Pre-compute transformed row bounds per leaf at reference dc (dc_fit or midpoint of dc_range)
    ref_dc = reg.dc_fit if reg.dc_fit is not None else int(round(0.5 * (config.dc_range[0] + config.dc_range[1])))
    leaf_row_spans: Dict[int, Tuple[int, int]] = {}
    for lnum, p in leaves_with_nums:
        if p.is_valid and p.original_coords.size > 0:
            rows_0b = p.original_coords[:, 0] + int(config.row_offset)
            leaf_row_spans[lnum] = (int(rows_0b.min()), int(rows_0b.max()))

    # Estimate global tray background threshold if gray_img provided
    tray_bg_thr: Optional[float] = None
    if gray_img is not None:
        tray_bg_thr = max(_otsu_gray_threshold(gray_img), float(np.percentile(gray_img, 25.0)) * 1.35)

    out: List[LeafExtractionReadiness] = []
    dc_sweep = [int(config.dc_range[0]), ref_dc, int(config.dc_range[1])]

    for lnum, p in leaves_with_nums:
        reasons: List[str] = []
        csv_ok = bool(p.exists and p.is_valid and p.original_coords.size > 0)
        if not cube_valid:
            reasons.append("Native cube invalid or missing")
        if not csv_ok:
            reasons.append(p.error_message or "Leaf CSV missing or corrupt")

        reg_ok = bool(reg.has_sufficient_evidence and reg.verification_status == VerificationStatus.PARTIALLY_VERIFIED)
        if not reg_ok:
            reasons.append(reg.rejection_reason or f"Registration {reg.verification_status.value}")

        within_bounds = False
        trimmed_cnt = 0
        min_gap: Optional[float] = None
        bg_contam: Optional[float] = None

        if csv_ok and lnum in leaf_row_spans:
            r_lo, r_hi = leaf_row_spans[lnum]
            other_gaps = []
            for ol, (or0, or1) in leaf_row_spans.items():
                if ol == lnum:
                    continue
                gap = max(0, max(or0 - r_hi, r_lo - or1))
                other_gaps.append(float(gap))
            if other_gaps:
                min_gap = min(other_gaps)
                if min_gap < config.min_adjacent_leaf_gap_px:
                    reasons.append(f"adjacent_leaf_gap={min_gap:.1f}px < {config.min_adjacent_leaf_gap_px}px")

        if cube_valid and csv_ok:
            trans = apply_coordinate_transform(p.original_coords, config, ref_dc)
            in_b = (
                (trans[:, 0] >= 0)
                & (trans[:, 0] < config.native_height)
                & (trans[:, 1] >= 0)
                & (trans[:, 1] < config.native_width)
            )
            within_bounds = bool(np.all(in_b)) if len(trans) > 0 else False
            if not within_bounds:
                reasons.append(f"Out-of-bounds pixels ({int(np.sum(~in_b))})")

            interior = _extract_valid_interior_pixels(p.original_coords, trans, config)
            trimmed_cnt = int(len(interior))

            # Worst-case background contamination across uncertain dc range
            if gray_img is not None and tray_bg_thr is not None and interior.size > 0:
                worst_frac = 0.0
                for d_cand in dc_sweep:
                    t_cand = apply_coordinate_transform(p.original_coords, config, d_cand)
                    int_cand = _extract_valid_interior_pixels(p.original_coords, t_cand, config)
                    if int_cand.size == 0:
                        worst_frac = 1.0
                        continue
                    vals = gray_img[int_cand[:, 0], int_cand[:, 1]]
                    frac_bg = float(np.mean(vals <= tray_bg_thr))
                    worst_frac = max(worst_frac, frac_bg)
                bg_contam = round(worst_frac, 4)
                if bg_contam > config.max_bg_contamination_frac:
                    reasons.append(
                        f"worst_case_bg_contamination={bg_contam:.3f} > {config.max_bg_contamination_frac}"
                    )

        suff_px = trimmed_cnt >= config.min_extracted_pixels
        if csv_ok and cube_valid and not suff_px:
            reasons.append(f"trimmed_eroded_pixels={trimmed_cnt} < {config.min_extracted_pixels}")

        if bg_contam is None:
            risk = "UNKNOWN"
        elif bg_contam <= 0.02 and (min_gap is None or min_gap >= config.min_adjacent_leaf_gap_px):
            risk = "LOW"
        elif bg_contam <= config.max_bg_contamination_frac and (min_gap is None or min_gap >= config.min_adjacent_leaf_gap_px):
            risk = "MEDIUM"
        else:
            risk = "HIGH"

        confident_attr = bool(
            cube_valid
            and csv_ok
            and reg_ok
            and within_bounds
            and (bg_contam is not None and bg_contam <= config.max_bg_contamination_frac)
            and (min_gap is None or min_gap >= config.min_adjacent_leaf_gap_px)
        )
        cond_ready = confident_attr and suff_px
        # Policy: PARTIALLY_VERIFIED crop offsets NEVER unlock labelled pixel ML extraction
        if reg_ok and not reasons:
            reasons.append("Blocked for supervised pixel export: mapping status is PARTIALLY_VERIFIED (unresolved crop offset provenance).")

        out.append(
            LeafExtractionReadiness(
                sensor=sensor,
                group_id=group_id,
                leaf_num=lnum,
                cube_valid=cube_valid,
                csv_valid=csv_ok,
                transformation_supported=reg_ok,
                within_cube_bounds=within_bounds,
                confident_leaf_attribution=confident_attr,
                adjacent_leaf_min_gap_px=min_gap,
                worst_case_bg_contamination_frac=bg_contam,
                contamination_risk=risk,
                trimmed_eroded_pixel_count=trimmed_cnt,
                sufficient_pixels=suff_px,
                conditional_geometrically_ready=cond_ready,
                labelled_pixel_export_allowed=False,
                verification_status=reg.verification_status,
                rejection_reasons=reasons,
            )
        )
    return out
