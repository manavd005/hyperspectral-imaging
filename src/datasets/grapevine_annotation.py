"""
Isolated Manual Polygon Annotation Format, Validation & Rasterization Utilities
for Task 7F Grapevine Leaf Boundary Validation (DOI: 10.57745/WW7TY7).

DESIGN & SCIENTIFIC CONSTRAINTS:
    - Does NOT create, infer, or fabricate human annotations.
    - Never treats manual vegetation boundaries as pixel-level disease labels.
    - Read-only validation: never modifies or repairs input annotation files/dicts.
    - Strictly pixel-grid based: coordinate order is ``(column, row)`` representing
      pixel centers on the original cube spatial grid (pixel ``[row=r, col=c]``
      centered at ``(c, r)`` spanning cell ``[c - 0.5, c + 0.5) x [r - 0.5, r + 0.5)``,
      with ``origin="top_left"`` where pixel ``(0, 0)`` is top-left); rejects
      geographic/CRS metadata fields.
    - Does NOT alter existing conservative or inclusive masking implementations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.datasets.grapevine import GRAPEVINE_DATASET_DOI, GRAPEVINE_POC_SAMPLE_MANIFEST

ANNOTATION_SCHEMA_VERSION = "1.0.0"
ANNOTATION_PROTOCOL_VERSION = "7F-1.0"
VALID_ANNOTATION_CATEGORIES: Tuple[str, ...] = ("leaf", "non_leaf", "ambiguous")

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FORBIDDEN_GEO_KEYS = frozenset(
    {"crs", "epsg", "latitude", "longitude", "lat", "lon", "geotransform", "transform"}
)
_KNOWN_SAMPLES: Dict[str, str] = {e.image_id: e.directory_name for e in GRAPEVINE_POC_SAMPLE_MANIFEST}

# Raster category codes (distinct from Task 7E {0..4} and 7E-R2 {0..6} algorithmic masks)
RASTER_UNANNOTATED = 0
RASTER_NON_LEAF = 1
RASTER_LEAF = 2
RASTER_AMBIGUOUS = 3


@dataclass(frozen=True)
class AnnotationValidationIssue:
    """Structured error entry identifying region, polygon, field, and reason."""

    code: str
    message: str
    region_id: Optional[str] = None
    polygon_id: Optional[str] = None
    field_name: Optional[str] = None

    def format(self) -> str:
        ctx = []
        if self.region_id:
            ctx.append(f"region={self.region_id}")
        if self.polygon_id:
            ctx.append(f"polygon={self.polygon_id}")
        if self.field_name:
            ctx.append(f"field={self.field_name}")
        prefix = f"[{', '.join(ctx)}] " if ctx else ""
        return f"{self.code}: {prefix}{self.message}"


@dataclass(frozen=True)
class AnnotationValidationResult:
    """Validation outcome without modifying input data."""

    is_valid: bool
    errors: Tuple[AnnotationValidationIssue, ...] = ()
    region_id: Optional[str] = None
    sample_id: Optional[str] = None
    polygon_count: int = 0
    category_counts: Dict[str, int] = field(default_factory=dict)

    def error_messages(self) -> List[str]:
        return [e.format() for e in self.errors]


@dataclass(frozen=True)
class RasterizedAnnotationResult:
    """Boolean masks & label map matching exact region or image spatial grid."""

    region_id: str
    sample_id: str
    height: int
    width: int
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    leaf_mask: np.ndarray
    non_leaf_mask: np.ndarray
    ambiguous_mask: np.ndarray
    unannotated_mask: np.ndarray
    label_map: np.ndarray
    overlapping_category_pixels: int


def build_annotation_json_schema() -> Dict[str, Any]:
    """Return a JSON Schema (Draft 2020-12) describing Task 7F annotation files."""
    coord_pair = {
        "type": "array",
        "prefixItems": [{"type": "number"}, {"type": "number"}],
        "minItems": 2,
        "maxItems": 2,
    }
    ring_schema = {
        "type": "array",
        "minItems": 3,
        "items": coord_pair,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "HyperCrop Grapevine Visible Leaf Boundary Annotation",
        "description": (
            "Pixel-coordinate (column, row) manual polygon annotations for visible "
            "leaf/non-leaf/ambiguous regions on Specim IQ 512x512 reflectance cubes. "
            "Not a disease or pixel lesion ground-truth format."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "protocol_version",
            "dataset_doi",
            "sample_id",
            "directory_name",
            "region_id",
            "image_dimensions",
            "region_bounds",
            "coordinate_system",
            "annotator_id",
            "annotation_date",
            "notes",
            "polygons",
        ],
        "properties": {
            "schema_version": {"type": "string", "const": ANNOTATION_SCHEMA_VERSION},
            "protocol_version": {"type": "string", "const": ANNOTATION_PROTOCOL_VERSION},
            "dataset_doi": {"type": "string", "const": GRAPEVINE_DATASET_DOI},
            "sample_id": {"type": "string", "minLength": 1},
            "directory_name": {"type": "string", "minLength": 1},
            "region_id": {"type": "string", "minLength": 1},
            "image_dimensions": {
                "type": "object",
                "additionalProperties": False,
                "required": ["height", "width"],
                "properties": {
                    "height": {"type": "integer", "minimum": 1},
                    "width": {"type": "integer", "minimum": 1},
                },
            },
            "region_bounds": {
                "type": "object",
                "additionalProperties": False,
                "required": ["row_start", "row_end", "col_start", "col_end"],
                "properties": {
                    "row_start": {"type": "integer", "minimum": 0},
                    "row_end": {"type": "integer", "minimum": 1},
                    "col_start": {"type": "integer", "minimum": 0},
                    "col_end": {"type": "integer", "minimum": 1},
                },
            },
            "coordinate_system": {
                "type": "object",
                "additionalProperties": False,
                "required": ["order", "origin", "units", "grid_reference"],
                "properties": {
                    "order": {"type": "string", "const": "column_row"},
                    "origin": {"type": "string", "const": "top_left"},
                    "units": {"type": "string", "const": "pixel"},
                    "grid_reference": {"type": "string", "const": "original_cube"},
                },
            },
            "annotator_id": {"type": "string", "minLength": 1},
            "annotation_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
            "notes": {"type": "string"},
            "polygons": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["polygon_id", "category", "exterior"],
                    "properties": {
                        "polygon_id": {"type": "string", "minLength": 1},
                        "category": {
                            "type": "string",
                            "enum": list(VALID_ANNOTATION_CATEGORIES),
                        },
                        "exterior": ring_schema,
                        "holes": {"type": "array", "items": ring_schema},
                        "notes": {"type": "string"},
                    },
                },
            },
        },
    }


def create_blank_annotation_template(
    *,
    sample_id: str,
    directory_name: str,
    region_id: str,
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
    image_height: int = 512,
    image_width: int = 512,
    notes: str = "",
) -> Dict[str, Any]:
    """Create a blank region annotation template containing zero fabricated polygons."""
    return {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "dataset_doi": GRAPEVINE_DATASET_DOI,
        "sample_id": sample_id,
        "directory_name": directory_name,
        "region_id": region_id,
        "image_dimensions": {"height": int(image_height), "width": int(image_width)},
        "region_bounds": {
            "row_start": int(row_start),
            "row_end": int(row_end),
            "col_start": int(col_start),
            "col_end": int(col_end),
        },
        "coordinate_system": {
            "order": "column_row",
            "origin": "top_left",
            "units": "pixel",
            "grid_reference": "original_cube",
        },
        "annotator_id": "",
        "annotation_date": "",
        "notes": notes,
        "polygons": [],
    }


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _strip_closing_vertex(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(pts) >= 2 and pts[0] == pts[-1]:
        return pts[:-1]
    return pts


def _polygon_signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    area2 = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * area2


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax: float, ay: float, bx: float, by: float, px: float, py: float, eps: float = 1e-9) -> bool:
    return (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    )


def _segments_intersect(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    o1 = _orient(a[0], a[1], b[0], b[1], c[0], c[1])
    o2 = _orient(a[0], a[1], b[0], b[1], d[0], d[1])
    o3 = _orient(c[0], c[1], d[0], d[1], a[0], a[1])
    o4 = _orient(c[0], c[1], d[0], d[1], b[0], b[1])
    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True
    if abs(o1) <= eps and _on_segment(a[0], a[1], b[0], b[1], c[0], c[1], eps):
        return True
    if abs(o2) <= eps and _on_segment(a[0], a[1], b[0], b[1], d[0], d[1], eps):
        return True
    if abs(o3) <= eps and _on_segment(c[0], c[1], d[0], d[1], a[0], a[1], eps):
        return True
    if abs(o4) <= eps and _on_segment(c[0], c[1], d[0], d[1], b[0], b[1], eps):
        return True
    return False


def _has_self_intersection(pts: Sequence[Tuple[float, float]]) -> bool:
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        for j in range(i + 1, n):
            # Adjacent edges naturally share a vertex
            if j == i or j == (i + 1) % n or (j + 1) % n == i:
                continue
            if _segments_intersect(a, b, pts[j], pts[(j + 1) % n]):
                return True
    return False


def _point_on_ring_boundary(
    col: float, row: float, ring: Sequence[Tuple[float, float]], eps: float = 1e-9
) -> bool:
    """Return True if ``(col, row)`` lies on any edge or vertex of ``ring``."""
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if abs(_orient(x1, y1, x2, y2, col, row)) <= eps and _on_segment(x1, y1, x2, y2, col, row, eps):
            return True
    return False


def _ray_cast_ring(col: float, row: float, ring: Sequence[Tuple[float, float]]) -> bool:
    """Standard even-odd ray-casting test in ``(col, row)`` coordinates (excluding boundary)."""
    n = len(ring)
    inside = False
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > row) != (y2 > row):
            x_intersect = (x2 - x1) * (row - y1) / (y2 - y1) + x1
            if col < x_intersect:
                inside = not inside
    return inside


def _point_in_ring(col: float, row: float, ring: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting check (with inclusive boundary tolerance) in (col, row) coordinates."""
    if _point_on_ring_boundary(col, row, ring):
        return True
    return _ray_cast_ring(col, row, ring)


def _point_strictly_inside_ring(
    col: float, row: float, ring: Sequence[Tuple[float, float]], eps: float = 1e-9
) -> bool:
    """Return True iff ``(col, row)`` is strictly inside ``ring`` and not on its boundary."""
    if _point_on_ring_boundary(col, row, ring, eps=eps):
        return False
    return _ray_cast_ring(col, row, ring)


def _rings_edges_intersect_or_touch(
    ring1: Sequence[Tuple[float, float]], ring2: Sequence[Tuple[float, float]], eps: float = 1e-9
) -> bool:
    """Return True if any edge of ``ring1`` intersects or touches any edge of ``ring2``."""
    n1, n2 = len(ring1), len(ring2)
    for i in range(n1):
        a = ring1[i]
        b = ring1[(i + 1) % n1]
        for j in range(n2):
            c = ring2[j]
            d = ring2[(j + 1) % n2]
            if _segments_intersect(a, b, c, d, eps=eps):
                return True
    return False


def _single_crossing_y(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
    eps: float = 1e-9,
) -> Optional[float]:
    """Return intersection y-coordinate if two non-parallel segments intersect at a point."""
    denom = (a2[0] - a1[0]) * (b2[1] - b1[1]) - (a2[1] - a1[1]) * (b2[0] - b1[0])
    if abs(denom) <= 1e-12:
        return None
    dx = b1[0] - a1[0]
    dy = b1[1] - a1[1]
    t = (dx * (b2[1] - b1[1]) - dy * (b2[0] - b1[0])) / denom
    u = (dx * (a2[1] - a1[1]) - dy * (a2[0] - a1[0])) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        return a1[1] + t * (a2[1] - a1[1])
    return None


def _interior_x_intervals_at_y(
    rings: Sequence[Sequence[Tuple[float, float]]], y_mid: float
) -> List[Tuple[float, float]]:
    """Compute sorted disjoint open interior x-intervals at scanline ``y = y_mid``."""
    xs: List[float] = []
    for ring in rings:
        n = len(ring)
        for i in range(n):
            x1, y1 = ring[i]
            x2, y2 = ring[(i + 1) % n]
            if y1 > y2:
                x1, y1, x2, y2 = x2, y2, x1, y1
            if (y1 > y_mid) != (y2 > y_mid):
                xs.append((x2 - x1) * (y_mid - y1) / (y2 - y1) + x1)
    xs.sort()
    intervals: List[Tuple[float, float]] = []
    for i in range(0, len(xs) - 1, 2):
        if xs[i + 1] > xs[i]:
            intervals.append((xs[i], xs[i + 1]))
    return intervals


def _polygons_share_interior(
    ext_a: Sequence[Tuple[float, float]],
    holes_a: Sequence[Sequence[Tuple[float, float]]],
    ext_b: Sequence[Tuple[float, float]],
    holes_b: Sequence[Sequence[Tuple[float, float]]],
    eps: float = 1e-9,
) -> bool:
    """Return True iff two valid polygons-with-holes overlap in positive-area interior.

    Adjacent polygons that share edges or vertices without sharing interior area
    return False. Polygons nested strictly inside another polygon's validated hole
    also return False.
    """
    ax = [p[0] for p in ext_a]
    ay = [p[1] for p in ext_a]
    bx = [p[0] for p in ext_b]
    by = [p[1] for p in ext_b]
    if (
        max(ax) <= min(bx) + eps
        or max(bx) <= min(ax) + eps
        or max(ay) <= min(by) + eps
        or max(by) <= min(ay) + eps
    ):
        return False

    rings_a: List[Sequence[Tuple[float, float]]] = [ext_a, *holes_a]
    rings_b: List[Sequence[Tuple[float, float]]] = [ext_b, *holes_b]

    y_raw: List[float] = [p[1] for ring in rings_a for p in ring] + [p[1] for ring in rings_b for p in ring]
    for ra in rings_a:
        na = len(ra)
        for ia in range(na):
            a1, a2 = ra[ia], ra[(ia + 1) % na]
            for rb in rings_b:
                nb = len(rb)
                for ib in range(nb):
                    iy = _single_crossing_y(a1, a2, rb[ib], rb[(ib + 1) % nb], eps=eps)
                    if iy is not None:
                        y_raw.append(iy)

    y_raw.sort()
    y_events: List[float] = []
    for y in y_raw:
        if not y_events or y - y_events[-1] > eps:
            y_events.append(y)

    for idx in range(len(y_events) - 1):
        y_mid = 0.5 * (y_events[idx] + y_events[idx + 1])
        ints_a = _interior_x_intervals_at_y(rings_a, y_mid)
        if not ints_a:
            continue
        ints_b = _interior_x_intervals_at_y(rings_b, y_mid)
        if not ints_b:
            continue
        for a0, a1 in ints_a:
            for b0, b1 in ints_b:
                if min(a1, b1) - max(a0, b0) > eps:
                    return True
    return False


def _validate_ring(
    raw_ring: Any,
    *,
    region_id: Optional[str],
    polygon_id: Optional[str],
    field_name: str,
    width: Optional[int],
    height: Optional[int],
    bounds: Optional[Tuple[int, int, int, int]],
    enforce_region_bounds: bool,
) -> Tuple[Optional[List[Tuple[float, float]]], List[AnnotationValidationIssue]]:
    issues: List[AnnotationValidationIssue] = []
    if not isinstance(raw_ring, list):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_RING_TYPE",
                f"Polygon ring '{field_name}' must be a list of [column, row] pairs.",
                region_id=region_id,
                polygon_id=polygon_id,
                field_name=field_name,
            )
        )
        return None, issues

    parsed: List[Tuple[float, float]] = []
    for idx, pt in enumerate(raw_ring):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_VERTEX_FORMAT",
                    f"Vertex {idx} in '{field_name}' must be a 2-element [column, row] pair.",
                    region_id=region_id,
                    polygon_id=polygon_id,
                    field_name=f"{field_name}[{idx}]",
                )
            )
            continue
        c_val, r_val = pt[0], pt[1]
        if not (_is_finite_number(c_val) and _is_finite_number(r_val)):
            issues.append(
                AnnotationValidationIssue(
                    "NON_FINITE_COORDINATE",
                    f"Vertex {idx} in '{field_name}' contains non-finite or non-numeric coordinate {pt!r}.",
                    region_id=region_id,
                    polygon_id=polygon_id,
                    field_name=f"{field_name}[{idx}]",
                )
            )
            continue
        col_f = float(c_val)
        row_f = float(r_val)
        parsed.append((col_f, row_f))

        if width is not None and height is not None:
            if not (-0.5 <= col_f <= float(width) - 0.5 and -0.5 <= row_f <= float(height) - 0.5):
                issues.append(
                    AnnotationValidationIssue(
                        "COORDINATE_OUT_OF_IMAGE_BOUNDS",
                        f"Coordinate [col={col_f}, row={row_f}] exceeds pixel-center image bounds "
                        f"[-0.5, {width - 0.5}] x [-0.5, {height - 0.5}].",
                        region_id=region_id,
                        polygon_id=polygon_id,
                        field_name=f"{field_name}[{idx}]",
                    )
                )
        if enforce_region_bounds and bounds is not None:
            r0, r1, c0, c1 = bounds
            if not (
                float(c0) - 0.5 <= col_f <= float(c1) - 0.5
                and float(r0) - 0.5 <= row_f <= float(r1) - 0.5
            ):
                issues.append(
                    AnnotationValidationIssue(
                        "COORDINATE_OUT_OF_REGION_BOUNDS",
                        f"Coordinate [col={col_f}, row={row_f}] falls outside pixel-center region bounds "
                        f"cols [{c0 - 0.5}, {c1 - 0.5}], rows [{r0 - 0.5}, {r1 - 0.5}].",
                        region_id=region_id,
                        polygon_id=polygon_id,
                        field_name=f"{field_name}[{idx}]",
                    )
                )

    if len(parsed) != len(raw_ring):
        return None, issues

    open_pts = _strip_closing_vertex(parsed)
    distinct_pts = set(open_pts)
    if len(open_pts) < 3 or len(distinct_pts) < 3:
        issues.append(
            AnnotationValidationIssue(
                "INSUFFICIENT_DISTINCT_VERTICES",
                f"Ring '{field_name}' requires at least 3 distinct vertices; found {len(distinct_pts)}.",
                region_id=region_id,
                polygon_id=polygon_id,
                field_name=field_name,
            )
        )
        return None, issues

    # Check consecutive duplicate vertices inside the open ring
    for i in range(len(open_pts)):
        if open_pts[i] == open_pts[(i + 1) % len(open_pts)]:
            issues.append(
                AnnotationValidationIssue(
                    "DUPLICATE_ADJACENT_VERTEX",
                    f"Ring '{field_name}' contains consecutive duplicate vertex {open_pts[i]}.",
                    region_id=region_id,
                    polygon_id=polygon_id,
                    field_name=field_name,
                )
            )
            return None, issues

    if _has_self_intersection(open_pts):
        issues.append(
            AnnotationValidationIssue(
                "SELF_INTERSECTING_RING",
                f"Ring '{field_name}' has self-intersecting edges.",
                region_id=region_id,
                polygon_id=polygon_id,
                field_name=field_name,
            )
        )
        return None, issues

    if abs(_polygon_signed_area(open_pts)) <= 1e-6:
        issues.append(
            AnnotationValidationIssue(
                "DEGENERATE_ZERO_AREA_POLYGON",
                f"Ring '{field_name}' is collinear or zero-area.",
                region_id=region_id,
                polygon_id=polygon_id,
                field_name=field_name,
            )
        )
        return None, issues

    return open_pts, issues


def validate_annotation_document(
    document: Any,
    *,
    allow_empty_template: bool = False,
    enforce_region_bounds: bool = True,
    require_known_sample: bool = True,
) -> AnnotationValidationResult:
    """Validate a parsed Task 7F polygon annotation dictionary strictly without mutating it."""
    issues: List[AnnotationValidationIssue] = []
    if not isinstance(document, dict):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_DOCUMENT_TYPE",
                "Annotation root must be a JSON object.",
            )
        )
        return AnnotationValidationResult(is_valid=False, errors=tuple(issues))

    region_id = document.get("region_id") if isinstance(document.get("region_id"), str) else None
    sample_id = document.get("sample_id") if isinstance(document.get("sample_id"), str) else None

    required_fields = (
        "schema_version",
        "protocol_version",
        "dataset_doi",
        "sample_id",
        "directory_name",
        "region_id",
        "image_dimensions",
        "region_bounds",
        "coordinate_system",
        "annotator_id",
        "annotation_date",
        "notes",
        "polygons",
    )
    allowed_root_keys = frozenset(required_fields)

    # Reject geographic/CRS metadata and unexpected root properties (schema parity)
    for k in document.keys():
        k_str = str(k)
        if k_str.lower() in _FORBIDDEN_GEO_KEYS:
            issues.append(
                AnnotationValidationIssue(
                    "FORBIDDEN_GEOGRAPHIC_FIELD",
                    f"Geographic/CRS key '{k_str}' is forbidden; annotations use pixel grid only.",
                    region_id=region_id,
                    field_name=k_str,
                )
            )
        elif k not in allowed_root_keys:
            issues.append(
                AnnotationValidationIssue(
                    "UNEXPECTED_FIELD",
                    f"Unexpected root property '{k_str}' is forbidden by annotation schema.",
                    region_id=region_id,
                    field_name=k_str,
                )
            )

    for req in required_fields:
        if req not in document:
            issues.append(
                AnnotationValidationIssue(
                    "MISSING_REQUIRED_FIELD",
                    f"Missing required metadata field '{req}'.",
                    region_id=region_id,
                    field_name=req,
                )
            )

    if document.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        issues.append(
            AnnotationValidationIssue(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Expected schema_version '{ANNOTATION_SCHEMA_VERSION}', got {document.get('schema_version')!r}.",
                region_id=region_id,
                field_name="schema_version",
            )
        )
    if document.get("protocol_version") != ANNOTATION_PROTOCOL_VERSION:
        issues.append(
            AnnotationValidationIssue(
                "UNSUPPORTED_PROTOCOL_VERSION",
                f"Expected protocol_version '{ANNOTATION_PROTOCOL_VERSION}', got {document.get('protocol_version')!r}.",
                region_id=region_id,
                field_name="protocol_version",
            )
        )
    if document.get("dataset_doi") != GRAPEVINE_DATASET_DOI:
        issues.append(
            AnnotationValidationIssue(
                "INVALID_DATASET_DOI",
                f"Expected dataset_doi '{GRAPEVINE_DATASET_DOI}', got {document.get('dataset_doi')!r}.",
                region_id=region_id,
                field_name="dataset_doi",
            )
        )

    for str_field in ("sample_id", "directory_name", "region_id"):
        val = document.get(str_field)
        if not isinstance(val, str) or not val.strip():
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_IDENTIFIER",
                    f"Field '{str_field}' must be a non-empty string.",
                    region_id=region_id,
                    field_name=str_field,
                )
            )

    if require_known_sample and isinstance(sample_id, str) and sample_id in _KNOWN_SAMPLES:
        if document.get("directory_name") != _KNOWN_SAMPLES[sample_id]:
            issues.append(
                AnnotationValidationIssue(
                    "SAMPLE_DIRECTORY_MISMATCH",
                    f"sample_id '{sample_id}' expects directory_name '{_KNOWN_SAMPLES[sample_id]}', "
                    f"got {document.get('directory_name')!r}.",
                    region_id=region_id,
                    field_name="directory_name",
                )
            )
    elif require_known_sample and isinstance(sample_id, str) and sample_id.strip():
        issues.append(
            AnnotationValidationIssue(
                "UNKNOWN_SAMPLE_ID",
                f"sample_id '{sample_id}' is not in the 8-cube GRAPEVINE_POC_SAMPLE_MANIFEST.",
                region_id=region_id,
                field_name="sample_id",
            )
        )

    annotator = document.get("annotator_id")
    ann_date = document.get("annotation_date")
    if "annotator_id" in document and not isinstance(annotator, str):
        issues.append(
            AnnotationValidationIssue(
                "MISSING_ANNOTATOR_ID",
                "Field 'annotator_id' must be a string.",
                region_id=region_id,
                field_name="annotator_id",
            )
        )
    elif not allow_empty_template and (not isinstance(annotator, str) or not annotator.strip()):
        issues.append(
            AnnotationValidationIssue(
                "MISSING_ANNOTATOR_ID",
                "Completed annotations require a non-empty 'annotator_id'.",
                region_id=region_id,
                field_name="annotator_id",
            )
        )

    if "annotation_date" in document and not isinstance(ann_date, str):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_ANNOTATION_DATE",
                "Field 'annotation_date' must be a string.",
                region_id=region_id,
                field_name="annotation_date",
            )
        )
    elif not allow_empty_template:
        if not isinstance(ann_date, str) or not _ISO_DATE_RE.match(ann_date):
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_ANNOTATION_DATE",
                    "Completed annotations require exact 'annotation_date' in YYYY-MM-DD format (no surrounding whitespace).",
                    region_id=region_id,
                    field_name="annotation_date",
                )
            )
    elif isinstance(ann_date, str) and ann_date != "" and not _ISO_DATE_RE.match(ann_date):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_ANNOTATION_DATE",
                "If non-empty, 'annotation_date' must match exact YYYY-MM-DD format.",
                region_id=region_id,
                field_name="annotation_date",
            )
        )

    if "notes" in document and not isinstance(document.get("notes"), str):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_NOTES_TYPE",
                "Field 'notes' must be a string.",
                region_id=region_id,
                field_name="notes",
            )
        )

    coord_sys = document.get("coordinate_system")
    expected_coord = {
        "order": "column_row",
        "origin": "top_left",
        "units": "pixel",
        "grid_reference": "original_cube",
    }
    if not isinstance(coord_sys, dict) or any(coord_sys.get(k) != v for k, v in expected_coord.items()):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_COORDINATE_SYSTEM",
                f"coordinate_system must specify {expected_coord}; got {coord_sys!r}.",
                region_id=region_id,
                field_name="coordinate_system",
            )
        )
    if isinstance(coord_sys, dict):
        for ek in sorted(set(coord_sys.keys()) - set(expected_coord.keys()), key=str):
            issues.append(
                AnnotationValidationIssue(
                    "UNEXPECTED_FIELD",
                    f"Unexpected property 'coordinate_system.{ek}' is forbidden by annotation schema.",
                    region_id=region_id,
                    field_name=f"coordinate_system.{ek}",
                )
            )

    dims = document.get("image_dimensions")
    width: Optional[int] = None
    height: Optional[int] = None
    if (
        isinstance(dims, dict)
        and isinstance(dims.get("height"), int)
        and not isinstance(dims.get("height"), bool)
        and isinstance(dims.get("width"), int)
        and not isinstance(dims.get("width"), bool)
        and dims["height"] > 0
        and dims["width"] > 0
    ):
        height = dims["height"]
        width = dims["width"]
    else:
        issues.append(
            AnnotationValidationIssue(
                "INVALID_IMAGE_DIMENSIONS",
                "image_dimensions must provide positive integer 'height' and 'width'.",
                region_id=region_id,
                field_name="image_dimensions",
            )
        )
    if isinstance(dims, dict):
        for ek in sorted(set(dims.keys()) - {"height", "width"}, key=str):
            issues.append(
                AnnotationValidationIssue(
                    "UNEXPECTED_FIELD",
                    f"Unexpected property 'image_dimensions.{ek}' is forbidden by annotation schema.",
                    region_id=region_id,
                    field_name=f"image_dimensions.{ek}",
                )
            )

    rb = document.get("region_bounds")
    bounds_tuple: Optional[Tuple[int, int, int, int]] = None
    allowed_rb_keys = {"row_start", "row_end", "col_start", "col_end"}
    if isinstance(rb, dict) and all(
        isinstance(rb.get(k), int) and not isinstance(rb.get(k), bool)
        for k in ("row_start", "row_end", "col_start", "col_end")
    ):
        r0, r1, c0, c1 = rb["row_start"], rb["row_end"], rb["col_start"], rb["col_end"]
        if r0 < 0 or c0 < 0 or r0 >= r1 or c0 >= c1:
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_REGION_BOUNDS",
                    f"region_bounds must satisfy 0 <= start < end; got {rb}.",
                    region_id=region_id,
                    field_name="region_bounds",
                )
            )
        elif width is not None and height is not None and (r1 > height or c1 > width):
            issues.append(
                AnnotationValidationIssue(
                    "REGION_EXCEEDS_IMAGE_DIMENSIONS",
                    f"region_bounds {rb} exceed image_dimensions ({height}x{width}).",
                    region_id=region_id,
                    field_name="region_bounds",
                )
            )
        else:
            bounds_tuple = (r0, r1, c0, c1)
    else:
        issues.append(
            AnnotationValidationIssue(
                "INVALID_REGION_BOUNDS",
                "region_bounds must provide integer row_start, row_end, col_start, col_end.",
                region_id=region_id,
                field_name="region_bounds",
            )
        )
    if isinstance(rb, dict):
        for ek in sorted(set(rb.keys()) - allowed_rb_keys, key=str):
            issues.append(
                AnnotationValidationIssue(
                    "UNEXPECTED_FIELD",
                    f"Unexpected property 'region_bounds.{ek}' is forbidden by annotation schema.",
                    region_id=region_id,
                    field_name=f"region_bounds.{ek}",
                )
            )

    polygons = document.get("polygons")
    cat_counts: Dict[str, int] = {c: 0 for c in VALID_ANNOTATION_CATEGORIES}
    if not isinstance(polygons, list):
        issues.append(
            AnnotationValidationIssue(
                "INVALID_POLYGONS_CONTAINER",
                "'polygons' must be a list.",
                region_id=region_id,
                field_name="polygons",
            )
        )
        return AnnotationValidationResult(
            is_valid=False,
            errors=tuple(issues),
            region_id=region_id,
            sample_id=sample_id,
            polygon_count=0,
            category_counts=cat_counts,
        )

    if not allow_empty_template and len(polygons) == 0:
        issues.append(
            AnnotationValidationIssue(
                "EMPTY_POLYGONS",
                "Annotation contains zero polygons; empty annotations fail validation.",
                region_id=region_id,
                field_name="polygons",
            )
        )

    allowed_poly_keys = frozenset({"polygon_id", "category", "exterior", "holes", "notes"})
    seen_poly_ids: set[str] = set()
    parsed_polygons: List[Tuple[str, str, List[Tuple[float, float]], List[List[Tuple[float, float]]]]] = []
    for p_idx, poly in enumerate(polygons):
        if not isinstance(poly, dict):
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_POLYGON_ENTRY",
                    f"Polygon entry at index {p_idx} must be an object.",
                    region_id=region_id,
                    field_name=f"polygons[{p_idx}]",
                )
            )
            continue

        poly_id = poly.get("polygon_id")
        poly_id_ctx = poly_id if isinstance(poly_id, str) and poly_id.strip() else f"index_{p_idx}"

        for pk in sorted(poly.keys(), key=str):
            pk_str = str(pk)
            if pk_str.lower() in _FORBIDDEN_GEO_KEYS:
                issues.append(
                    AnnotationValidationIssue(
                        "FORBIDDEN_GEOGRAPHIC_FIELD",
                        f"Geographic/CRS key '{pk_str}' is forbidden on polygon '{poly_id_ctx}'.",
                        region_id=region_id,
                        polygon_id=poly_id_ctx,
                        field_name=f"polygons[{p_idx}].{pk_str}",
                    )
                )
            elif pk not in allowed_poly_keys:
                issues.append(
                    AnnotationValidationIssue(
                        "UNEXPECTED_FIELD",
                        f"Unexpected polygon property '{pk_str}' is forbidden by annotation schema.",
                        region_id=region_id,
                        polygon_id=poly_id_ctx,
                        field_name=f"polygons[{p_idx}].{pk_str}",
                    )
                )
        if "notes" in poly and not isinstance(poly.get("notes"), str):
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_NOTES_TYPE",
                    f"Polygon property 'notes' on '{poly_id_ctx}' must be a string.",
                    region_id=region_id,
                    polygon_id=poly_id_ctx,
                    field_name=f"polygons[{p_idx}].notes",
                )
            )

        if not isinstance(poly_id, str) or not poly_id.strip():
            issues.append(
                AnnotationValidationIssue(
                    "MISSING_POLYGON_ID",
                    f"Polygon at index {p_idx} requires a non-empty 'polygon_id'.",
                    region_id=region_id,
                    polygon_id=poly_id_ctx,
                    field_name="polygon_id",
                )
            )
        elif poly_id in seen_poly_ids:
            issues.append(
                AnnotationValidationIssue(
                    "DUPLICATE_POLYGON_ID",
                    f"Duplicate polygon_id '{poly_id}'.",
                    region_id=region_id,
                    polygon_id=poly_id,
                    field_name="polygon_id",
                )
            )
        else:
            seen_poly_ids.add(poly_id)

        category = poly.get("category")
        if category not in VALID_ANNOTATION_CATEGORIES:
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_CATEGORY",
                    f"Invalid category {category!r}; allowed categories are {VALID_ANNOTATION_CATEGORIES}.",
                    region_id=region_id,
                    polygon_id=poly_id_ctx,
                    field_name="category",
                )
            )
        else:
            cat_counts[category] += 1

        ext_pts, ext_issues = _validate_ring(
            poly.get("exterior"),
            region_id=region_id,
            polygon_id=poly_id_ctx,
            field_name="exterior",
            width=width,
            height=height,
            bounds=bounds_tuple,
            enforce_region_bounds=enforce_region_bounds,
        )
        issues.extend(ext_issues)

        holes = poly.get("holes", [])
        valid_holes_for_poly: List[Tuple[int, List[Tuple[float, float]]]] = []
        if not isinstance(holes, list):
            issues.append(
                AnnotationValidationIssue(
                    "INVALID_HOLES_CONTAINER",
                    "'holes' must be a list of polygon rings.",
                    region_id=region_id,
                    polygon_id=poly_id_ctx,
                    field_name="holes",
                )
            )
        else:
            for h_idx, hole_ring in enumerate(holes):
                hole_pts, hole_issues = _validate_ring(
                    hole_ring,
                    region_id=region_id,
                    polygon_id=poly_id_ctx,
                    field_name=f"holes[{h_idx}]",
                    width=width,
                    height=height,
                    bounds=bounds_tuple,
                    enforce_region_bounds=enforce_region_bounds,
                )
                issues.extend(hole_issues)
                if hole_pts is not None:
                    valid_holes_for_poly.append((h_idx, hole_pts))
                if hole_pts is not None and ext_pts is not None:
                    # Edges of a hole must never cross or touch exterior boundary (even in concave polygons)
                    if _rings_edges_intersect_or_touch(hole_pts, ext_pts):
                        issues.append(
                            AnnotationValidationIssue(
                                "HOLE_CROSSES_OR_TOUCHES_EXTERIOR",
                                f"Hole edges in 'holes[{h_idx}]' cross or touch the exterior ring boundary.",
                                region_id=region_id,
                                polygon_id=poly_id_ctx,
                                field_name=f"holes[{h_idx}]",
                            )
                        )
                    # Every vertex and edge midpoint must lie strictly inside the exterior ring
                    n_h = len(hole_pts)
                    for i_h, h_pt in enumerate(hole_pts):
                        nxt_pt = hole_pts[(i_h + 1) % n_h]
                        mid_pt = (0.5 * (h_pt[0] + nxt_pt[0]), 0.5 * (h_pt[1] + nxt_pt[1]))
                        if not _point_strictly_inside_ring(h_pt[0], h_pt[1], ext_pts):
                            issues.append(
                                AnnotationValidationIssue(
                                    "HOLE_OUTSIDE_EXTERIOR",
                                    f"Hole vertex {h_pt} in 'holes[{h_idx}]' falls outside or on the exterior ring.",
                                    region_id=region_id,
                                    polygon_id=poly_id_ctx,
                                    field_name=f"holes[{h_idx}]",
                                )
                            )
                            break
                        if not _point_strictly_inside_ring(mid_pt[0], mid_pt[1], ext_pts):
                            issues.append(
                                AnnotationValidationIssue(
                                    "HOLE_OUTSIDE_EXTERIOR",
                                    f"Hole edge midpoint {mid_pt} in 'holes[{h_idx}]' falls outside or on the exterior ring.",
                                    region_id=region_id,
                                    polygon_id=poly_id_ctx,
                                    field_name=f"holes[{h_idx}]",
                                )
                            )
                            break

            # Pairwise hole checks: reject crossing, touching, overlapping, or nested holes
            for a_i in range(len(valid_holes_for_poly)):
                idx_a, h_a = valid_holes_for_poly[a_i]
                mid_a = (0.5 * (h_a[0][0] + h_a[1][0]), 0.5 * (h_a[0][1] + h_a[1][1]))
                for b_i in range(a_i + 1, len(valid_holes_for_poly)):
                    idx_b, h_b = valid_holes_for_poly[b_i]
                    mid_b = (0.5 * (h_b[0][0] + h_b[1][0]), 0.5 * (h_b[0][1] + h_b[1][1]))
                    edge_touch = _rings_edges_intersect_or_touch(h_a, h_b)
                    nested_ab = _point_in_ring(h_a[0][0], h_a[0][1], h_b) or _point_in_ring(mid_a[0], mid_a[1], h_b)
                    nested_ba = _point_in_ring(h_b[0][0], h_b[0][1], h_a) or _point_in_ring(mid_b[0], mid_b[1], h_a)
                    if edge_touch or nested_ab or nested_ba:
                        issues.append(
                            AnnotationValidationIssue(
                                "OVERLAPPING_OR_NESTED_HOLES",
                                f"Holes 'holes[{idx_a}]' and 'holes[{idx_b}]' overlap, touch, or are nested.",
                                region_id=region_id,
                                polygon_id=poly_id_ctx,
                                field_name=f"holes[{idx_a}],holes[{idx_b}]",
                            )
                        )

        if ext_pts is not None and category in VALID_ANNOTATION_CATEGORIES:
            parsed_polygons.append((poly_id_ctx, str(category), ext_pts, [hp for _, hp in valid_holes_for_poly]))

    # Reject polygons whose rasterized pixel footprint is zero (thin slivers / sub-pixel polygons)
    raster_box: Optional[Tuple[int, int, int, int]] = None
    if enforce_region_bounds and bounds_tuple is not None:
        raster_box = bounds_tuple
    elif width is not None and height is not None:
        raster_box = (0, height, 0, width)
    if raster_box is not None:
        rb_r0, rb_r1, rb_c0, rb_c1 = raster_box
        rb_h, rb_w = rb_r1 - rb_r0, rb_c1 - rb_c0
        for pid_r, _, ext_r, holes_r in parsed_polygons:
            poly_mask = _rasterize_ring(
                ext_r, row_offset=rb_r0, col_offset=rb_c0, height=rb_h, width=rb_w
            )
            for h_r in holes_r:
                poly_mask &= ~_rasterize_ring(
                    h_r, row_offset=rb_r0, col_offset=rb_c0, height=rb_h, width=rb_w
                )
            if int(np.count_nonzero(poly_mask)) == 0:
                issues.append(
                    AnnotationValidationIssue(
                        "EMPTY_RASTERIZED_POLYGON",
                        f"Polygon '{pid_r}' covers 0 pixel centers after rasterization (and hole subtraction); "
                        "sub-pixel or ultra-thin polygons without pixel coverage are rejected.",
                        region_id=region_id,
                        polygon_id=pid_r,
                        field_name="exterior",
                    )
                )

    # Reject any pair of polygons in DIFFERENT categories that share interior area
    for i_p in range(len(parsed_polygons)):
        pid_a, cat_a, ext_a, holes_a = parsed_polygons[i_p]
        for j_p in range(i_p + 1, len(parsed_polygons)):
            pid_b, cat_b, ext_b, holes_b = parsed_polygons[j_p]
            if cat_a == cat_b:
                continue
            if _polygons_share_interior(ext_a, holes_a, ext_b, holes_b):
                issues.append(
                    AnnotationValidationIssue(
                        "CONFLICTING_CATEGORY_OVERLAP",
                        f"Polygons '{pid_a}' ({cat_a}) and '{pid_b}' ({cat_b}) overlap in interior area; "
                        "conflicting categories must be resolved explicitly before rasterization.",
                        region_id=region_id,
                        polygon_id=f"{pid_a},{pid_b}",
                        field_name="polygons",
                    )
                )

    return AnnotationValidationResult(
        is_valid=(len(issues) == 0),
        errors=tuple(issues),
        region_id=region_id,
        sample_id=sample_id,
        polygon_count=len(polygons),
        category_counts=cat_counts,
    )


def validate_annotation_file(
    json_path: str | Path,
    *,
    allow_empty_template: bool = False,
    enforce_region_bounds: bool = True,
    require_known_sample: bool = True,
) -> AnnotationValidationResult:
    """Load and validate an annotation JSON file strictly read-only without mutating it."""
    path = Path(json_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
        doc = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        return AnnotationValidationResult(
            is_valid=False,
            errors=(
                AnnotationValidationIssue(
                    "FILE_OR_JSON_READ_ERROR",
                    f"Unable to read/parse JSON annotation '{path.name}': {exc}",
                ),
            ),
        )
    return validate_annotation_document(
        doc,
        allow_empty_template=allow_empty_template,
        enforce_region_bounds=enforce_region_bounds,
        require_known_sample=require_known_sample,
    )


def _rasterize_ring(
    pts_col_row: Sequence[Tuple[float, float]],
    *,
    row_offset: int,
    col_offset: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize a ``(column, row)`` ring using a top-left half-open pixel-center rule.

    Coordinate convention:
        Coordinates ``(col, row)`` denote pixel centers on the ``0``-indexed cube
        grid, where pixel ``[row=r, col=c]`` is centered at ``(c, r)`` and spans
        the half-open unit cell ``[c - 0.5, c + 0.5) x [r - 0.5, r + 0.5)``.

    Inclusion rule:
        A pixel center ``(c, r)`` is included under even-odd parity of edges
        normalized so ``y1 <= y2`` with ``y1 <= r < y2`` and ``c < x_intersect``.
        Adjacent polygons sharing a geometric edge partition integer pixels cleanly
        with zero gaps and zero double assignment, while region boundary polygons
        reaching ``col_end - 0.5`` and ``row_end - 0.5`` include the last column
        and last row cleanly.
    """
    mask = np.zeros((height, width), dtype=bool)
    n = len(pts_col_row)
    if n < 3 or height <= 0 or width <= 0:
        return mask

    shifted = [(p[0] - col_offset, p[1] - row_offset) for p in pts_col_row]
    ys = [p[1] for p in shifted]
    r_min = max(0, math.floor(min(ys)))
    r_max = min(height, math.ceil(max(ys)) + 1)
    if r_min >= r_max:
        return mask

    cols_grid = np.arange(width, dtype=np.float64)
    edges: List[Tuple[float, float, float, float]] = []
    for i in range(n):
        x1, y1 = shifted[i]
        x2, y2 = shifted[(i + 1) % n]
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if y2 > y1:
            edges.append((x1, y1, x2, y2))

    for r in range(r_min, r_max):
        y_local = float(r)
        row_mask = np.zeros(width, dtype=bool)
        any_cross = False
        for x1, y1, x2, y2 in edges:
            if y1 <= y_local < y2:
                x_int = (x2 - x1) * (y_local - y1) / (y2 - y1) + x1
                row_mask ^= cols_grid < x_int
                any_cross = True
        if any_cross:
            mask[r, :] = row_mask
    return mask


def rasterize_annotation_to_region_masks(
    document: Dict[str, Any],
    *,
    full_cube: bool = False,
    require_known_sample: bool = True,
) -> RasterizedAnnotationResult:
    """Rasterize a validated annotation document onto its exact region or full-cube grid.

    Boundary & Overlap Convention:
        Coordinates ``(column, row)`` represent pixel centers (pixel ``[row=r, col=c]``
        centered at ``(c, r)`` spanning cell ``[c - 0.5, c + 0.5) x [r - 0.5, r + 0.5)``).
        Uses a deterministic top-left half-open pixel-center scanline rule on the local
        region or full-cube ``(row, col)`` pixel grid, subtracting all validated interior
        ``holes``. Same-category polygons are unioned, overlapping different-category
        polygons and zero-pixel masks are explicitly rejected before and during
        rasterization (no silent overwrite or silent empty mask).
    """
    val = validate_annotation_document(
        document,
        allow_empty_template=False,
        enforce_region_bounds=True,
        require_known_sample=require_known_sample,
    )
    if not val.is_valid:
        raise ValueError(f"Cannot rasterize invalid annotation: {'; '.join(val.error_messages())}")

    img_h = int(document["image_dimensions"]["height"])
    img_w = int(document["image_dimensions"]["width"])
    rb = document["region_bounds"]
    r0, r1, c0, c1 = int(rb["row_start"]), int(rb["row_end"]), int(rb["col_start"]), int(rb["col_end"])

    if full_cube:
        out_h, out_w = img_h, img_w
        row_off, col_off = 0, 0
    else:
        out_h, out_w = r1 - r0, c1 - c0
        row_off, col_off = r0, c0

    cat_masks: Dict[str, np.ndarray] = {
        cat: np.zeros((out_h, out_w), dtype=bool) for cat in VALID_ANNOTATION_CATEGORIES
    }

    for poly in document["polygons"]:
        ext_pts = _strip_closing_vertex([(float(p[0]), float(p[1])) for p in poly["exterior"]])
        poly_mask = _rasterize_ring(
            ext_pts, row_offset=row_off, col_offset=col_off, height=out_h, width=out_w
        )
        for hole in poly.get("holes", []):
            h_pts = _strip_closing_vertex([(float(p[0]), float(p[1])) for p in hole])
            hole_mask = _rasterize_ring(
                h_pts, row_offset=row_off, col_offset=col_off, height=out_h, width=out_w
            )
            poly_mask &= ~hole_mask
        cat_masks[poly["category"]] |= poly_mask

    raw_leaf = cat_masks["leaf"]
    raw_non_leaf = cat_masks["non_leaf"]
    raw_amb = cat_masks["ambiguous"]

    multi_cat_count = int(
        np.count_nonzero(
            (raw_leaf.astype(np.int32) + raw_non_leaf.astype(np.int32) + raw_amb.astype(np.int32)) > 1
        )
    )
    if multi_cat_count > 0:
        raise ValueError(
            f"Rasterization aborted for region '{document.get('region_id')}': "
            f"{multi_cat_count} pixel(s) overlap across multiple annotation categories."
        )

    ambiguous_mask = raw_amb
    non_leaf_mask = raw_non_leaf
    leaf_mask = raw_leaf
    unannotated_mask = ~(ambiguous_mask | non_leaf_mask | leaf_mask)

    label_map = np.zeros((out_h, out_w), dtype=np.uint8)
    label_map[non_leaf_mask] = RASTER_NON_LEAF
    label_map[leaf_mask] = RASTER_LEAF
    label_map[ambiguous_mask] = RASTER_AMBIGUOUS

    return RasterizedAnnotationResult(
        region_id=str(document["region_id"]),
        sample_id=str(document["sample_id"]),
        height=out_h,
        width=out_w,
        row_start=r0,
        row_end=r1,
        col_start=c0,
        col_end=c1,
        leaf_mask=leaf_mask,
        non_leaf_mask=non_leaf_mask,
        ambiguous_mask=ambiguous_mask,
        unannotated_mask=unannotated_mask,
        label_map=label_map,
        overlapping_category_pixels=multi_cat_count,
    )
