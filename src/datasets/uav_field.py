"""
UAV Hyperspectral Field Monitoring Module — UAVINE Dataset (Task 10C).

Supports memory-mapped loading and scientific exploration of single georeferenced
UAV flight-line ENVI cubes (Specim AFX-10, 224 bands, ~397–1004 nm, UTM Zone 34N)
under `datasets/uav_field_poc/` without modifying existing datasets or loading
multi-gigabyte raw cubes eagerly into RAM.

Scientific Guardrails:
- Preserves true radiometric provenance (scaled at-sensor radiance vs. surface
  reflectance) parsed directly from ENVI `.hdr` metadata.
- Computes only wavelength-supported normalized ratio indices (NDVI, NDRE,
  GNDVI, PRI). Marks SAVI Unavailable on non-reflectance radiance cubes and keeps
  SWIR NDWI (1240 nm) strictly Unavailable.
- Canopy condition tiers reflect optical NDVI greenness ranges only and never
  claim disease diagnosis or fabricated stress/pathology labels.
- Uses geospatial UTM coordinates only when verified in `.hdr` `map info`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import zlib

import numpy as np

from src.data.envi_loader import EnviHeader, _memmap_shape_and_axes, parse_envi_header
from src.vegetation.indices import _safe_normalized_difference, compute_index_statistics
from src.vegetation.wavelength_selection import find_nearest_band

DEFAULT_UAV_FIELD_DIR = Path(__file__).resolve().parents[2] / "datasets" / "uav_field_poc"
UAVINE_DATASET_DOI = "10.5281/zenodo.24440224"
UAVINE_REPOSITORY_URL = "https://github.com/aelsaer/uavine"
UAVINE_LICENSE = "CC-BY-4.0 (Zenodo dataset) / BSD-3-Clause (UAVINE repository)"


@dataclass(frozen=True)
class EnviMapInfo:
    """Verified geospatial tie-point and GSD parsed from ENVI `map info`."""

    projection_name: str
    ref_pixel_x: float
    ref_pixel_y: float
    tie_easting_m: float
    tie_northing_m: float
    pixel_size_x_m: float
    pixel_size_y_m: float
    utm_zone: Optional[int]
    hemisphere: Optional[str]
    datum: str
    units: str

    def pixel_bounds_to_utm(
        self,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
    ) -> Dict[str, float]:
        """Convert 0-indexed pixel slice `[row_start:row_end, col_start:col_end)` to UTM meters."""
        # ENVI `map info` uses 1-based tie-point coordinates `(ref_pixel_x, ref_pixel_y)`
        # corresponding to the upper-left corner pixel center/tie `(col0 = ref_pixel_x - 1, row0 = ref_pixel_y - 1)`.
        dx0 = float(col_start) - (self.ref_pixel_x - 1.0)
        dx1 = float(col_end) - (self.ref_pixel_x - 1.0)
        dy0 = float(row_start) - (self.ref_pixel_y - 1.0)
        dy1 = float(row_end) - (self.ref_pixel_y - 1.0)

        west = self.tie_easting_m + dx0 * self.pixel_size_x_m
        east = self.tie_easting_m + dx1 * self.pixel_size_x_m
        north = self.tie_northing_m - dy0 * self.pixel_size_y_m
        south = self.tie_northing_m - dy1 * self.pixel_size_y_m
        return {
            "west_easting_m": round(west, 3),
            "east_easting_m": round(east, 3),
            "north_northing_m": round(north, 3),
            "south_northing_m": round(south, 3),
            "width_m": round(abs(east - west), 2),
            "height_m": round(abs(north - south), 2),
        }


@dataclass(frozen=True)
class UavFlightEntry:
    """Descriptor for one discovered UAV flight-line cube inside `datasets/uav_field_poc/`."""

    flight_id: str
    display_name: str
    dat_path: Path
    hdr_path: Path
    nav_txt_path: Optional[Path]
    expected_dat_crc32: Optional[int] = None


CANOPY_CONDITION_LEGEND: List[Dict[str, Any]] = [
    {
        "id": 0,
        "key": "no_data",
        "label": "Outside Swath / No-Data",
        "color": "#111827",
        "description": "Zero-filled outer border of the georectified pushbroom flight strip.",
    },
    {
        "id": 1,
        "key": "bare_soil_shadow",
        "label": "Bare Soil / Path / Deep Shadow (NDVI < 0.20)",
        "color": "#9ca3af",
        "description": "Inter-row soil, tracks, or dark shadowed ground with low green vegetation signal.",
    },
    {
        "id": 2,
        "key": "sparse_low_vigor",
        "label": "Sparse / Low-Greenness Foliage (0.20 ≤ NDVI < 0.45)",
        "color": "#eab308",
        "description": "Mixed canopy edges or sparse leaf cover; optical greenness tier only (not a diagnosis).",
    },
    {
        "id": 3,
        "key": "moderate_canopy",
        "label": "Moderate Canopy Greenness (0.45 ≤ NDVI < 0.65)",
        "color": "#65a30d",
        "description": "Active vineyard vine rows showing moderate chlorophyll/NIR contrast.",
    },
    {
        "id": 4,
        "key": "dense_canopy",
        "label": "Dense High-Greenness Canopy (NDVI ≥ 0.65)",
        "color": "#15803d",
        "description": "Closed, vigorous vineyard foliage rows with strong red-absorption and NIR scattering.",
    },
]

_CANOPY_COLORS_RGB = np.array(
    [
        [17, 24, 39],     # 0 no_data
        [156, 163, 175],  # 1 bare soil
        [234, 179, 8],    # 2 sparse
        [101, 163, 13],   # 3 moderate
        [21, 128, 61],    # 4 dense
    ],
    dtype=np.uint8,
)

UAV_INDEX_DESCRIPTIONS: Dict[str, str] = {
    "NDVI": (
        "Normalized Difference Vegetation Index compares NIR canopy scattering (~800 nm) against red absorption "
        "(~665 nm) to highlight vineyard rows versus bare inter-row soil."
    ),
    "NDRE": (
        "Normalized Difference Red-Edge uses the steep ~705 nm chlorophyll transition and remains responsive "
        "along dense vineyard rows where broad red bands saturate."
    ),
    "GNDVI": (
        "Green NDVI contrasts NIR (~800 nm) with green (~550 nm) radiance, reflecting canopy leaf greenness "
        "and chlorophyll density across the flight strip."
    ),
    "PRI": (
        "Photochemical Reflectance Index compares 531 nm and 569 nm radiance; lower values track xanthophyll "
        "light-use shifts or sunlit canopy vs. soil differences."
    ),
}


def parse_envi_map_info(hdr_text: str) -> Optional[EnviMapInfo]:
    """Parse verified ENVI `map info = {...}` block if present and complete."""
    match = re.search(r"(?is)^\s*map info\s*=\s*\{([^}]*)\}", hdr_text, flags=re.MULTILINE)
    if not match:
        return None
    parts = [p.strip() for p in match.group(1).split(",") if p.strip()]
    if len(parts) < 7:
        return None
    try:
        proj = parts[0]
        ref_x = float(parts[1])
        ref_y = float(parts[2])
        tie_e = float(parts[3])
        tie_n = float(parts[4])
        px_x = float(parts[5])
        px_y = float(parts[6])
    except ValueError:
        return None

    utm_zone: Optional[int] = None
    hemi: Optional[str] = None
    datum = "Unknown"
    units = "Meters"
    if len(parts) >= 8:
        try:
            utm_zone = int(parts[7])
        except ValueError:
            utm_zone = None
    if len(parts) >= 9:
        hemi = parts[8]
    if len(parts) >= 10:
        datum = parts[9]
    for token in parts[7:]:
        if token.lower().startswith("units="):
            units = token.split("=", 1)[1].strip()
    return EnviMapInfo(
        projection_name=proj,
        ref_pixel_x=ref_x,
        ref_pixel_y=ref_y,
        tie_easting_m=tie_e,
        tie_northing_m=tie_n,
        pixel_size_x_m=px_x,
        pixel_size_y_m=px_y,
        utm_zone=utm_zone,
        hemisphere=hemi,
        datum=datum,
        units=units,
    )


def parse_navigation_summary(txt_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Summarize verified WGS-84 flight-track metadata from an AISA `.txt` navigation table."""
    if txt_path is None or not txt_path.exists() or not txt_path.is_file():
        return None
    lats: List[float] = []
    lons: List[float] = []
    alts: List[float] = []
    headings: List[float] = []
    with txt_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.lower().startswith("aisa"):
                continue
            cols = stripped.split()
            if len(cols) < 6:
                continue
            try:
                lats.append(float(cols[2]))
                lons.append(float(cols[3]))
                alts.append(float(cols[4]))
                headings.append(float(cols[5]))
            except ValueError:
                continue
    if not lats:
        return None
    return {
        "source_file": txt_path.name,
        "line_records": len(lats),
        "lat_min": round(min(lats), 6),
        "lat_max": round(max(lats), 6),
        "lon_min": round(min(lons), 6),
        "lon_max": round(max(lons), 6),
        "altitude_min_m": round(min(alts), 2),
        "altitude_max_m": round(max(alts), 2),
        "mean_heading_deg": round(float(np.mean(headings)), 2),
        "coordinate_system": "WGS 84 (lat/lon/altitude)",
    }


def _infer_radiometric_provenance(hdr: EnviHeader, hdr_text: str) -> Tuple[str, bool, str]:
    """Determine actual physical quantity stored in the ENVI cube from its header."""
    desc_lower = hdr_text.lower()
    if "reflectance" in desc_lower and "radiance" not in desc_lower:
        return "Reflectance", True, "Calibrated Surface Reflectance"
    if "radiance" in desc_lower:
        unit_match = re.search(r"radiance\s*(\([^)]+\)\*?[0-9.]*)", hdr_text, flags=re.IGNORECASE)
        unit_hint = unit_match.group(1).strip() if unit_match else "(mW/cm^2*str*um)*1000"
        return (
            f"Radiance {unit_hint}",
            False,
            f"Calibrated At-Sensor Radiance {unit_hint}",
        )
    return "Raw / Unspecified ENVI Units", False, "Raw DN / Unspecified Units"


def discover_uav_flights(dataset_root: Path | str = DEFAULT_UAV_FIELD_DIR) -> List[UavFlightEntry]:
    """Discover all complete `.hdr` + `.dat` UAV flight-line datasets under `dataset_root`."""
    root = Path(dataset_root)
    if not root.exists() or not root.is_dir():
        return []

    flights: List[UavFlightEntry] = []
    for hdr_path in sorted(root.rglob("*.hdr")):
        dat_path = hdr_path.with_suffix(".dat")
        if not dat_path.exists() or not dat_path.is_file():
            continue
        txt_path = hdr_path.with_suffix(".txt")
        stem = hdr_path.stem
        rel_parent = hdr_path.parent.name
        display = stem.replace("korinthos_", "").replace("_2023-rect", "").replace("_", " ").title()
        if rel_parent and rel_parent != root.name:
            display = f"{display} ({rel_parent.replace('_', ' ')})"
        flights.append(
            UavFlightEntry(
                flight_id=stem,
                display_name=display,
                dat_path=dat_path,
                hdr_path=hdr_path,
                nav_txt_path=txt_path if txt_path.exists() else None,
            )
        )
    return flights


def verify_uav_file_crc32(file_path: Path) -> int:
    """Stream CRC32 of a large binary file using bounded 1 MB chunks."""
    crc = 0
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


class UavFieldCube:
    """Memory-mapped read-only wrapper for large georeferenced UAV ENVI cubes."""

    def __init__(self, entry: UavFlightEntry) -> None:
        self.entry = entry
        hdr_text = entry.hdr_path.read_text(encoding="utf-8", errors="replace")
        self.hdr_text = hdr_text
        self.hdr: EnviHeader = parse_envi_header(entry.hdr_path)
        if self.hdr.wavelengths is None:
            raise ValueError(f"UAV ENVI header '{entry.hdr_path.name}' lacks calibrated wavelengths.")

        actual_bytes = int(entry.dat_path.stat().st_size)
        expected_bytes = self.hdr.expected_file_bytes
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Binary size mismatch for '{entry.dat_path.name}': found {actual_bytes:,} bytes, "
                f"expected {expected_bytes:,} bytes."
            )

        self.map_info: Optional[EnviMapInfo] = parse_envi_map_info(hdr_text)
        self.nav_summary: Optional[Dict[str, Any]] = parse_navigation_summary(entry.nav_txt_path)
        self.radiometric_status, self.is_radiometric_reflectance, self.spectral_quantity_label = (
            _infer_radiometric_provenance(self.hdr, hdr_text)
        )

        # Open read-only memmap in native ENVI interleave layout (zero dense RAM allocation)
        mm_shape, axes = _memmap_shape_and_axes(self.hdr)
        self._mm: np.memmap = np.memmap(
            entry.dat_path,
            dtype=self.hdr.numpy_dtype,
            mode="r",
            offset=self.hdr.header_offset,
            shape=mm_shape,
        )
        self._axes = axes
        self._footprint_cache: Optional[np.ndarray] = None

    @property
    def height(self) -> int:
        return int(self.hdr.lines)

    @property
    def width(self) -> int:
        return int(self.hdr.samples)

    @property
    def bands(self) -> int:
        return int(self.hdr.bands)

    @property
    def wavelengths(self) -> np.ndarray:
        assert self.hdr.wavelengths is not None
        return self.hdr.wavelengths

    def close(self) -> None:
        """Close underlying memmap cleanly."""
        mm = getattr(self, "_mm", None)
        if mm is not None:
            handle = getattr(mm, "_mmap", None)
            self._mm = None  # type: ignore[assignment]
            del mm
            if handle is not None:
                handle.close()

    def get_band_2d(self, band_idx: int) -> np.ndarray:
        """Read a single 2D spatial slice `(height, width)` as `float32` without loading whole cube."""
        if not (0 <= band_idx < self.bands):
            raise IndexError(f"Band index {band_idx} out of range [0, {self.bands}).")
        if self.hdr.interleave == "bil":
            arr = self._mm[:, band_idx, :]
        elif self.hdr.interleave == "bsq":
            arr = self._mm[band_idx, :, :]
        else:
            arr = self._mm[:, :, band_idx]
        return np.asarray(arr, dtype=np.float32)

    def get_region_cube(
        self,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
    ) -> np.ndarray:
        """Read a compact `(roi_h, roi_w, bands)` `float32` slice directly from memmap."""
        if not (0 <= row_start < row_end <= self.height and 0 <= col_start < col_end <= self.width):
            raise ValueError(
                f"Region rows=[{row_start}, {row_end}), cols=[{col_start}, {col_end}) "
                f"exceed UAV flight strip shape ({self.height}, {self.width})."
            )
        if self.hdr.interleave == "bil":
            # (lines, bands, samples) -> slice (row, :, col) then transpose to (row, col, band)
            patch = np.transpose(self._mm[row_start:row_end, :, col_start:col_end], (0, 2, 1))
        elif self.hdr.interleave == "bsq":
            patch = np.transpose(self._mm[:, row_start:row_end, col_start:col_end], (1, 2, 0))
        else:
            patch = self._mm[row_start:row_end, col_start:col_end, :]
        return np.asarray(patch, dtype=np.float32)

    def get_valid_footprint(self) -> np.ndarray:
        """Identify genuine imaged pixels vs. zero-padded georectified swath corners."""
        if self._footprint_cache is not None:
            return self._footprint_cache

        probe_targets = [460.0, 550.0, 665.0, 705.0, 800.0]
        footprint = np.zeros((self.height, self.width), dtype=bool)
        ignore_val = self.hdr.data_ignore_value
        for wl in probe_targets:
            sel = find_nearest_band(self.wavelengths, wl, tolerance_nm=25.0)
            if sel.band_index is not None:
                b2d = self.get_band_2d(sel.band_index)
                band_valid = np.isfinite(b2d) & (b2d > 0.0)
                if ignore_val is not None:
                    band_valid &= b2d != ignore_val
                footprint |= band_valid
        self._footprint_cache = footprint
        return footprint


def _build_stretched_composite(
    bands_2d: Tuple[np.ndarray, np.ndarray, np.ndarray],
    valid_mask: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.5,
) -> np.ndarray:
    """Create a 3-channel [0, 1] RGB composite stretched robustly over `valid_mask` only."""
    h, w = valid_mask.shape
    out = np.full((h, w, 3), 17.0 / 255.0, dtype=np.float32)
    valid_count = int(np.count_nonzero(valid_mask))
    if valid_count == 0:
        return out

    for ch_idx, band in enumerate(bands_2d):
        vals = band[valid_mask & np.isfinite(band)]
        if vals.size == 0:
            continue
        lo = float(np.percentile(vals, p_low))
        hi = float(np.percentile(vals, p_high))
        scale = max(1e-6, hi - lo)
        norm = np.clip((band - lo) / scale, 0.0, 1.0)
        ch = out[:, :, ch_idx]
        ch[valid_mask] = norm[valid_mask]
    return out


def compute_uav_composites(uav_cube: UavFieldCube, tolerance_nm: float = 20.0) -> Dict[str, Any]:
    """Generate true-color RGB and CIR false-color composites from calibrated wavelength bands."""
    wls = uav_cube.wavelengths
    footprint = uav_cube.get_valid_footprint()

    sel_r = find_nearest_band(wls, 650.0, tolerance_nm=tolerance_nm)
    sel_g = find_nearest_band(wls, 550.0, tolerance_nm=tolerance_nm)
    sel_b = find_nearest_band(wls, 465.0, tolerance_nm=tolerance_nm)
    sel_nir = find_nearest_band(wls, 800.0, tolerance_nm=tolerance_nm)

    if any(s.band_index is None for s in (sel_r, sel_g, sel_b, sel_nir)):
        raise ValueError("Required RGB/CIR wavelengths (465, 550, 650, 800 nm) not available within tolerance.")

    assert sel_r.band_index is not None and sel_g.band_index is not None
    assert sel_b.band_index is not None and sel_nir.band_index is not None

    r_2d = uav_cube.get_band_2d(sel_r.band_index)
    g_2d = uav_cube.get_band_2d(sel_g.band_index)
    b_2d = uav_cube.get_band_2d(sel_b.band_index)
    nir_2d = uav_cube.get_band_2d(sel_nir.band_index)

    rgb = _build_stretched_composite((r_2d, g_2d, b_2d), footprint)
    cir = _build_stretched_composite((nir_2d, r_2d, g_2d), footprint)

    return {
        "rgb": rgb,
        "cir": cir,
        "valid_footprint": footprint,
        "bands_nm": {
            "rgb": [
                round(float(sel_r.selected_wavelength or 0.0), 2),
                round(float(sel_g.selected_wavelength or 0.0), 2),
                round(float(sel_b.selected_wavelength or 0.0), 2),
            ],
            "cir": [
                round(float(sel_nir.selected_wavelength or 0.0), 2),
                round(float(sel_r.selected_wavelength or 0.0), 2),
                round(float(sel_g.selected_wavelength or 0.0), 2),
            ],
        },
    }


def classify_canopy_condition_map(ndvi_map: np.ndarray, valid_footprint: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Classify optical NDVI greenness tiers within valid flight swath (`0..4`)."""
    labels = np.zeros(ndvi_map.shape, dtype=np.uint8)
    valid = valid_footprint & np.isfinite(ndvi_map)
    labels[valid & (ndvi_map < 0.20)] = 1
    labels[valid & (ndvi_map >= 0.20) & (ndvi_map < 0.45)] = 2
    labels[valid & (ndvi_map >= 0.45) & (ndvi_map < 0.65)] = 3
    labels[valid & (ndvi_map >= 0.65)] = 4
    rgb = _CANOPY_COLORS_RGB[labels].astype(np.float32) / 255.0
    return labels, rgb


def compute_uav_vegetation_indices(
    uav_cube: UavFieldCube,
    tolerance_nm: float = 20.0,
) -> Dict[str, Any]:
    """Compute supported normalized ratio indices (NDVI, NDRE, GNDVI, PRI) over valid flight swath."""
    wls = uav_cube.wavelengths
    footprint = uav_cube.get_valid_footprint()

    specs = [
        ("NDVI", "(NIR - RED) / (NIR + RED)", [("NIR", 800.0), ("RED", 665.0)], tolerance_nm),
        ("NDRE", "(NIR - RED_EDGE) / (NIR + RED_EDGE)", [("NIR", 800.0), ("RED_EDGE", 705.0)], tolerance_nm),
        ("GNDVI", "(NIR - GREEN) / (NIR + GREEN)", [("NIR", 800.0), ("GREEN", 550.0)], tolerance_nm),
        ("PRI", "(B531 - B570) / (B531 + B570)", [("B531", 531.0), ("B570", 570.0)], min(15.0, tolerance_nm)),
    ]

    band_cache: Dict[int, np.ndarray] = {}

    def _get_cached_band(idx: int) -> np.ndarray:
        if idx not in band_cache:
            band_cache[idx] = uav_cube.get_band_2d(idx)
        return band_cache[idx]

    results: List[Dict[str, Any]] = []
    maps_by_name: Dict[str, np.ndarray] = {}
    for name, formula, roles, tol in specs:
        sels = {r: find_nearest_band(wls, target_nm, tolerance_nm=tol) for r, target_nm in roles}
        if any(s.band_index is None for s in sels.values()):
            results.append(
                {
                    "name": name,
                    "formula": formula,
                    "status": "Unavailable",
                    "selected_wavelengths": "Unavailable within tolerance",
                    "plain_explanation": UAV_INDEX_DESCRIPTIONS[name],
                    "statistics": None,
                }
            )
            continue

        b_a_idx = sels[roles[0][0]].band_index
        b_b_idx = sels[roles[1][0]].band_index
        assert b_a_idx is not None and b_b_idx is not None
        idx_map = _safe_normalized_difference(_get_cached_band(b_a_idx), _get_cached_band(b_b_idx))
        idx_map[~footprint] = np.nan
        maps_by_name[name] = idx_map
        stats = compute_index_statistics(idx_map, mask=footprint)

        sel_desc = ", ".join(
            f"{role}: {sel.selected_wavelength:.2f} nm"
            for role, sel in sels.items()
            if sel.selected_wavelength is not None
        )
        results.append(
            {
                "name": name,
                "formula": formula,
                "status": "Available",
                "selected_wavelengths": sel_desc,
                "plain_explanation": UAV_INDEX_DESCRIPTIONS[name],
                "statistics": stats.to_dict() if stats else None,
            }
        )

    unavailable: List[Dict[str, str]] = [
        {
            "name": "NDWI",
            "reason": (
                f"Requires ~1240 nm SWIR band, outside this sensor's calibrated range "
                f"({float(wls[0]):.2f}–{float(wls[-1]):.2f} nm); omitted cleanly."
            ),
        }
    ]
    if not uav_cube.is_radiometric_reflectance:
        unavailable.append(
            {
                "name": "SAVI",
                "reason": (
                    f"Omitted because this cube stores {uav_cube.radiometric_status} rather than [0, 1] surface "
                    "reflectance; additive soil constant L=0.5 is non-comparable without atmospheric reflectance conversion."
                ),
            }
        )

    condition_labels: Optional[np.ndarray] = None
    condition_rgb: Optional[np.ndarray] = None
    if "NDVI" in maps_by_name:
        condition_labels, condition_rgb = classify_canopy_condition_map(maps_by_name["NDVI"], footprint)

    return {
        "results": results,
        "maps": maps_by_name,
        "unavailable_indices": unavailable,
        "condition_labels": condition_labels,
        "condition_rgb": condition_rgb,
    }


def extract_uav_region_summary(
    uav_cube: UavFieldCube,
    index_maps: Dict[str, np.ndarray],
    condition_labels: Optional[np.ndarray],
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
) -> Dict[str, Any]:
    """Compute regional spectrum, UTM coordinates (if verified), index stats, and canopy tiers for an ROI."""
    patch = uav_cube.get_region_cube(row_start, row_end, col_start, col_end)
    footprint_patch = uav_cube.get_valid_footprint()[row_start:row_end, col_start:col_end]
    total_px = int(footprint_patch.size)
    valid_px = int(np.count_nonzero(footprint_patch))
    if valid_px == 0:
        raise ValueError("Selected field region falls strictly inside zero-padded border / outside the imaged flight swath.")

    valid_spectra = patch[footprint_patch]
    mean_spec = np.mean(valid_spectra, axis=0)
    std_spec = np.std(valid_spectra, axis=0) if valid_px > 1 else np.zeros(uav_cube.bands, dtype=np.float64)
    q25_spec = np.percentile(valid_spectra, 25, axis=0) if valid_px > 1 else mean_spec.copy()
    q75_spec = np.percentile(valid_spectra, 75, axis=0) if valid_px > 1 else mean_spec.copy()

    regional_indices: Dict[str, Dict[str, float]] = {}
    for idx_name, imap in index_maps.items():
        sub = imap[row_start:row_end, col_start:col_end]
        sub_mask = footprint_patch & np.isfinite(sub)
        stats = compute_index_statistics(sub, mask=sub_mask)
        if stats is not None:
            regional_indices[idx_name] = {
                "mean": round(stats.mean_val, 4),
                "median": round(stats.median_val, 4),
                "std": round(stats.std_val, 4),
                "q25": round(stats.p25_val, 4),
                "q75": round(stats.p75_val, 4),
            }

    condition_breakdown: Dict[str, Dict[str, Any]] = {}
    if condition_labels is not None:
        sub_cond = condition_labels[row_start:row_end, col_start:col_end]
        for item in CANOPY_CONDITION_LEGEND:
            cid = int(item["id"])
            if cid == 0:
                continue
            cnt = int(np.count_nonzero(sub_cond == cid))
            pct = round((100.0 * cnt) / max(1, valid_px), 2)
            condition_breakdown[str(item["key"])] = {
                "label": item["label"],
                "pixels": cnt,
                "pct_of_valid": pct,
                "color": item["color"],
            }

    utm_bounds = (
        uav_cube.map_info.pixel_bounds_to_utm(row_start, row_end, col_start, col_end)
        if uav_cube.map_info is not None
        else None
    )

    return {
        "flight_id": uav_cube.entry.flight_id,
        "bounds_pixels": {
            "row_start": int(row_start),
            "row_end": int(row_end),
            "col_start": int(col_start),
            "col_end": int(col_end),
        },
        "utm_bounds": utm_bounds,
        "total_pixels": total_px,
        "valid_swath_pixels": valid_px,
        "wavelength_unit": "nm",
        "wavelengths": [round(float(w), 4) for w in uav_cube.wavelengths],
        "spectral_quantity": uav_cube.spectral_quantity_label,
        "mean_spectrum": [round(float(v), 4) for v in mean_spec],
        "std_spectrum": [round(float(v), 4) for v in std_spec],
        "q25_spectrum": [round(float(v), 4) for v in q25_spec],
        "q75_spectrum": [round(float(v), 4) for v in q75_spec],
        "regional_indices": regional_indices,
        "condition_breakdown": condition_breakdown,
    }
