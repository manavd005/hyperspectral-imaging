"""
Real ENVI Header & HySpex Binary Cube Loader (Task 6.1).

Supports ENVI .hdr metadata files paired with BIL (and BIP/BSQ) .hyspex binary
hyperspectral cubes, preserving native orientation (lines, samples, bands),
little-endian uint16 raw DN dtype, full wavelength vectors, data-ignore values,
and acquisition metadata without fabricating missing fields or reading JPG previews.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any, BinaryIO, Dict, Optional, Tuple

import numpy as np

from src.data.cube import HyperspectralCube

_ENVI_DTYPE_BASE: Dict[int, str] = {
    1: "u1",
    2: "i2",
    3: "i4",
    4: "f4",
    5: "f8",
    12: "u2",
    13: "u4",
    14: "i8",
    15: "u8",
}

_PREVIEW_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


@dataclass
class EnviHeader:
    """Parsed ENVI .hdr metadata preserving spectral and acquisition fields."""

    hdr_path: str
    samples: int
    lines: int
    bands: int
    data_type: int
    interleave: str
    header_offset: int = 0
    byte_order: int = 0
    wavelengths: Optional[np.ndarray] = None
    wavelength_units: str = "nm"
    wavelength_units_explicit: Optional[str] = None
    data_ignore_value: Optional[float] = None
    default_bands: Optional[Tuple[int, ...]] = None
    acquisition_date: Optional[str] = None
    acquisition_start_time: Optional[str] = None
    sensor_id: Optional[str] = None
    pixel_size_x: Optional[float] = None
    pixel_size_y: Optional[float] = None
    description_fields: Dict[str, str] = field(default_factory=dict)
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def numpy_dtype(self) -> np.dtype:
        base = _ENVI_DTYPE_BASE.get(self.data_type)
        if base is None:
            raise ValueError(f"Unsupported ENVI data type code: {self.data_type}")
        if base == "u1":
            return np.dtype("u1")
        endian = ">" if int(self.byte_order) == 1 else "<"
        return np.dtype(f"{endian}{base}")

    @property
    def expected_payload_bytes(self) -> int:
        return int(self.lines) * int(self.samples) * int(self.bands) * self.numpy_dtype.itemsize

    @property
    def expected_file_bytes(self) -> int:
        return int(self.header_offset) + self.expected_payload_bytes

    def to_summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "hdr_path": self.hdr_path,
            "samples": self.samples,
            "lines": self.lines,
            "bands": self.bands,
            "data_type": self.data_type,
            "interleave": self.interleave,
            "header_offset": self.header_offset,
            "byte_order": self.byte_order,
            "wavelength_units": self.wavelength_units,
            "data_ignore_value": self.data_ignore_value,
            "acquisition_date": self.acquisition_date,
            "acquisition_start_time": self.acquisition_start_time,
            "sensor_id": self.sensor_id,
            "pixel_size_x": self.pixel_size_x,
            "pixel_size_y": self.pixel_size_y,
        }
        if self.wavelengths is not None and len(self.wavelengths) > 0:
            out["wavelength_count"] = int(len(self.wavelengths))
            out["wavelength_min"] = float(np.min(self.wavelengths))
            out["wavelength_max"] = float(np.max(self.wavelengths))
        return out


@dataclass
class BinaryPayloadInspection:
    """File-size and line-level zero-payload diagnostic for an ENVI binary cube."""

    binary_path: str
    exists: bool
    actual_bytes: int = 0
    expected_bytes: int = 0
    size_matches_hdr: bool = False
    is_truncated: bool = False
    is_oversized: bool = False
    total_lines: int = 0
    zero_lines_count: int = 0
    non_zero_lines_count: int = 0
    is_all_zero: bool = False
    is_partial_zero: bool = False
    error_message: str = ""

    @property
    def is_valid_non_zero(self) -> bool:
        return (
            self.exists
            and self.size_matches_hdr
            and not self.is_all_zero
            and not self.is_partial_zero
            and not self.error_message
        )


def _parse_brace_block(text: str, key: str) -> Optional[str]:
    match = re.search(rf"(?is)^\s*{re.escape(key)}\s*=\s*\{{([^}}]*)\}}", text, flags=re.MULTILINE)
    if match:
        return match.group(1)
    match = re.search(rf"(?is)\b{re.escape(key)}\s*=\s*\{{([^}}]*)\}}", text)
    return match.group(1) if match else None


def _parse_scalar(text: str, key: str) -> Optional[str]:
    match = re.search(rf"(?im)^\s*{re.escape(key)}\s*=\s*([^\r\n{{}}]+)", text)
    return match.group(1).strip() if match else None


def _try_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _try_int(val: Optional[str]) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except ValueError:
        return None


def parse_envi_header_text(text: str, hdr_path: str = "<memory>") -> EnviHeader:
    """Parse ENVI .hdr ASCII text into a structured EnviHeader without re-reading disk."""
    samples = _try_int(_parse_scalar(text, "samples"))
    lines = _try_int(_parse_scalar(text, "lines"))
    bands = _try_int(_parse_scalar(text, "bands"))
    data_type = _try_int(_parse_scalar(text, "data type"))
    interleave_raw = _parse_scalar(text, "interleave")
    header_offset = _try_int(_parse_scalar(text, "header offset"))
    byte_order = _try_int(_parse_scalar(text, "byte order"))

    missing = [
        name
        for name, val in (
            ("samples", samples),
            ("lines", lines),
            ("bands", bands),
            ("data type", data_type),
            ("interleave", interleave_raw),
        )
        if val is None
    ]
    if missing:
        raise ValueError(f"ENVI header '{hdr_path}' missing required field(s): {missing}")

    assert samples is not None and lines is not None and bands is not None and data_type is not None
    interleave = str(interleave_raw).strip().lower()
    if samples <= 0 or lines <= 0 or bands <= 0:
        raise ValueError(
            f"ENVI header '{hdr_path}' has non-positive dimensions: "
            f"lines={lines}, samples={samples}, bands={bands}"
        )

    wl_block = _parse_brace_block(text, "wavelength")
    wavelengths: Optional[np.ndarray] = None
    if wl_block is not None:
        tokens = [t.strip() for t in wl_block.replace("\n", " ").split(",") if t.strip()]
        try:
            wls = np.array([float(t) for t in tokens], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"Failed to parse numeric wavelengths in '{hdr_path}': {exc}") from exc
        if len(wls) != bands:
            raise ValueError(
                f"ENVI header '{hdr_path}' wavelength count ({len(wls)}) does not match bands ({bands})."
            )
        wavelengths = wls

    db_block = _parse_brace_block(text, "default bands")
    default_bands: Optional[Tuple[int, ...]] = None
    if db_block is not None:
        db_tokens = [t.strip() for t in db_block.split(",") if t.strip()]
        try:
            default_bands = tuple(int(t) for t in db_tokens)
        except ValueError:
            default_bands = None

    desc_block = _parse_brace_block(text, "description")
    desc_fields: Dict[str, str] = {}
    if desc_block:
        for raw_line in desc_block.splitlines():
            line = raw_line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                desc_fields[k.strip().rstrip(":")] = v.strip()

    wl_units_raw = _parse_scalar(text, "wavelength units")
    wl_units_explicit = wl_units_raw.strip() if wl_units_raw and wl_units_raw.strip() else None
    wl_units = wl_units_explicit or "nm"
    ignore_val = _try_float(_parse_scalar(text, "data ignore value"))
    acq_date = _parse_scalar(text, "acquisition date")
    acq_time = _parse_scalar(text, "acquisition start time")
    sensor_id = desc_fields.get("ID") or _parse_scalar(text, "sensor type")
    px_x = _try_float(desc_fields.get("Pixelsize x"))
    px_y = _try_float(desc_fields.get("Pixelsize y"))

    raw_meta: Dict[str, Any] = {
        "samples": samples,
        "lines": lines,
        "bands": bands,
        "data_type": data_type,
        "interleave": interleave,
        "header_offset": 0 if header_offset is None else header_offset,
        "byte_order": 0 if byte_order is None else byte_order,
        "wavelength_units": wl_units,
        "wavelength_units_explicit": wl_units_explicit,
        "data_ignore_value": ignore_val,
        "acquisition_date": acq_date,
        "acquisition_start_time": acq_time,
        "sensor_id": sensor_id,
        "pixel_size_x": px_x,
        "pixel_size_y": px_y,
    }

    return EnviHeader(
        hdr_path=hdr_path,
        samples=samples,
        lines=lines,
        bands=bands,
        data_type=data_type,
        interleave=interleave,
        header_offset=0 if header_offset is None else header_offset,
        byte_order=0 if byte_order is None else byte_order,
        wavelengths=wavelengths,
        wavelength_units=wl_units,
        wavelength_units_explicit=wl_units_explicit,
        data_ignore_value=ignore_val,
        default_bands=default_bands,
        acquisition_date=acq_date,
        acquisition_start_time=acq_time,
        sensor_id=sensor_id,
        pixel_size_x=px_x,
        pixel_size_y=px_y,
        description_fields=desc_fields,
        raw_metadata=raw_meta,
    )


def parse_envi_header(hdr_path: str | Path) -> EnviHeader:
    """Parse an ENVI .hdr file into a structured EnviHeader."""
    path = Path(hdr_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"ENVI header file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_envi_header_text(text, hdr_path=str(path))


def _memmap_shape_and_axes(hdr: EnviHeader) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Map ENVI interleave layout cleanly to (memmap_shape, transpose_to_H_W_B)."""
    layout = {
        "bil": ((hdr.lines, hdr.bands, hdr.samples), (0, 2, 1)),
        "bsq": ((hdr.bands, hdr.lines, hdr.samples), (1, 2, 0)),
        "bip": ((hdr.lines, hdr.samples, hdr.bands), (0, 1, 2)),
    }
    if hdr.interleave not in layout:
        raise ValueError(
            f"Unsupported ENVI interleave '{hdr.interleave}'. Supported: {sorted(layout.keys())}."
        )
    return layout[hdr.interleave]


def _scan_memmap_zero_lines(
    mm: np.memmap,
    hdr: EnviHeader,
    axes: Tuple[int, int, int],
) -> Tuple[int, int]:
    """Scan a read-only memmap for zero-filled scan lines; returns (zero_lines, non_zero_lines)."""
    if hdr.interleave == "bil":
        # Fast two-pass BIL scan: check mid-spectrum band per line (1 page/line),
        # then verify any candidate zero lines across ALL bands (zero false positives).
        mid_band = hdr.bands // 2
        non_zero_mask = np.any(mm[:, mid_band, :] != 0, axis=1)
        cand_zero = np.where(~non_zero_mask)[0]
        if cand_zero.size > 0:
            non_zero_mask[cand_zero] = np.any(mm[cand_zero, :, :] != 0, axis=(1, 2))
    else:
        cube_view = mm.transpose(axes)
        non_zero_mask = np.zeros(hdr.lines, dtype=bool)
        chunk = 128
        for r0 in range(0, hdr.lines, chunk):
            r1 = min(hdr.lines, r0 + chunk)
            non_zero_mask[r0:r1] = np.any(cube_view[r0:r1, :, :] != 0, axis=(1, 2))
    non_zero_lines = int(np.count_nonzero(non_zero_mask))
    zero_lines = int(hdr.lines - non_zero_lines)
    return zero_lines, non_zero_lines


def inspect_envi_binary(
    binary_path: str | Path,
    hdr: EnviHeader,
    scan_zero_lines: bool = True,
) -> BinaryPayloadInspection:
    """Validate binary size against ENVI .hdr and detect zero-filled / truncated payloads."""
    path = Path(binary_path)
    if path.suffix.lower() in _PREVIEW_EXTENSIONS:
        raise ValueError(
            f"Preview image '{path.name}' is not a binary hyperspectral cube; JPG/PNG files cannot be loaded as cubes."
        )

    expected = hdr.expected_file_bytes
    if not path.exists() or not path.is_file():
        return BinaryPayloadInspection(
            binary_path=str(path),
            exists=False,
            expected_bytes=expected,
            total_lines=hdr.lines,
            error_message=f"Hyperspectral binary file missing: {path}",
        )

    actual = int(path.stat().st_size)
    is_trunc = actual < expected
    is_over = actual > expected
    size_ok = actual == expected

    if is_trunc:
        return BinaryPayloadInspection(
            binary_path=str(path),
            exists=True,
            actual_bytes=actual,
            expected_bytes=expected,
            size_matches_hdr=False,
            is_truncated=True,
            total_lines=hdr.lines,
            error_message=(
                f"Truncated binary '{path.name}': found {actual} bytes, "
                f"expected {expected} bytes (offset={hdr.header_offset}, "
                f"shape=({hdr.lines}, {hdr.samples}, {hdr.bands}), dtype={hdr.numpy_dtype})."
            ),
        )

    zero_lines = 0
    non_zero_lines = hdr.lines
    if scan_zero_lines:
        mm_shape, axes = _memmap_shape_and_axes(hdr)
        mm = np.memmap(path, dtype=hdr.numpy_dtype, mode="r", offset=hdr.header_offset, shape=mm_shape)
        try:
            zero_lines, non_zero_lines = _scan_memmap_zero_lines(mm, hdr, axes)
        finally:
            mmap_handle = getattr(mm, "_mmap", None)
            del mm
            if mmap_handle is not None:
                mmap_handle.close()

    return BinaryPayloadInspection(
        binary_path=str(path),
        exists=True,
        actual_bytes=actual,
        expected_bytes=expected,
        size_matches_hdr=size_ok,
        is_truncated=False,
        is_oversized=is_over,
        total_lines=hdr.lines,
        zero_lines_count=zero_lines,
        non_zero_lines_count=non_zero_lines,
        is_all_zero=(non_zero_lines == 0),
        is_partial_zero=(0 < zero_lines < hdr.lines),
    )


def _build_envi_hyperspectral_cube(
    cube_arr: np.ndarray,
    bin_path: Path,
    hdr: EnviHeader,
    zero_lines_count: int,
    is_partial_zero: bool,
    is_all_zero: bool,
    use_memmap: bool,
    radiometric_status: Optional[str],
    radiometric_provenance: Optional[Dict[str, Any]],
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> HyperspectralCube:
    """Assemble standardized HyperspectralCube preserving radiometric policy."""
    resolved_status = "Raw DN (Digital Numbers; not reflectance)"
    status_source = "default_envi_raw_dn"
    if radiometric_status is not None:
        cleaned_status = str(radiometric_status).strip()
        if not cleaned_status:
            raise ValueError("radiometric_status must be a non-empty string when explicitly provided.")
        resolved_status = cleaned_status
        status_source = "caller_supplied"

    meta = dict(hdr.raw_metadata)
    meta.update(
        {
            "format": "ENVI",
            "hdr_path": hdr.hdr_path,
            "binary_path": str(bin_path),
            "default_bands": hdr.default_bands,
            "description_fields": dict(hdr.description_fields),
            "use_memmap": use_memmap,
            "zero_lines_count": zero_lines_count,
            "is_partial_zero": is_partial_zero,
            "is_all_zero": is_all_zero,
            "radiometric_status_source": status_source,
        }
    )
    if extra_metadata:
        meta.update(extra_metadata)
    if radiometric_provenance is not None:
        meta["radiometric_provenance"] = dict(radiometric_provenance)

    return HyperspectralCube(
        cube=cube_arr,
        wavelengths=hdr.wavelengths.copy() if hdr.wavelengths is not None else None,
        wavelength_unit=hdr.wavelength_units or "nm",
        metadata=meta,
        source=str(bin_path),
        radiometric_status=resolved_status,
    )


def load_envi_cube_from_handle(
    binary_handle: BinaryIO,
    hdr: EnviHeader,
    binary_path: str | Path,
    use_memmap: bool = True,
    reject_all_zero: bool = True,
    reject_partial_zero: bool = False,
    radiometric_status: Optional[str] = None,
    radiometric_provenance: Optional[Dict[str, Any]] = None,
    read_only: bool = True,
) -> HyperspectralCube:
    """Load an ENVI cube directly from an already-opened, pre-verified binary handle and parsed EnviHeader.

    Avoids re-opening the binary or header by path so callers performing prior
    cryptographic authentication eliminate open-time path-substitution races.
    """
    bin_path = Path(binary_path)
    actual_bytes = int(os.fstat(binary_handle.fileno()).st_size)
    expected_bytes = hdr.expected_file_bytes
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Binary size mismatch on open handle for '{bin_path.name}': "
            f"found {actual_bytes} bytes, expected {expected_bytes} bytes."
        )

    mm_shape, axes = _memmap_shape_and_axes(hdr)
    mm = np.memmap(
        binary_handle,
        dtype=hdr.numpy_dtype,
        mode="r",
        offset=hdr.header_offset,
        shape=mm_shape,
    )
    close_mm = not use_memmap
    cube_view: Optional[np.ndarray] = None
    try:
        zero_lines = 0
        non_zero_lines = hdr.lines
        if reject_all_zero or reject_partial_zero:
            zero_lines, non_zero_lines = _scan_memmap_zero_lines(mm, hdr, axes)

        is_all_zero = non_zero_lines == 0
        is_partial_zero = 0 < zero_lines < hdr.lines

        if reject_all_zero and is_all_zero:
            close_mm = True
            raise ValueError(
                f"Binary cube '{bin_path.name}' contains an all-zero payload "
                f"({zero_lines}/{hdr.lines} lines are zero)."
            )
        if reject_partial_zero and is_partial_zero:
            close_mm = True
            raise ValueError(
                f"Binary cube '{bin_path.name}' contains partially zero-filled scan lines "
                f"({zero_lines}/{hdr.lines} lines are zero)."
            )

        if use_memmap:
            cube_arr = mm.transpose(axes)
        else:
            cube_view = mm.transpose(axes)
            cube_arr = np.array(cube_view, copy=True)
            if read_only:
                cube_arr.setflags(write=False)

        return _build_envi_hyperspectral_cube(
            cube_arr=cube_arr,
            bin_path=bin_path,
            hdr=hdr,
            zero_lines_count=zero_lines,
            is_partial_zero=is_partial_zero,
            is_all_zero=is_all_zero,
            use_memmap=use_memmap,
            radiometric_status=radiometric_status,
            radiometric_provenance=radiometric_provenance,
            extra_metadata={
                "loaded_from_verified_fd": True,
                "memmap_mode": "r" if use_memmap else ("ram_copy_readonly" if read_only else "ram_copy"),
            },
        )
    except Exception:
        close_mm = True
        raise
    finally:
        if close_mm:
            mmap_handle = getattr(mm, "_mmap", None)
            del cube_view, mm
            if mmap_handle is not None:
                mmap_handle.close()


def load_envi_cube(
    binary_path: str | Path,
    hdr_path: Optional[str | Path] = None,
    use_memmap: bool = True,
    reject_all_zero: bool = True,
    reject_partial_zero: bool = False,
    radiometric_status: Optional[str] = None,
    radiometric_provenance: Optional[Dict[str, Any]] = None,
) -> HyperspectralCube:
    """Load an ENVI .hdr + binary cube into a native HyperspectralCube.

    Preserves native (height=lines, width=samples, bands=bands) orientation,
    original dtype, wavelengths, data_ignore_value, and acquisition metadata.
    Rejects JPG previews, missing headers, truncated binaries, and (by default)
    zero-filled payloads.

    Unless the caller explicitly supplies validated ``radiometric_status``
    metadata, the loader conservatively defaults to
    ``"Raw DN (Digital Numbers; not reflectance)"`` and never infers reflectance
    from filenames alone.
    """
    bin_path = Path(binary_path)
    if bin_path.suffix.lower() in _PREVIEW_EXTENSIONS:
        raise ValueError(
            f"Refusing to load preview image '{bin_path}' as hyperspectral data."
        )

    resolved_hdr = Path(hdr_path) if hdr_path is not None else bin_path.with_suffix(".hdr")
    hdr = parse_envi_header(resolved_hdr)
    insp = inspect_envi_binary(bin_path, hdr, scan_zero_lines=(reject_all_zero or reject_partial_zero))

    if not insp.exists or insp.is_truncated:
        raise ValueError(insp.error_message or f"Binary file unreadable: {bin_path}")
    if insp.is_oversized:
        raise ValueError(
            f"Binary size mismatch for '{bin_path.name}': found {insp.actual_bytes} bytes, "
            f"expected {insp.expected_bytes} bytes."
        )
    if reject_all_zero and insp.is_all_zero:
        raise ValueError(
            f"Binary cube '{bin_path.name}' contains an all-zero payload "
            f"({insp.zero_lines_count}/{insp.total_lines} lines are zero)."
        )
    if reject_partial_zero and insp.is_partial_zero:
        raise ValueError(
            f"Binary cube '{bin_path.name}' contains partially zero-filled scan lines "
            f"({insp.zero_lines_count}/{insp.total_lines} lines are zero)."
        )

    mm_shape, axes = _memmap_shape_and_axes(hdr)
    mm = np.memmap(
        bin_path,
        dtype=hdr.numpy_dtype,
        mode="r",
        offset=hdr.header_offset,
        shape=mm_shape,
    )
    if use_memmap:
        cube_arr = mm.transpose(axes)
    else:
        cube_view: Optional[np.ndarray] = mm.transpose(axes)
        try:
            cube_arr = np.array(cube_view, copy=True)
        finally:
            mmap_handle = getattr(mm, "_mmap", None)
            del cube_view, mm
            if mmap_handle is not None:
                mmap_handle.close()

    return _build_envi_hyperspectral_cube(
        cube_arr=cube_arr,
        bin_path=bin_path,
        hdr=hdr,
        zero_lines_count=insp.zero_lines_count,
        is_partial_zero=insp.is_partial_zero,
        is_all_zero=insp.is_all_zero,
        use_memmap=use_memmap,
        radiometric_status=radiometric_status,
        radiometric_provenance=radiometric_provenance,
    )
