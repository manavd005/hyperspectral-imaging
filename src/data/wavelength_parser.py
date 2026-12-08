"""
Wavelength extraction and parser utilities.

Parses spectral band wavelengths from image filenames, directory listings,
and metadata strings according to scientific remote-sensing conventions.

Recognized patterns:
    - Explicit nanometers: 450nm, 450_nm, 705.5nm, band_450nm, B1_450nm
    - Explicit micrometers: 0.705um, 0.705_um, 1.2µm (converted to nm)
    - Wavelength prefixes: wl_450, wavelength_450, lambda_450
    - Band labels with plausible wavelength values: band_450, band450, B450
      (only accepted if value falls into the optical/NIR/SWIR/TIR spectral range: 350-14000 nm)

Scientific Safeguard:
    Numbers that represent sequential band indices (e.g., band_1, band_02)
    are strictly NOT interpreted as wavelengths (1 nm is in the X-ray regime).
    If no unambiguous wavelength can be identified, None is returned to prevent
    silent guessing.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


# Typical remote-sensing optical / VNIR / SWIR / MWIR / TIR wavelength range in nanometers:
MIN_PLAUSIBLE_WAVELENGTH_NM = 350.0
MAX_PLAUSIBLE_WAVELENGTH_NM = 14000.0


def parse_wavelength_from_filename(
    filename_or_path: Union[str, Path],
    min_nm: float = MIN_PLAUSIBLE_WAVELENGTH_NM,
    max_nm: float = MAX_PLAUSIBLE_WAVELENGTH_NM,
) -> Optional[float]:
    """Parse center wavelength in nanometers from a filename or path.

    Args:
        filename_or_path: File name or Path object (e.g., 'band_450nm.tif', '450_nm.tif').
        min_nm: Minimum plausible wavelength boundary in nm (default 350.0).
        max_nm: Maximum plausible wavelength boundary in nm (default 14000.0).

    Returns:
        Float wavelength in nanometers, or None if no valid wavelength is found.
    """
    stem = Path(filename_or_path).stem

    # Pattern 1: Explicit micrometers (e.g. 0.75um, 0.75_um, 0.75µm, 1.2micron) -> convert to nm
    um_match = re.search(
        r"(?:^|[_\-\s])(\d+(?:\.\d+)?)\s*(?:um|µm|microns?|micrometers?)(?:[_\-\s]|$)",
        stem,
        re.IGNORECASE,
    )
    if um_match:
        val_um = float(um_match.group(1))
        val_nm = val_um * 1000.0
        if min_nm <= val_nm <= max_nm:
            return round(val_nm, 3)

    # Pattern 2: Explicit nanometers (e.g., 450nm, 450_nm, 705.5nm, band_450nm, b_450nm)
    nm_match = re.search(
        r"(?:^|[_\-\s]|band|b|wl|lambda)(\d+(?:\.\d+)?)\s*(?:nm|nanometers?)(?:[_\-\s]|$)",
        stem,
        re.IGNORECASE,
    )
    if nm_match:
        val_nm = float(nm_match.group(1))
        if min_nm <= val_nm <= max_nm:
            return round(val_nm, 3)

    # Pattern 3: Explicit wavelength keyword prefix without 'nm' (e.g. wl_450, wavelength_705.5)
    wl_prefix_match = re.search(
        r"(?:wavelength|wl|lambda)[_\-\s]*(\d+(?:\.\d+)?)(?:[_\-\s]|$)",
        stem,
        re.IGNORECASE,
    )
    if wl_prefix_match:
        val_nm = float(wl_prefix_match.group(1))
        if min_nm <= val_nm <= max_nm:
            return round(val_nm, 3)

    # Pattern 4: Band label followed by number (e.g. band_450, band450, band-450, B450, B_450)
    band_match = re.search(
        r"(?:^|[_\-\s])(?:band|b)[_\-\s]*(\d+(?:\.\d+)?)(?:[_\-\s]|$)",
        stem,
        re.IGNORECASE,
    )
    if band_match:
        val = float(band_match.group(1))
        # Validate against plausible remote sensing wavelength range
        # to ensure it's not a sequential index (e.g., band 1, 2, 3...)
        if min_nm <= val <= max_nm:
            return round(val, 3)

    # Pattern 5: Standalone number at the beginning, end, or separated by delimiters
    # e.g., '450.tif', '450_01.tif', 'crop_450.tif'
    standalone_matches = re.findall(r"(?:^|[_\-\s])(\d+(?:\.\d+)?)(?:[_\-\s]|$)", stem)
    for m in standalone_matches:
        try:
            val = float(m)
            if min_nm <= val <= max_nm:
                return round(val, 3)
        except ValueError:
            continue

    return None


def parse_and_sort_band_files(
    file_paths: Sequence[Union[str, Path]],
    user_wavelengths: Optional[Union[Dict[str, float], Sequence[float]]] = None,
) -> Tuple[List[Path], List[float]]:
    """Resolve, validate, and sort band files by ascending center wavelength.

    Args:
        file_paths: List of file paths or strings for individual band images.
        user_wavelengths: Optional dictionary mapping filename/stem -> wavelength,
                          or sequence of wavelengths aligned with file_paths.

    Returns:
        Tuple of (sorted_paths, sorted_wavelengths).

    Raises:
        ValueError: If wavelength cannot be determined for any file, or if
                    duplicate wavelengths are encountered.
    """
    paths = [Path(p) for p in file_paths]
    resolved: List[Tuple[Path, float]] = []

    # Case A: Sequence of wavelengths provided directly
    if user_wavelengths is not None and not isinstance(user_wavelengths, dict):
        if len(user_wavelengths) != len(paths):
            raise ValueError(
                f"Provided {len(user_wavelengths)} wavelengths for {len(paths)} files. "
                f"Counts must match exactly."
            )
        for p, wl in zip(paths, user_wavelengths):
            resolved.append((p, float(wl)))

    # Case B: Dictionary mapping or automatic filename parsing
    else:
        user_dict = user_wavelengths if isinstance(user_wavelengths, dict) else {}
        missing_wl_files = []

        for p in paths:
            wl: Optional[float] = None
            # Check user dictionary first (by full path, filename, or stem)
            if str(p) in user_dict:
                wl = float(user_dict[str(p)])
            elif p.name in user_dict:
                wl = float(user_dict[p.name])
            elif p.stem in user_dict:
                wl = float(user_dict[p.stem])
            else:
                wl = parse_wavelength_from_filename(p)

            if wl is None:
                missing_wl_files.append(p.name)
            else:
                resolved.append((p, wl))

        if missing_wl_files:
            raise ValueError(
                f"Could not determine wavelength for the following {len(missing_wl_files)} file(s): "
                f"{', '.join(missing_wl_files)}. "
                f"Please supply explicit wavelength metadata or rename files to include wavelengths "
                f"(e.g., 'band_450nm.tif')."
            )

    # Check for duplicate wavelengths
    wl_values = [item[1] for item in resolved]
    duplicates = [wl for wl in set(wl_values) if wl_values.count(wl) > 1]
    if duplicates:
        raise ValueError(
            f"Duplicate wavelengths detected: {sorted(duplicates)}. "
            f"Each spectral band must represent a unique wavelength."
        )

    # Sort strictly by wavelength ascending
    resolved.sort(key=lambda item: item[1])

    sorted_paths = [item[0] for item in resolved]
    sorted_wavelengths = [item[1] for item in resolved]

    return sorted_paths, sorted_wavelengths
