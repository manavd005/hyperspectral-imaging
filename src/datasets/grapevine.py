"""
Narrowly Scoped Configuration & Technical POC Manifest for the Grapevine
Hyperspectral Leaf Dataset (DOI: 10.57745/WW7TY7).

SCIENTIFIC & RADIOMETRIC POLICY:
    - Does NOT download files automatically.
    - Never marks arbitrary ENVI .dat files as reflectance; only verified
      Specim IQ ``REFLECTANCE_*.dat`` + ``.hdr`` products matching this
      dataset's float32 BIL layout and documented Spectralon calibration
      receive ``radiometric_status="Reflectance"``.
    - Leaves in ``description-2.tab`` carry leaf-level symptom diagnoses and
      Dualex traits (Chl, Flav, NBI) without pixel-level lesion masks, severity
      scores, or explicit ``vine_plant_id`` tracking.
    - The 8-cube POC manifest is a technical verification sample only, NOT a
      statistically valid machine-learning training dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, BinaryIO, Dict, Optional, Tuple
import weakref

import numpy as np

from src.data.cube import HyperspectralCube
from src.data.envi_loader import (
    EnviHeader,
    load_envi_cube,
    load_envi_cube_from_handle,
    parse_envi_header_text,
)
from src.preprocessing.normalization import NormalizationMethod
from src.preprocessing.pipeline import PreprocessingConfig, RadiometricStatus

GRAPEVINE_DATASET_DOI = "10.57745/WW7TY7"
GRAPEVINE_PAPER_DOI = "10.1038/s41597-023-02642-w"
GRAPEVINE_REPOSITORY_URL = "https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/WW7TY7"
GRAPEVINE_REPOSITORY_LICENSE = (
    "Etalab Open License 2.0 (https://spdx.org/licenses/etalab-2.0.html; "
    "README.txt and Scientific Data paper also cite CC BY 4.0)"
)
GRAPEVINE_SUPPORTED_INDICES: Tuple[str, ...] = ("NDVI", "NDRE", "GNDVI", "SAVI", "PRI")
GRAPEVINE_UNSUPPORTED_INDICES: Tuple[str, ...] = ("NDWI",)

RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE: str = RadiometricStatus.REFLECTANCE.value
RADIOMETRIC_STATUS_UNVERIFIED_CANDIDATE: str = (
    "Unverified candidate data (not authenticated as reflectance)"
)
_MD5_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
_CUBE_SNAPSHOT_FINALIZERS: Dict[int, weakref.finalize] = {}

SPECIM_IQ_WAVELENGTH_GRID_SOURCE = (
    "DOI:10.57745/WW7TY7 REFLECTANCE_2020-09-10_003.hdr "
    "(Dataverse file_id=153218, MD5=7e9fe596a897d9986c435046cbb214a1; "
    "identical MD5 across all 8 manifest .hdr files)"
)

SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM: Tuple[float, ...] = (
    397.32, 400.20, 403.09, 405.97, 408.85, 411.74, 414.63, 417.52, 420.40, 423.29,
    426.19, 429.08, 431.97, 434.87, 437.76, 440.66, 443.56, 446.45, 449.35, 452.25,
    455.16, 458.06, 460.96, 463.87, 466.77, 469.68, 472.59, 475.50, 478.41, 481.32,
    484.23, 487.14, 490.06, 492.97, 495.89, 498.80, 501.72, 504.64, 507.56, 510.48,
    513.40, 516.33, 519.25, 522.18, 525.10, 528.03, 530.96, 533.89, 536.82, 539.75,
    542.68, 545.62, 548.55, 551.49, 554.43, 557.36, 560.30, 563.24, 566.18, 569.12,
    572.07, 575.01, 577.96, 580.90, 583.85, 586.80, 589.75, 592.70, 595.65, 598.60,
    601.55, 604.51, 607.46, 610.42, 613.38, 616.34, 619.30, 622.26, 625.22, 628.18,
    631.15, 634.11, 637.08, 640.04, 643.01, 645.98, 648.95, 651.92, 654.89, 657.87,
    660.84, 663.81, 666.79, 669.77, 672.75, 675.73, 678.71, 681.69, 684.67, 687.65,
    690.64, 693.62, 696.61, 699.60, 702.58, 705.57, 708.57, 711.56, 714.55, 717.54,
    720.54, 723.53, 726.53, 729.53, 732.53, 735.53, 738.53, 741.53, 744.53, 747.54,
    750.54, 753.55, 756.56, 759.56, 762.57, 765.58, 768.60, 771.61, 774.62, 777.64,
    780.65, 783.67, 786.68, 789.70, 792.72, 795.74, 798.77, 801.79, 804.81, 807.84,
    810.86, 813.89, 816.92, 819.95, 822.98, 826.01, 829.04, 832.07, 835.11, 838.14,
    841.18, 844.22, 847.25, 850.29, 853.33, 856.37, 859.42, 862.46, 865.50, 868.55,
    871.60, 874.64, 877.69, 880.74, 883.79, 886.84, 889.90, 892.95, 896.01, 899.06,
    902.12, 905.18, 908.24, 911.30, 914.36, 917.42, 920.48, 923.55, 926.61, 929.68,
    932.74, 935.81, 938.88, 941.95, 945.02, 948.10, 951.17, 954.24, 957.32, 960.40,
    963.47, 966.55, 969.63, 972.71, 975.79, 978.88, 981.96, 985.05, 988.13, 991.22,
    994.31, 997.40, 1000.49, 1003.58,
)


@dataclass(frozen=True)
class GrapevineRadiometricConfig:
    """Dataset-specific validation rules for verified Grapevine reflectance cubes."""

    dataset_doi: str = GRAPEVINE_DATASET_DOI
    paper_doi: str = GRAPEVINE_PAPER_DOI
    sensor_type: str = "SPECIM IQ"
    expected_shape: Tuple[int, int, int] = (512, 512, 204)
    expected_data_type: int = 4  # ENVI float32
    expected_interleave: str = "bil"
    expected_byte_order: int = 0
    min_wavelength_nm: float = 405.0
    max_wavelength_nm: float = 995.0
    expected_wavelength_units: str = "nm"
    allow_missing_wavelength_units: bool = True
    missing_wavelength_units_provenance: Optional[str] = (
        "DOI:10.57745/WW7TY7 README.txt, readHSI.py, and Scientific Data "
        "(10.1038/s41597-023-02642-w) confirm Specim IQ 397.32-1003.58 nm units"
    )
    expected_wavelengths_nm: Tuple[float, ...] = SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM
    wavelength_tolerance_nm: float = 0.02
    require_reflectance_prefix: bool = True
    calibration_standard: str = "Labsphere Spectralon SRS-40-010"
    illumination_setup: str = "Arrilite 750 Plus halogen (+/-50 deg), lab controlled"
    calibration_formula: str = "R(lambda) = (I(lambda) - I_d(lambda)) / (I_0(lambda) - I_d(lambda))"
    radiometric_status: str = RadiometricStatus.REFLECTANCE.value

    def to_provenance_dict(self) -> Dict[str, Any]:
        """Return traceable radiometric calibration metadata."""
        return {
            "dataset_doi": self.dataset_doi,
            "paper_doi": self.paper_doi,
            "sensor_type": self.sensor_type,
            "calibration_standard": self.calibration_standard,
            "illumination_setup": self.illumination_setup,
            "calibration_formula": self.calibration_formula,
            "expected_data_type": self.expected_data_type,
            "expected_interleave": self.expected_interleave,
            "wavelength_grid_source": SPECIM_IQ_WAVELENGTH_GRID_SOURCE,
            "expected_wavelength_units": self.expected_wavelength_units,
            "verified_by_config": True,
        }


@dataclass(frozen=True)
class GrapevineAcquisitionSpec:
    """Single acquisition entry in the 8-cube technical POC manifest."""

    directory_name: str
    image_id: str
    dat_filename: str
    hdr_filename: str
    dat_file_id: int
    hdr_file_id: int
    dat_bytes: int
    hdr_bytes: int
    variety: str
    symptom: str
    plot_location: str
    collection_date: str
    acquisition_date: str
    dualex_chl: float
    dualex_flav: float
    dualex_nbi: float
    has_darkref: bool
    has_whiteref: bool
    has_raw_capture: bool
    vine_plant_id: Optional[str] = None  # UNKNOWN in description-2.tab
    biological_group_key: str = ""
    has_pixel_masks: bool = False
    has_severity_scores: bool = False
    pcr_confirmed: bool = False
    is_technical_poc_sample: bool = True
    is_statistically_valid_ml_dataset: bool = False
    relative_directory: str = "results"
    checksum_algorithm: str = "MD5"
    dat_md5: str = ""
    hdr_md5: str = "7e9fe596a897d9986c435046cbb214a1"


GRAPEVINE_POC_SAMPLE_MANIFEST: Tuple[GrapevineAcquisitionSpec, ...] = (
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_003",
        image_id="Fdga1",
        dat_filename="REFLECTANCE_2020-09-10_003.dat",
        hdr_filename="REFLECTANCE_2020-09-10_003.hdr",
        dat_file_id=153217,
        hdr_file_id=153218,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Gamay",
        symptom="flavescence dorée",
        plot_location="Couffouleux",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=13.059,
        dualex_flav=3.736,
        dualex_nbi=3.50,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Couffouleux|Gamay|2020-09-10",
        dat_md5="f4c84548a5245700a84a41a1ad68982d",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_013",
        image_id="Okga1",
        dat_filename="REFLECTANCE_2020-09-10_013.dat",
        hdr_filename="REFLECTANCE_2020-09-10_013.hdr",
        dat_file_id=153374,
        hdr_file_id=153375,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Gamay",
        symptom="healthy",
        plot_location="Couffouleux",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=32.476,
        dualex_flav=3.079,
        dualex_nbi=10.55,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Couffouleux|Gamay|2020-09-10",
        dat_md5="367888dc8c8a3ebc925019948e1561be",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_018",
        image_id="Noga1",
        dat_filename="REFLECTANCE_2020-09-10_018.dat",
        hdr_filename="REFLECTANCE_2020-09-10_018.hdr",
        dat_file_id=153582,
        hdr_file_id=153583,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Gamay",
        symptom="water stress",
        plot_location="Couffouleux",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=18.601,
        dualex_flav=3.532,
        dualex_nbi=5.27,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Couffouleux|Gamay|2020-09-10",
        dat_md5="8f2fd8f0612fa24cdfe1b17686a0ef04",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_028",
        image_id="Fdfe1",
        dat_filename="REFLECTANCE_2020-09-10_028.dat",
        hdr_filename="REFLECTANCE_2020-09-10_028.hdr",
        dat_file_id=153473,
        hdr_file_id=153474,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Fer",
        symptom="flavescence dorée",
        plot_location="Couffouleux",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=19.318,
        dualex_flav=3.782,
        dualex_nbi=5.11,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Couffouleux|Fer|2020-09-10",
        dat_md5="410279e2d80b6cc14a988127fab0942b",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_038",
        image_id="Okfe1",
        dat_filename="REFLECTANCE_2020-09-10_038.dat",
        hdr_filename="REFLECTANCE_2020-09-10_038.hdr",
        dat_file_id=153740,
        hdr_file_id=153741,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Fer",
        symptom="healthy",
        plot_location="Couffouleux",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=34.279,
        dualex_flav=3.349,
        dualex_nbi=10.23,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Couffouleux|Fer|2020-09-10",
        dat_md5="e7144ae54a2fbff91b5580f5be4f46cf",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_043",
        image_id="Nofe1",
        dat_filename="REFLECTANCE_2020-09-10_043.dat",
        hdr_filename="REFLECTANCE_2020-09-10_043.hdr",
        dat_file_id=153810,
        hdr_file_id=153811,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Fer",
        symptom="water stress",
        plot_location="Couffouleux",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=15.841,
        dualex_flav=3.905,
        dualex_nbi=4.06,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Couffouleux|Fer|2020-09-10",
        dat_md5="41327e7739196d14545ea14ff7aa2f6e",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_075",
        image_id="Fdga11",
        dat_filename="REFLECTANCE_2020-09-10_075.dat",
        hdr_filename="REFLECTANCE_2020-09-10_075.hdr",
        dat_file_id=154285,
        hdr_file_id=154286,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Gamay",
        symptom="flavescence dorée",
        plot_location="Rabastens",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=14.129,
        dualex_flav=3.685,
        dualex_nbi=3.83,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Rabastens|Gamay|2020-09-10",
        dat_md5="7f27b76612307d29c8fff7a4075ea690",
    ),
    GrapevineAcquisitionSpec(
        directory_name="2020-09-10_084",
        image_id="Okga6",
        dat_filename="REFLECTANCE_2020-09-10_084.dat",
        hdr_filename="REFLECTANCE_2020-09-10_084.hdr",
        dat_file_id=154498,
        hdr_file_id=154499,
        dat_bytes=213_909_504,
        hdr_bytes=2_007,
        variety="Gamay",
        symptom="healthy",
        plot_location="Rabastens",
        collection_date="2020-09-10",
        acquisition_date="2020-09-10",
        dualex_chl=32.440,
        dualex_flav=3.644,
        dualex_nbi=8.90,
        has_darkref=True,
        has_whiteref=True,
        has_raw_capture=True,
        biological_group_key="Rabastens|Gamay|2020-09-10",
        dat_md5="be6bddcf061628d2132bb7e40480b968",
    ),
)


def build_grapevine_poc_preprocessing_config() -> PreprocessingConfig:
    """Return a non-destructive preprocessing config preserving calibrated reflectance."""
    return PreprocessingConfig(
        handle_invalid=True,
        invalid_strategy="spectral_interpolate",
        remove_bad_bands=False,
        apply_smoothing=False,
        normalization_method=NormalizationMethod.NONE,
        radiometric_status=RadiometricStatus.REFLECTANCE,
    )


def _stream_handle_to_snapshot_md5(
    source_handle: BinaryIO,
    snapshot_handle: BinaryIO,
    chunk_size: int = 1024 * 1024,
) -> Tuple[str, int]:
    """Stream source bytes sequentially into a private snapshot while hashing MD5."""
    source_handle.seek(0)
    digest = hashlib.md5()
    total_bytes = 0
    while True:
        chunk = source_handle.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
        snapshot_handle.write(chunk)
        total_bytes += len(chunk)
    snapshot_handle.flush()
    return digest.hexdigest(), total_bytes


def _cleanup_snapshot_artifacts(
    snap_path: Optional[Path],
    snap_dir: Optional[Path],
    mmap_handle: Any = None,
    cube_id: Optional[int] = None,
) -> None:
    """Release any mmap view and safely remove private temporary snapshot files on Windows/POSIX."""
    if cube_id is not None:
        _CUBE_SNAPSHOT_FINALIZERS.pop(cube_id, None)
    try:
        if mmap_handle is not None:
            mmap_handle.close()
    except Exception:
        pass
    if snap_path is not None:
        try:
            if snap_path.exists():
                os.chmod(snap_path, stat.S_IWRITE | stat.S_IREAD)
                snap_path.unlink()
        except Exception:
            pass
    if snap_dir is not None:
        try:
            if snap_dir.exists():
                for child in snap_dir.rglob("*"):
                    try:
                        os.chmod(child, stat.S_IWRITE | stat.S_IREAD)
                    except Exception:
                        pass
                shutil.rmtree(snap_dir, ignore_errors=True)
        except Exception:
            pass


def close_grapevine_snapshot(cube: HyperspectralCube) -> bool:
    """Explicitly close a memmap snapshot and remove its temporary directory immediately."""
    finalizer = _CUBE_SNAPSHOT_FINALIZERS.pop(id(cube), None)
    if finalizer is not None and finalizer.alive:
        finalizer()
        return True
    return False


def _validate_safe_paths(
    bin_p: Path,
    hdr_p: Path,
    dataset_root: Optional[str | Path] = None,
) -> Tuple[Path, Path]:
    """Reject '..' path traversal, symlinks in candidate hierarchy, and root escapes."""
    if ".." in bin_p.parts or ".." in hdr_p.parts:
        raise ValueError(
            f"Path traversal ('..') is not permitted in Grapevine cube paths: '{bin_p}', '{hdr_p}'."
        )

    for candidate in (bin_p, hdr_p, bin_p.parent, bin_p.parent.parent):
        if candidate.is_symlink():
            raise ValueError(
                f"Symlink component '{candidate}' is not permitted for authenticated Grapevine cubes."
            )

    if not bin_p.exists() or not bin_p.is_file():
        raise FileNotFoundError(f"Grapevine reflectance binary not found: {bin_p}")
    if not hdr_p.exists() or not hdr_p.is_file():
        raise FileNotFoundError(f"Grapevine reflectance header not found: {hdr_p}")

    real_bin = bin_p.resolve(strict=True)
    real_hdr = hdr_p.resolve(strict=True)

    if dataset_root is not None:
        root_p = Path(dataset_root)
        if ".." in root_p.parts or root_p.is_symlink():
            raise ValueError(f"Invalid dataset_root '{dataset_root}': traversal/symlinks not permitted.")
        real_root = root_p.resolve(strict=True)
        if not real_bin.is_relative_to(real_root) or not real_hdr.is_relative_to(real_root):
            raise ValueError(
                f"Resolved Grapevine paths escape approved dataset_root '{real_root}'."
            )

    return real_bin, real_hdr


def _resolve_manifest_entry(bin_p: Path, resolved_hdr: Path) -> GrapevineAcquisitionSpec:
    """Require exact membership, pairing, and directory layout in the 8-entry POC manifest."""
    for entry in GRAPEVINE_POC_SAMPLE_MANIFEST:
        if bin_p.name == entry.dat_filename:
            if resolved_hdr.name != entry.hdr_filename:
                raise ValueError(
                    f"Mismatched Grapevine header '{resolved_hdr.name}' for '{bin_p.name}'; "
                    f"expected '{entry.hdr_filename}'."
                )
            if resolved_hdr.parent != bin_p.parent:
                raise ValueError(
                    f"Grapevine header '{resolved_hdr}' and binary '{bin_p}' must share the same directory."
                )
            expected_dir = entry.relative_directory
            if bin_p.parent.name != expected_dir or bin_p.parent.parent.name != entry.directory_name:
                raise ValueError(
                    f"Invalid directory layout for '{bin_p}': expected "
                    f"'.../{entry.directory_name}/{expected_dir}/{entry.dat_filename}'."
                )
            return entry
    raise ValueError(
        f"File '{bin_p.name}' is outside the approved 8-entry Grapevine POC manifest "
        f"(GRAPEVINE_POC_SAMPLE_MANIFEST) and cannot be promoted to reflectance."
    )


def _validate_wavelengths(hdr: EnviHeader, cfg: GrapevineRadiometricConfig) -> str:
    """Validate wavelength vector length, finiteness, ordering, units, and grid match."""
    if hdr.wavelengths is None or len(hdr.wavelengths) != cfg.expected_shape[2]:
        raise ValueError(
            f"Grapevine reflectance header must include exactly {cfg.expected_shape[2]} wavelengths."
        )

    wls = np.asarray(hdr.wavelengths, dtype=np.float64)
    if not np.all(np.isfinite(wls)):
        raise ValueError("Grapevine reflectance wavelength array contains non-finite (NaN/Inf) values.")

    if not np.all(np.diff(wls) > 0.0):
        raise ValueError(
            "Grapevine reflectance wavelengths must be strictly ascending without duplicates."
        )

    if hdr.wavelength_units_explicit is not None:
        unit_clean = hdr.wavelength_units_explicit.strip().lower()
        if unit_clean != cfg.expected_wavelength_units.lower():
            raise ValueError(
                f"Invalid Grapevine wavelength units '{hdr.wavelength_units_explicit}'; "
                f"expected '{cfg.expected_wavelength_units}'."
            )
        units_source = "envi_header_explicit"
    else:
        provenance_note = (cfg.missing_wavelength_units_provenance or "").strip()
        if not cfg.allow_missing_wavelength_units or not provenance_note:
            raise ValueError(
                "Refusing missing 'wavelength units' in ENVI header without explicit "
                "Grapevine dataset-specific provenance configuration."
            )
        units_source = f"dataset_config_provenance:{provenance_note}"

    expected_wls = np.asarray(cfg.expected_wavelengths_nm, dtype=np.float64)
    if len(expected_wls) != len(wls):
        raise ValueError(
            f"Configured Specim IQ reference grid has {len(expected_wls)} bands; expected {len(wls)}."
        )

    diffs = np.abs(wls - expected_wls)
    max_diff = float(np.max(diffs))
    if max_diff > cfg.wavelength_tolerance_nm:
        worst_idx = int(np.argmax(diffs))
        raise ValueError(
            f"Wavelength vector deviates from verified Specim IQ header grid "
            f"(band {worst_idx}: got {wls[worst_idx]:.2f} nm vs expected {expected_wls[worst_idx]:.2f} nm, "
            f"max deviation {max_diff:.4f} nm > tolerance {cfg.wavelength_tolerance_nm:.4f} nm)."
        )

    if float(wls[0]) > cfg.min_wavelength_nm or float(wls[-1]) < cfg.max_wavelength_nm:
        raise ValueError(
            f"Wavelength range [{wls[0]:.2f}, {wls[-1]:.2f}] nm "
            f"does not cover required [{cfg.min_wavelength_nm}, {cfg.max_wavelength_nm}] nm span."
        )

    return units_source


def _validate_manifest_auth_metadata(
    entry: GrapevineAcquisitionSpec,
    bin_p: Path,
    hdr_p: Path,
    dat_file_id: Optional[int],
    hdr_file_id: Optional[int],
) -> None:
    """Fail closed if manifest entry lacks official Dataverse IDs or valid MD5 digests."""
    if entry.dat_file_id <= 0 or entry.hdr_file_id <= 0:
        raise ValueError(
            f"Manifest entry '{entry.directory_name}' lacks valid official Dataverse file IDs; "
            "refusing promotion to verified Reflectance."
        )
    if dat_file_id is not None and dat_file_id != entry.dat_file_id:
        raise ValueError(
            f"Dataverse file ID mismatch for '{bin_p.name}': got {dat_file_id}, expected {entry.dat_file_id}."
        )
    if hdr_file_id is not None and hdr_file_id != entry.hdr_file_id:
        raise ValueError(
            f"Dataverse header file ID mismatch for '{hdr_p.name}': "
            f"got {hdr_file_id}, expected {entry.hdr_file_id}."
        )
    if entry.checksum_algorithm.strip().upper() != "MD5":
        raise ValueError(
            f"Unsupported checksum algorithm '{entry.checksum_algorithm}' for '{entry.directory_name}'; "
            "expected official 'MD5'."
        )
    dat_md5_clean = (entry.dat_md5 or "").strip().lower()
    hdr_md5_clean = (entry.hdr_md5 or "").strip().lower()
    if not _MD5_HEX_RE.match(dat_md5_clean) or not _MD5_HEX_RE.match(hdr_md5_clean):
        raise ValueError(
            f"Official MD5 checksum unavailable or invalid for '{entry.directory_name}'; "
            "refusing promotion to verified Reflectance."
        )


def verify_and_load_grapevine_reflectance_cube(
    binary_path: str | Path,
    hdr_path: Optional[str | Path] = None,
    config: Optional[GrapevineRadiometricConfig] = None,
    use_memmap: bool = True,
    dat_file_id: Optional[int] = None,
    hdr_file_id: Optional[int] = None,
    dataset_root: Optional[str | Path] = None,
) -> HyperspectralCube:
    """Authenticate against official Dataverse MD5 checksums and load verified reflectance.

    Mandatory checks cannot be bypassed by caller parameters:
    - Canonical path safety (no '..' traversal, symlinks, or dataset_root escape)
    - Exact 8-entry POC manifest membership, directory layout, file IDs, and MD5 digests
    - Specim IQ (512, 512, 204) float32 BIL layout, sensor ID, and 204-band wavelength grid
    """
    cfg = config or GrapevineRadiometricConfig()
    if cfg.radiometric_status != RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE:
        raise ValueError(
            f"Invalid radiometric_status '{cfg.radiometric_status}' for verified loader; "
            f"expected '{RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE}'."
        )

    bin_p = Path(binary_path)
    resolved_hdr = Path(hdr_path) if hdr_path is not None else bin_p.with_suffix(".hdr")

    if cfg.require_reflectance_prefix and not bin_p.name.startswith("REFLECTANCE_"):
        raise ValueError(
            f"Refusing reflectance status for '{bin_p.name}': "
            "expected 'REFLECTANCE_' prefix per GrapevineRadiometricConfig."
        )

    real_bin, real_hdr = _validate_safe_paths(bin_p, resolved_hdr, dataset_root=dataset_root)
    entry = _resolve_manifest_entry(real_bin, real_hdr)
    _validate_manifest_auth_metadata(entry, real_bin, real_hdr, dat_file_id, hdr_file_id)

    initial_dat_bytes = int(real_bin.stat().st_size)
    if initial_dat_bytes != entry.dat_bytes:
        raise ValueError(
            f"Unexpected binary size for '{real_bin.name}': found {initial_dat_bytes} bytes, "
            f"expected {entry.dat_bytes} bytes per manifest."
        )

    expected_dat_md5 = entry.dat_md5.strip().lower()
    expected_hdr_md5 = entry.hdr_md5.strip().lower()

    # Step 1: Read and authenticate header ONCE in an immutable byte buffer.
    with real_hdr.open("rb") as hdr_fh:
        hdr_raw_bytes = hdr_fh.read()

    hdr = parse_envi_header_text(
        hdr_raw_bytes.decode("utf-8", errors="replace"),
        hdr_path=str(real_hdr),
    )
    actual_shape = (hdr.lines, hdr.samples, hdr.bands)
    if actual_shape != cfg.expected_shape:
        raise ValueError(
            f"Unexpected Grapevine reflectance dimensions {actual_shape}; expected {cfg.expected_shape}."
        )
    if hdr.data_type != cfg.expected_data_type:
        raise ValueError(
            f"Unexpected ENVI data type {hdr.data_type} in '{real_hdr.name}'; "
            f"expected {cfg.expected_data_type} (float32 reflectance), not raw DN."
        )
    if hdr.interleave != cfg.expected_interleave:
        raise ValueError(
            f"Unexpected ENVI interleave '{hdr.interleave}'; expected '{cfg.expected_interleave}'."
        )
    if hdr.byte_order != cfg.expected_byte_order:
        raise ValueError(
            f"Unexpected ENVI byte order {hdr.byte_order}; expected {cfg.expected_byte_order}."
        )
    if hdr.sensor_id is None or hdr.sensor_id.strip() != cfg.sensor_type:
        raise ValueError(
            f"Unexpected or missing sensor identity '{hdr.sensor_id}' in '{real_hdr.name}'; "
            f"expected '{cfg.sensor_type}'."
        )

    units_source = _validate_wavelengths(hdr, cfg)

    streamed_hdr_bytes = len(hdr_raw_bytes)
    actual_hdr_md5 = hashlib.md5(hdr_raw_bytes).hexdigest()
    if streamed_hdr_bytes != entry.hdr_bytes:
        raise ValueError(
            f"Header size mismatch for '{real_hdr.name}': "
            f"got {streamed_hdr_bytes} bytes, expected {entry.hdr_bytes} bytes."
        )
    if actual_hdr_md5 != expected_hdr_md5:
        raise ValueError(
            f"Header MD5 checksum mismatch for '{real_hdr.name}': "
            f"got {actual_hdr_md5}, expected {expected_hdr_md5}."
        )

    # Step 2: Stream binary ONCE into an isolated temporary snapshot while computing MD5,
    # authenticate snapshot size & digest, then load strictly from the snapshot (never real_bin).
    snap_dir = Path(tempfile.mkdtemp(prefix="hypercrop_grapevine_snap_"))
    snap_path = snap_dir / entry.dat_filename
    keep_snapshot_for_memmap = False
    cube: Optional[HyperspectralCube] = None
    mmap_handle = None

    try:
        with real_bin.open("rb") as bin_fh:
            actual_dat_bytes = int(os.fstat(bin_fh.fileno()).st_size)
            if actual_dat_bytes != entry.dat_bytes:
                raise ValueError(
                    f"Unexpected binary size for '{real_bin.name}': found {actual_dat_bytes} bytes, "
                    f"expected {entry.dat_bytes} bytes per manifest."
                )

            snap_fd = os.open(snap_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(snap_fd, "wb") as snap_write_fh:
                actual_dat_md5, streamed_dat_bytes = _stream_handle_to_snapshot_md5(bin_fh, snap_write_fh)

        if streamed_dat_bytes != entry.dat_bytes:
            raise ValueError(
                f"Binary size mismatch during snapshot creation for '{real_bin.name}': "
                f"got {streamed_dat_bytes} bytes, expected {entry.dat_bytes} bytes."
            )
        if actual_dat_md5 != expected_dat_md5:
            raise ValueError(
                f"Binary MD5 checksum mismatch for '{real_bin.name}': "
                f"got {actual_dat_md5}, expected {expected_dat_md5}."
            )

        # Restrict snapshot permissions to read-only before opening for consumption.
        os.chmod(snap_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

        provenance = cfg.to_provenance_dict()
        provenance.update(
            {
                "directory_name": entry.directory_name,
                "image_id": entry.image_id,
                "dat_file_id": entry.dat_file_id,
                "hdr_file_id": entry.hdr_file_id,
                "dat_bytes": entry.dat_bytes,
                "hdr_bytes": entry.hdr_bytes,
                "authentication_status": "VERIFIED_OFFICIAL_MD5",
                "checksum_verified": True,
                "checksum_algorithm": entry.checksum_algorithm,
                "expected_dat_checksum": expected_dat_md5,
                "actual_dat_checksum": actual_dat_md5,
                "expected_hdr_checksum": expected_hdr_md5,
                "actual_hdr_checksum": actual_hdr_md5,
                "resolved_binary_path": str(real_bin),
                "resolved_hdr_path": str(real_hdr),
                "snapshot_authenticated": True,
                "snapshot_path": str(snap_path) if use_memmap else None,
                "snapshot_mode": "readonly_temp_file_memmap" if use_memmap else "readonly_ram_from_snapshot",
                "wavelength_units_source": units_source,
                "biological_group_key": entry.biological_group_key,
            }
        )

        with snap_path.open("rb") as snap_ro_fh:
            snap_ro_bytes = int(os.fstat(snap_ro_fh.fileno()).st_size)
            if snap_ro_bytes != entry.dat_bytes:
                raise ValueError(
                    f"Authenticated snapshot size mismatch on '{snap_path.name}': "
                    f"got {snap_ro_bytes} bytes, expected {entry.dat_bytes} bytes."
                )
            cube = load_envi_cube_from_handle(
                binary_handle=snap_ro_fh,
                hdr=hdr,
                binary_path=snap_path,
                use_memmap=use_memmap,
                reject_all_zero=True,
                reject_partial_zero=False,
                radiometric_status=RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE,
                radiometric_provenance=provenance,
                read_only=True,
            )

        if use_memmap:
            mm_base = getattr(cube.cube, "base", None)
            mmap_handle = getattr(mm_base, "_mmap", None)
            cube_id = id(cube)
            finalizer = weakref.finalize(
                cube,
                _cleanup_snapshot_artifacts,
                snap_path,
                snap_dir,
                mmap_handle,
                cube_id,
            )
            _CUBE_SNAPSHOT_FINALIZERS[cube_id] = finalizer
            keep_snapshot_for_memmap = True

        return cube
    finally:
        if not keep_snapshot_for_memmap:
            if cube is not None:
                mm_base = getattr(cube.cube, "base", None)
                mmap_handle = getattr(mm_base, "_mmap", None)
            _cleanup_snapshot_artifacts(snap_path, snap_dir, mmap_handle=mmap_handle)


def load_grapevine_unverified_candidate_cube(
    binary_path: str | Path,
    hdr_path: Optional[str | Path] = None,
    use_memmap: bool = False,
) -> HyperspectralCube:
    """Load an unauthenticated Grapevine-like ENVI cube as unverified candidate data only.

    Never promotes the returned cube to verified ``"Reflectance"``.
    """
    return load_envi_cube(
        binary_path,
        hdr_path=hdr_path,
        use_memmap=use_memmap,
        reject_all_zero=True,
        reject_partial_zero=False,
        radiometric_status=RADIOMETRIC_STATUS_UNVERIFIED_CANDIDATE,
        radiometric_provenance={
            "authentication_status": "UNVERIFIED_CANDIDATE",
            "checksum_verified": False,
            "is_verified_reflectance": False,
        },
    )
