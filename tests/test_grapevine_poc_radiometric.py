"""
Focused unit tests for Grapevine POC radiometric safety, mandatory official
Dataverse MD5 authentication, path-security/TOCTOU guards, real Specim IQ
wavelength fixture, Windows memmap cleanup, and spectral index feasibility
(Task 7B, Task 7B-R2, Task 7B-R3).
"""

from __future__ import annotations

from dataclasses import replace
import gc
import hashlib
import inspect
from pathlib import Path
import re
import tempfile
from typing import Iterable, Optional, Tuple

import numpy as np
import pytest

from src.data.envi_loader import load_envi_cube
import src.datasets.grapevine as grapevine_mod
from src.datasets.grapevine import (
    GRAPEVINE_DATASET_DOI,
    GRAPEVINE_POC_SAMPLE_MANIFEST,
    GRAPEVINE_SUPPORTED_INDICES,
    GRAPEVINE_UNSUPPORTED_INDICES,
    RADIOMETRIC_STATUS_UNVERIFIED_CANDIDATE,
    RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE,
    SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM,
    GrapevineAcquisitionSpec,
    GrapevineRadiometricConfig,
    build_grapevine_poc_preprocessing_config,
    close_grapevine_snapshot,
    load_grapevine_unverified_candidate_cube,
    verify_and_load_grapevine_reflectance_cube,
)
from src.preprocessing.normalization import NormalizationMethod
from src.preprocessing.pipeline import PreprocessingPipeline, RadiometricStatus
from src.vegetation.indices import IndexStatus, calculate_index_suite

# Official 204-band non-uniform Specim IQ wavelength vector extracted verbatim from:
# DOI:10.57745/WW7TY7 -> Dataset/Data/2020-09-10_003/results/REFLECTANCE_2020-09-10_003.hdr
# (Dataverse file_id=153218, size=2007 bytes, MD5=7e9fe596a897d9986c435046cbb214a1).
REAL_SPECIM_IQ_204_WLS = np.array(
    [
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
    ],
    dtype=np.float64,
)

GRAPEVINE_DAT_BYTES = 512 * 512 * 204 * 4  # 213,909,504 bytes


def _format_wl_tokens(wls: Iterable[float]) -> str:
    tokens = []
    for w in wls:
        if np.isnan(w):
            tokens.append("nan")
        elif np.isposinf(w):
            tokens.append("inf")
        elif np.isneginf(w):
            tokens.append("-inf")
        else:
            tokens.append(f"{float(w):.2f}")
    return ", ".join(tokens)


def _write_envi_hdr(
    hdr_path: Path,
    lines: int = 512,
    samples: int = 512,
    bands: int = 204,
    data_type: int = 4,
    interleave: str = "BIL",
    byte_order: int = 0,
    sensor_type: Optional[str] = "SPECIM IQ",
    wls: Iterable[float] = REAL_SPECIM_IQ_204_WLS,
    wavelength_units: Optional[str] = None,
    description: str = "Data recorded with Specim IQ",
) -> None:
    hdr_lines = [
        "ENVI",
        f"description = {{{description}}}",
        f"samples = {samples}",
        f"lines = {lines}",
        f"bands = {bands}",
        "header offset = 0",
        "file type = ENVI",
        f"data type = {data_type}",
        f"interleave = {interleave}",
        f"byte order = {byte_order}",
    ]
    if sensor_type is not None:
        hdr_lines.append(f"sensor type = {sensor_type}")
    if wavelength_units is not None:
        hdr_lines.append(f"wavelength units = {wavelength_units}")
    hdr_lines.append(f"wavelength = {{{_format_wl_tokens(wls)}}}")
    hdr_path.write_text("\n".join(hdr_lines), encoding="utf-8")


def _write_test_envi(
    hdr_path: Path,
    bin_path: Path,
    arr_hw_b: np.ndarray,
    data_type: int,
    wls: np.ndarray,
    wavelength_units: Optional[str] = None,
    description: str = "Data recorded with Specim IQ",
) -> None:
    lines, samples, bands = arr_hw_b.shape
    _write_envi_hdr(
        hdr_path,
        lines=lines,
        samples=samples,
        bands=bands,
        data_type=data_type,
        wls=wls,
        wavelength_units=wavelength_units,
        description=description,
    )
    bil = np.moveaxis(arr_hw_b, 2, 1)
    bil.tofile(bin_path)


def _create_manifest_paths(base: Path, directory_name: str = "2020-09-10_003") -> Tuple[Path, Path]:
    results_dir = base / directory_name / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return (
        results_dir / f"REFLECTANCE_{directory_name}.hdr",
        results_dir / f"REFLECTANCE_{directory_name}.dat",
    )


def _write_fast_non_zero_213mb_dat(bin_path: Path) -> None:
    """Create a 213,909,504-byte synthetic BIL payload quickly without downloading real cubes."""
    with bin_path.open("wb") as handle:
        handle.seek(GRAPEVINE_DAT_BYTES - 4)
        handle.write(b"\x00\x00\x80\x3f")  # 1.0f float32 in the final pixel


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _mock_manifest_entry(
    directory_name: str,
    hdr_p: Path,
    bin_p: Path,
    **overrides,
) -> Tuple[GrapevineAcquisitionSpec, ...]:
    """Return a single- or multi-entry manifest tuple matching the synthetic test artifacts."""
    base_entry = next(e for e in GRAPEVINE_POC_SAMPLE_MANIFEST if e.directory_name == directory_name)
    fields = {
        "dat_md5": _file_md5(bin_p),
        "hdr_md5": _file_md5(hdr_p),
        "dat_bytes": int(bin_p.stat().st_size),
        "hdr_bytes": int(hdr_p.stat().st_size),
    }
    fields.update(overrides)
    patched = replace(base_entry, **fields)
    return tuple(
        patched if e.directory_name == directory_name else e
        for e in GRAPEVINE_POC_SAMPLE_MANIFEST
    )


@pytest.fixture(scope="module")
def shared_valid_512_cube(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path, np.ndarray]:
    """Module-scoped deterministic (512, 512, 204) float32 BIL fixture in manifest layout."""
    root = tmp_path_factory.mktemp("grapevine_poc_512")
    hdr_p, bin_p = _create_manifest_paths(root, "2020-09-10_003")

    band_curve = np.linspace(0.05, 0.85, 204, dtype="<f4")
    arr = np.broadcast_to(band_curve[None, None, :], (512, 512, 204)).copy()
    arr[10:20, 10:20, 91] = 0.08
    arr[10:20, 10:20, 136] = 0.55

    _write_test_envi(hdr_p, bin_p, arr, data_type=4, wls=REAL_SPECIM_IQ_204_WLS)
    return hdr_p, bin_p, arr


def test_generic_envi_loader_never_assumes_reflectance_from_filename(tmp_path: Path):
    """Arbitrary or even REFLECTANCE_-named ENVI files must default to Raw DN."""
    wls = np.array([500.0, 600.0, 700.0, 800.0])
    arr = np.full((6, 8, 4), 0.25, dtype="<f4")

    for name in ("REFLECTANCE_arbitrary", "REFLECTANCE_2020-09-10_003"):
        hdr_p = tmp_path / f"{name}.hdr"
        bin_p = tmp_path / f"{name}.dat"
        _write_test_envi(hdr_p, bin_p, arr, data_type=4, wls=wls)

        default_cube = load_envi_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
        assert default_cube.radiometric_status == "Raw DN (Digital Numbers; not reflectance)"
        assert default_cube.metadata["radiometric_status_source"] == "default_envi_raw_dn"

    unknown_cube = load_envi_cube(
        tmp_path / "REFLECTANCE_arbitrary.dat",
        hdr_path=tmp_path / "REFLECTANCE_arbitrary.hdr",
        use_memmap=False,
        radiometric_status="Unknown",
    )
    assert unknown_cube.radiometric_status == "Unknown"
    assert unknown_cube.metadata["radiometric_status_source"] == "caller_supplied"

    with pytest.raises(ValueError, match="non-empty"):
        load_envi_cube(
            tmp_path / "REFLECTANCE_arbitrary.dat",
            hdr_path=tmp_path / "REFLECTANCE_arbitrary.hdr",
            use_memmap=False,
            radiometric_status="   ",
        )


def test_real_specim_iq_wavelength_fixture_is_non_uniform_and_linear_rejected(tmp_path: Path):
    """Real 204-band wavelength grid is non-uniform; synthetic linspace must be rejected."""
    assert len(REAL_SPECIM_IQ_204_WLS) == 204
    np.testing.assert_allclose(REAL_SPECIM_IQ_204_WLS, np.array(SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM), atol=1e-9)
    assert np.all(np.isfinite(REAL_SPECIM_IQ_204_WLS))
    assert np.all(np.diff(REAL_SPECIM_IQ_204_WLS) > 0)

    linear_grid = np.linspace(397.32, 1003.58, 204)
    assert float(np.max(np.abs(REAL_SPECIM_IQ_204_WLS - linear_grid))) > 5.0

    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_fast_non_zero_213mb_dat(bin_p)
    _write_envi_hdr(hdr_p, wls=linear_grid)

    with pytest.raises(ValueError, match="deviates from verified Specim IQ header grid"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)


def test_mandatory_authentication_passes_with_mocked_official_checksum_and_preserves_values(
    shared_valid_512_cube: Tuple[Path, Path, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
):
    """Authenticated manifest cube receives Reflectance and full checksum provenance without caller IDs."""
    hdr_p, bin_p, expected_arr = shared_valid_512_cube
    expected_dat_md5 = _file_md5(bin_p)
    expected_hdr_md5 = _file_md5(hdr_p)

    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )

    # Caller omits dat_file_id and hdr_file_id — authentication must still verify both & MD5s
    cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
    assert cube.shape == (512, 512, 204)
    assert cube.radiometric_status == RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE
    assert cube.metadata["radiometric_status_source"] == "caller_supplied"
    prov = cube.metadata["radiometric_provenance"]
    assert prov["dataset_doi"] == GRAPEVINE_DATASET_DOI
    assert prov["directory_name"] == "2020-09-10_003"
    assert prov["dat_file_id"] == 153217
    assert prov["hdr_file_id"] == 153218
    assert prov["authentication_status"] == "VERIFIED_OFFICIAL_MD5"
    assert prov["checksum_verified"] is True
    assert prov["checksum_algorithm"] == "MD5"
    assert prov["expected_dat_checksum"] == expected_dat_md5
    assert prov["actual_dat_checksum"] == expected_dat_md5
    assert prov["expected_hdr_checksum"] == expected_hdr_md5
    assert prov["actual_hdr_checksum"] == expected_hdr_md5
    assert prov["wavelength_units_source"].startswith("dataset_config_provenance:")
    np.testing.assert_array_equal(cube.cube, expected_arr)
    assert cube.cube.tobytes() == expected_arr.tobytes()

    prep_cfg = build_grapevine_poc_preprocessing_config()
    assert prep_cfg.normalization_method == NormalizationMethod.NONE
    res = PreprocessingPipeline(prep_cfg).run(cube)
    assert res.radiometric_status == RadiometricStatus.REFLECTANCE.value
    assert res.operations_applied["normalization"] == {"method": "none"}
    np.testing.assert_array_equal(res.processed_cube.cube, expected_arr)
    assert res.processed_cube.cube.tobytes() == expected_arr.tobytes()


def test_caller_cannot_disable_or_bypass_checksum_verification(
    shared_valid_512_cube: Tuple[Path, Path, np.ndarray],
):
    """Public signature exposes no checksum-disable flag and config cannot downgrade status contract."""
    sig = inspect.signature(verify_and_load_grapevine_reflectance_cube)
    assert "verify_checksum" not in sig.parameters

    hdr_p, bin_p, _ = shared_valid_512_cube
    with pytest.raises(TypeError):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, verify_checksum=False)  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="Invalid radiometric_status"):
        verify_and_load_grapevine_reflectance_cube(
            bin_p,
            hdr_path=hdr_p,
            config=GrapevineRadiometricConfig(radiometric_status="Raw DN"),
        )


def test_modified_binary_with_exact_dimensions_and_size_fails_authentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Correct layout and exact 213,909,504-byte size still fail closed if MD5 differs (even by 1 byte)."""
    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_fast_non_zero_213mb_dat(bin_p)
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS)

    # 1. Against REAL unmodified manifest: rejects synthetic file (never matches Dataverse MD5/hdr)
    with pytest.raises(ValueError, match="(size mismatch|checksum mismatch)"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # 2. Against mocked manifest matching clean file, modify 1 byte preserving exact 213,909,504-byte size
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )
    with bin_p.open("r+b") as fh:
        fh.seek(1024)
        fh.write(b"\x01")
    assert bin_p.stat().st_size == GRAPEVINE_DAT_BYTES

    with pytest.raises(ValueError, match="Binary MD5 checksum mismatch"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)


def test_missing_official_checksum_or_file_id_fails_closed(
    shared_valid_512_cube: Tuple[Path, Path, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
):
    """Entries missing official MD5 digests, using unsupported algorithms, or missing file IDs fail closed."""
    hdr_p, bin_p, _ = shared_valid_512_cube

    # Missing dat_md5
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p, dat_md5=""),
    )
    with pytest.raises(ValueError, match="Official MD5 checksum unavailable"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # Missing hdr_md5
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p, hdr_md5=""),
    )
    with pytest.raises(ValueError, match="Official MD5 checksum unavailable"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # Unsupported checksum algorithm
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p, checksum_algorithm="SHA1"),
    )
    with pytest.raises(ValueError, match="Unsupported checksum algorithm"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # Missing manifest dat_file_id / hdr_file_id
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p, dat_file_id=0),
    )
    with pytest.raises(ValueError, match="lacks valid official Dataverse file IDs"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)


def test_header_from_another_manifest_entry_cannot_authenticate_different_cube(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Cross-entry header path, file ID, or header content substitution is rejected."""
    hdr_a, bin_a = _create_manifest_paths(tmp_path, "2020-09-10_003")
    hdr_b, bin_b = _create_manifest_paths(tmp_path, "2020-09-10_013")
    _write_fast_non_zero_213mb_dat(bin_a)
    _write_fast_non_zero_213mb_dat(bin_b)
    _write_envi_hdr(hdr_a, description="Cube A Specim IQ")
    _write_envi_hdr(hdr_b, description="Cube B Specim IQ")

    # 1. Mismatched header path from another manifest entry (_013 hdr with _003 dat)
    with pytest.raises(ValueError, match="Mismatched Grapevine header"):
        verify_and_load_grapevine_reflectance_cube(bin_a, hdr_path=hdr_b, use_memmap=False)

    # 2. Mismatched caller hdr_file_id from another manifest entry (153375 vs 153218)
    with pytest.raises(ValueError, match="Dataverse header file ID mismatch"):
        verify_and_load_grapevine_reflectance_cube(
            bin_a, hdr_path=hdr_a, use_memmap=False, hdr_file_id=153375
        )

    # 3. Substituting _013 header bytes into _003 hdr fails hdr_md5 check
    entry_a = next(e for e in GRAPEVINE_POC_SAMPLE_MANIFEST if e.directory_name == "2020-09-10_003")
    patched_a = replace(
        entry_a,
        dat_md5=_file_md5(bin_a),
        hdr_md5=_file_md5(hdr_a),
        dat_bytes=int(bin_a.stat().st_size),
        hdr_bytes=int(hdr_a.stat().st_size),
    )
    monkeypatch.setattr(grapevine_mod, "GRAPEVINE_POC_SAMPLE_MANIFEST", (patched_a,))

    hdr_a.write_bytes(hdr_b.read_bytes())
    with pytest.raises(ValueError, match="Header MD5 checksum mismatch"):
        verify_and_load_grapevine_reflectance_cube(bin_a, hdr_path=hdr_a, use_memmap=False)


def test_unverified_candidate_loader_never_promotes_to_reflectance(tmp_path: Path):
    """Unauthenticated candidate loading keeps explicit unverified status and never claims Reflectance."""
    hdr_p = tmp_path / "candidate.hdr"
    bin_p = tmp_path / "candidate.dat"
    arr = np.full((6, 6, 204), 0.25, dtype="<f4")
    _write_test_envi(hdr_p, bin_p, arr, data_type=4, wls=REAL_SPECIM_IQ_204_WLS)

    candidate = load_grapevine_unverified_candidate_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
    assert candidate.radiometric_status == RADIOMETRIC_STATUS_UNVERIFIED_CANDIDATE
    assert candidate.radiometric_status != RADIOMETRIC_STATUS_VERIFIED_REFLECTANCE
    assert candidate.metadata["radiometric_provenance"]["checksum_verified"] is False
    assert candidate.metadata["radiometric_provenance"]["is_verified_reflectance"] is False


def test_grapevine_memmap_load_pipeline_and_windows_cleanup(monkeypatch: pytest.MonkeyPatch):
    """use_memmap=True matches in-memory bytes, runs pipeline cleanly, and cleans up on Windows."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        hdr_p, bin_p = _create_manifest_paths(base, "2020-09-10_013")

        arr = np.broadcast_to(
            np.linspace(0.05, 0.75, 204, dtype="<f4")[None, None, :],
            (512, 512, 204),
        ).copy()
        arr[0, :, :] = 0.33
        _write_test_envi(hdr_p, bin_p, arr, data_type=4, wls=REAL_SPECIM_IQ_204_WLS)

        monkeypatch.setattr(
            grapevine_mod,
            "GRAPEVINE_POC_SAMPLE_MANIFEST",
            _mock_manifest_entry("2020-09-10_013", hdr_p, bin_p),
        )

        inmem_cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
        memmap_cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=True)

        assert memmap_cube.metadata["use_memmap"] is True
        assert memmap_cube.metadata["loaded_from_verified_fd"] is True
        assert memmap_cube.metadata["memmap_mode"] == "r"
        assert memmap_cube.metadata["radiometric_provenance"]["checksum_verified"] is True
        assert memmap_cube.metadata["radiometric_provenance"]["snapshot_authenticated"] is True
        snap_path = Path(memmap_cube.metadata["radiometric_provenance"]["snapshot_path"])
        snap_dir = snap_path.parent
        assert snap_path.exists()
        # Exact snapshot binary on disk matches official expected MD5 checksum
        assert _file_md5(snap_path) == _file_md5(bin_p)
        # Loader consumed the private snapshot, not the original source path
        assert Path(memmap_cube.metadata["binary_path"]) == snap_path
        assert snap_path != bin_p
        # Snapshot is read-only on disk (PermissionError on write open) and via cube array
        with pytest.raises(PermissionError):
            with snap_path.open("r+b"):
                pass

        assert isinstance(memmap_cube.cube.base, np.memmap)
        assert memmap_cube.cube.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            memmap_cube.cube[0, 0, 0] = 0.99

        assert inmem_cube.metadata["loaded_from_verified_fd"] is True
        assert inmem_cube.metadata["memmap_mode"] == "ram_copy_readonly"
        assert inmem_cube.metadata["radiometric_provenance"]["snapshot_authenticated"] is True
        assert inmem_cube.metadata["radiometric_provenance"]["snapshot_path"] is None
        assert inmem_cube.cube.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            inmem_cube.cube[0, 0, 0] = 0.99

        assert memmap_cube.cube.dtype == np.dtype("<f4")
        np.testing.assert_array_equal(memmap_cube.cube, inmem_cube.cube)
        assert memmap_cube.cube.tobytes() == inmem_cube.cube.tobytes()

        res = PreprocessingPipeline(build_grapevine_poc_preprocessing_config()).run(memmap_cube)
        assert res.radiometric_status == RadiometricStatus.REFLECTANCE.value
        assert res.operations_applied["normalization"] == {"method": "none"}
        np.testing.assert_array_equal(res.processed_cube.cube, inmem_cube.cube)
        assert res.processed_cube.cube.tobytes() == inmem_cube.cube.tobytes()

        # Original source can be unlinked on Windows while snapshot-backed memmap_cube is alive
        bin_p.unlink()
        assert not bin_p.exists()
        assert snap_path.exists()

        # Releasing cube & pipeline result closes memmap handle and cleans up temp snapshot dir
        del memmap_cube, inmem_cube, res
        gc.collect()
        assert not snap_path.exists()
        assert not snap_dir.exists()


def test_use_memmap_false_leaves_no_open_handles_while_cube_is_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """In-memory load closes temporary mmap/auth file handles before returning."""
    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_013")
    _write_fast_non_zero_213mb_dat(bin_p)
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS)

    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_013", hdr_p, bin_p),
    )

    inmem_cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
    bin_p.unlink()
    assert not bin_p.exists()
    assert inmem_cube.shape == (512, 512, 204)


def test_path_traversal_symlinks_and_dataset_root_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Enforce path traversal rejection, symlink rejection, and dataset_root containment."""
    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_fast_non_zero_213mb_dat(bin_p)
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS)

    traversal_bin = bin_p.parent / ".." / "results" / bin_p.name
    with pytest.raises(ValueError, match="Path traversal"):
        verify_and_load_grapevine_reflectance_cube(traversal_bin, hdr_path=hdr_p, use_memmap=False)

    other_root = tmp_path / "approved_root"
    other_root.mkdir()
    with pytest.raises(ValueError, match="escape approved dataset_root"):
        verify_and_load_grapevine_reflectance_cube(
            bin_p, hdr_path=hdr_p, use_memmap=False, dataset_root=other_root
        )

    monkeypatch.setattr(Path, "is_symlink", lambda self: self == bin_p)
    with pytest.raises(ValueError, match="Symlink component"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)


def test_source_modification_replacement_and_header_swap_isolated_by_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Modifying/replacing source .dat or .hdr after snapshot creation never alters loaded cube."""
    snap_root = tmp_path / "isolated_snapshots"
    snap_root.mkdir()
    orig_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        grapevine_mod.tempfile,
        "mkdtemp",
        lambda prefix="": orig_mkdtemp(prefix=prefix, dir=snap_root),
    )

    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    band_curve = np.linspace(0.10, 0.70, 204, dtype="<f4")
    expected_arr = np.broadcast_to(band_curve[None, None, :], (512, 512, 204)).copy()
    _write_test_envi(hdr_p, bin_p, expected_arr, data_type=4, wls=REAL_SPECIM_IQ_204_WLS)
    expected_md5 = _file_md5(bin_p)

    # Replacement payload with identical size but bogus pixel values
    evil_bin = tmp_path / "evil_replacement.dat"
    _write_fast_non_zero_213mb_dat(evil_bin)

    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )

    # Hook right when load_envi_cube_from_handle is called (after hdr read/auth & snapshot auth):
    # overwrite/replace source bin_p and hdr_p on disk BEFORE snapshot loading proceeds.
    orig_loader = grapevine_mod.load_envi_cube_from_handle
    seen_load_paths = []
    orig_hdr_bytes = hdr_p.read_bytes()

    def _replace_sources_before_load(*args, **kwargs):
        seen_load_paths.append(Path(kwargs["binary_path"]))
        assert kwargs["hdr"].bands == 204
        hdr_p.write_text("ENVI\nsamples = 1\nlines = 1\nbands = 1\ndata type = 12\ninterleave = bsq\n", encoding="utf-8")
        evil_bin.replace(bin_p)
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(grapevine_mod, "load_envi_cube_from_handle", _replace_sources_before_load)
    memmap_cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=True)

    # Loader consumed snapshot path inside snap_root, NOT source bin_p; loaded pixels match authentic data
    assert len(seen_load_paths) == 1
    assert seen_load_paths[0].parent.parent == snap_root
    assert _file_md5(seen_load_paths[0]) == expected_md5
    assert _file_md5(bin_p) != expected_md5
    np.testing.assert_array_equal(memmap_cube.cube, expected_arr)
    assert memmap_cube.cube.tobytes() == expected_arr.tobytes()
    assert memmap_cube.cube.flags.writeable is False

    # Mutate original source file AGAIN post-load — snapshot-backed memmap remains unaffected
    with bin_p.open("r+b") as writer:
        writer.seek(0)
        writer.write(b"\x7f\x7f\x7f\x7f" * 64)
    np.testing.assert_array_equal(memmap_cube.cube, expected_arr)

    assert close_grapevine_snapshot(memmap_cube) is True
    assert list(snap_root.iterdir()) == []

    # Restore clean header/source and confirm use_memmap=False cleans snapshot immediately on return
    monkeypatch.undo()
    monkeypatch.setattr(
        grapevine_mod.tempfile,
        "mkdtemp",
        lambda prefix="": orig_mkdtemp(prefix=prefix, dir=snap_root),
    )
    hdr_p.write_bytes(orig_hdr_bytes)
    _write_test_envi(hdr_p, bin_p, expected_arr, data_type=4, wls=REAL_SPECIM_IQ_204_WLS)
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )
    inmem_cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
    assert list(snap_root.iterdir()) == []
    with bin_p.open("r+b") as writer:
        writer.seek(0)
        writer.write(b"\xff\xff\xff\xff" * 64)
    np.testing.assert_array_equal(inmem_cube.cube, expected_arr)


def test_snapshot_cleaned_up_on_auth_or_load_exceptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Failed checksum or post-snapshot loading failure never leaves temporary snapshots behind."""
    snap_root = tmp_path / "err_snapshots"
    snap_root.mkdir()
    orig_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        grapevine_mod.tempfile,
        "mkdtemp",
        lambda prefix="": orig_mkdtemp(prefix=prefix, dir=snap_root),
    )

    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_fast_non_zero_213mb_dat(bin_p)
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS)

    # 1. Checksum mismatch must clean up snapshot directory
    with pytest.raises(ValueError, match="Binary MD5 checksum mismatch|Header"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=True)
    assert list(snap_root.iterdir()) == []

    # 2. All-zero binary (or exception inside load_envi_cube_from_handle) must clean up snapshot directory
    with bin_p.open("wb") as fh:
        fh.truncate(GRAPEVINE_DAT_BYTES)
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )
    with pytest.raises(ValueError, match="all-zero payload"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=True)
    assert list(snap_root.iterdir()) == []


def test_grapevine_wavelength_validation_rejects_invalid_vectors_and_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Reject NaN, Inf, descending, duplicate, wrong-unit, and un-provenanced missing-unit headers."""
    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_fast_non_zero_213mb_dat(bin_p)

    # 1. NaN wavelength
    nan_wls = REAL_SPECIM_IQ_204_WLS.copy()
    nan_wls[100] = np.nan
    _write_envi_hdr(hdr_p, wls=nan_wls)
    with pytest.raises(ValueError, match="non-finite"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # 2. Infinite wavelength
    inf_wls = REAL_SPECIM_IQ_204_WLS.copy()
    inf_wls[203] = np.inf
    _write_envi_hdr(hdr_p, wls=inf_wls)
    with pytest.raises(ValueError, match="non-finite"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # 3. Descending wavelength vector
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS[::-1])
    with pytest.raises(ValueError, match="strictly ascending"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # 4. Duplicate wavelength value
    dup_wls = REAL_SPECIM_IQ_204_WLS.copy()
    dup_wls[50] = dup_wls[49]
    _write_envi_hdr(hdr_p, wls=dup_wls)
    with pytest.raises(ValueError, match="strictly ascending"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # 5. Wrong wavelength units
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS, wavelength_units="um")
    with pytest.raises(ValueError, match="wavelength units"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    # 6. Explicit valid nm units succeed when authenticated
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS, wavelength_units="nm")
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )
    cube_nm = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
    assert cube_nm.metadata["radiometric_provenance"]["wavelength_units_source"] == "envi_header_explicit"
    monkeypatch.undo()

    # 7. Missing units WITH vs WITHOUT explicit provenance
    _write_envi_hdr(hdr_p, wls=REAL_SPECIM_IQ_204_WLS, wavelength_units=None)
    with pytest.raises(ValueError, match="missing 'wavelength units'"):
        verify_and_load_grapevine_reflectance_cube(
            bin_p,
            hdr_path=hdr_p,
            config=GrapevineRadiometricConfig(allow_missing_wavelength_units=False),
            use_memmap=False,
        )
    with pytest.raises(ValueError, match="missing 'wavelength units'"):
        verify_and_load_grapevine_reflectance_cube(
            bin_p,
            hdr_path=hdr_p,
            config=GrapevineRadiometricConfig(missing_wavelength_units_provenance=""),
            use_memmap=False,
        )


def test_grapevine_header_layout_and_sensor_rejections(tmp_path: Path):
    """Reject wrong sensor ID, interleave, byte order, dimensions, and raw uint16 data type."""
    hdr_p, bin_p = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_fast_non_zero_213mb_dat(bin_p)

    _write_envi_hdr(hdr_p, sensor_type="HySpex VNIR-1800")
    with pytest.raises(ValueError, match="sensor identity"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    _write_envi_hdr(hdr_p, sensor_type=None)
    with pytest.raises(ValueError, match="sensor identity"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    _write_envi_hdr(hdr_p, interleave="BSQ")
    with pytest.raises(ValueError, match="interleave"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    _write_envi_hdr(hdr_p, byte_order=1)
    with pytest.raises(ValueError, match="byte order"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    _write_envi_hdr(hdr_p, lines=512, samples=512, bands=203, wls=REAL_SPECIM_IQ_204_WLS[:-1])
    with pytest.raises(ValueError, match="dimensions"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)

    _write_envi_hdr(hdr_p, data_type=12)
    with pytest.raises(ValueError, match="not raw DN"):
        verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)


def test_grapevine_manifest_directory_and_size_gates(tmp_path: Path):
    """Reject arbitrary REFLECTANCE_* files, non-manifest WW7TY7 files, wrong dirs, wrong size, wrong file ID."""
    arb_hdr = tmp_path / "REFLECTANCE_arbitrary.hdr"
    arb_bin = tmp_path / "REFLECTANCE_arbitrary.dat"
    _write_envi_hdr(arb_hdr)
    arb_bin.write_bytes(b"\x00\x00\x80\x3f")
    with pytest.raises(ValueError, match="outside the approved 8-entry Grapevine POC manifest"):
        verify_and_load_grapevine_reflectance_cube(arb_bin, hdr_path=arb_hdr, use_memmap=False)

    out_hdr, out_bin = _create_manifest_paths(tmp_path, "2020-10-02_034")
    _write_envi_hdr(out_hdr)
    _write_fast_non_zero_213mb_dat(out_bin)
    with pytest.raises(ValueError, match="outside the approved 8-entry Grapevine POC manifest"):
        verify_and_load_grapevine_reflectance_cube(out_bin, hdr_path=out_hdr, use_memmap=False)

    wrong_dir = tmp_path / "wrong_folder" / "results"
    wrong_dir.mkdir(parents=True)
    wrong_hdr = wrong_dir / "REFLECTANCE_2020-09-10_003.hdr"
    wrong_bin = wrong_dir / "REFLECTANCE_2020-09-10_003.dat"
    _write_envi_hdr(wrong_hdr)
    wrong_bin.write_bytes(b"\x00\x00\x80\x3f")
    with pytest.raises(ValueError, match="Invalid directory layout"):
        verify_and_load_grapevine_reflectance_cube(wrong_bin, hdr_path=wrong_hdr, use_memmap=False)

    ok_hdr, ok_bin = _create_manifest_paths(tmp_path, "2020-09-10_003")
    _write_envi_hdr(ok_hdr)
    ok_bin.write_bytes(b"\x00\x00\x80\x3f" * 16)
    with pytest.raises(ValueError, match="Unexpected binary size"):
        verify_and_load_grapevine_reflectance_cube(ok_bin, hdr_path=ok_hdr, use_memmap=False)

    _write_fast_non_zero_213mb_dat(ok_bin)
    with pytest.raises(ValueError, match="Dataverse file ID mismatch"):
        verify_and_load_grapevine_reflectance_cube(
            ok_bin, hdr_path=ok_hdr, use_memmap=False, dat_file_id=999999
        )


def test_grapevine_wavelength_index_feasibility(
    shared_valid_512_cube: Tuple[Path, Path, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
):
    """Real Specim IQ 204-band grid supports NDVI/NDRE/GNDVI/SAVI/PRI and blocks NDWI."""
    hdr_p, bin_p, _ = shared_valid_512_cube
    monkeypatch.setattr(
        grapevine_mod,
        "GRAPEVINE_POC_SAMPLE_MANIFEST",
        _mock_manifest_entry("2020-09-10_003", hdr_p, bin_p),
    )

    cube = verify_and_load_grapevine_reflectance_cube(bin_p, hdr_path=hdr_p, use_memmap=False)
    suite = calculate_index_suite(cube)

    for idx_name in GRAPEVINE_SUPPORTED_INDICES:
        assert suite[idx_name].status == IndexStatus.AVAILABLE
    for idx_name in GRAPEVINE_UNSUPPORTED_INDICES:
        assert suite[idx_name].status == IndexStatus.UNAVAILABLE


def test_grapevine_poc_manifest_integrity_and_guardrails():
    """Verify all 8 official manifest entries preserve Dataverse IDs, MD5s, and biological guardrails."""
    assert len(GRAPEVINE_POC_SAMPLE_MANIFEST) == 8
    dir_names = {entry.directory_name for entry in GRAPEVINE_POC_SAMPLE_MANIFEST}
    assert len(dir_names) == 8

    for entry in GRAPEVINE_POC_SAMPLE_MANIFEST:
        assert entry.dat_filename == f"REFLECTANCE_{entry.directory_name}.dat"
        assert entry.hdr_filename == f"REFLECTANCE_{entry.directory_name}.hdr"
        assert entry.relative_directory == "results"
        assert entry.checksum_algorithm == "MD5"
        assert entry.dat_bytes == 213_909_504
        assert entry.hdr_bytes == 2_007
        assert entry.dat_file_id > 0 and entry.hdr_file_id > 0
        assert re.fullmatch(r"[0-9a-f]{32}", entry.dat_md5) is not None
        assert re.fullmatch(r"[0-9a-f]{32}", entry.hdr_md5) is not None
        assert entry.has_darkref and entry.has_whiteref and entry.has_raw_capture
        assert entry.vine_plant_id is None  # Never fabricated
        assert entry.has_pixel_masks is False
        assert entry.has_severity_scores is False
        assert entry.is_technical_poc_sample is True
        assert entry.is_statistically_valid_ml_dataset is False
