"""
Tests for Task 6.1: Real Wheat Septoria ENVI/HySpex Loader, Metadata Mapping,
Partially-Verified Coordinate Configs/QC, File Integrity Checks, and Group Splits.

Uses small synthetic ENVI/CSV fixtures strictly for software verification.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.data.envi_loader import (
    inspect_envi_binary,
    load_envi_cube,
    parse_envi_header,
)
from src.datasets import (
    CoordinateTransformMode,
    SplitConfig,
    SplitError,
    SplitStrategy,
    VerificationStatus,
    audit_wheat_septoria_integrity,
    create_swir_transform_config,
    create_vnir_transform_config,
    extract_leaf_pixel_spectra,
    load_wheat_septoria_dataset_with_report,
    map_group_leaf_coordinates,
    parse_leaf_coordinate_csv,
    parse_wheat_septoria_metadata_tables,
    split_dataset,
)


def _write_envi_hdr(
    path: Path,
    lines: int,
    samples: int,
    bands: int,
    header_offset: int,
    wls: np.ndarray,
    data_ignore: int = 4095,
    acq_date: str = "2021-03-11",
    sensor_id: str = "VNIR_1024_SN00601",
) -> None:
    wl_str = ", ".join(f"{w:.6f}" for w in wls)
    text = f"""ENVI
description = {{
 ID = {sensor_id}
 Pixelsize x = 0.000280
 Pixelsize y = 0.000280
}}
lines = {lines}
bands = {bands}
samples = {samples}
header offset = {header_offset}
acquisition date = {acq_date}
data type = 12
data ignore value = {data_ignore}
interleave = bil
byte order = 0
wavelength units = nm
wavelength = {{{wl_str}}}
"""
    path.write_text(text, encoding="utf-8")


def _write_bil_uint16(
    path: Path,
    cube_hw_b: np.ndarray,
    header_offset: int = 64,
) -> None:
    """Write (lines, samples, bands) uint16 array in ENVI BIL order after header_offset bytes."""
    bil = np.ascontiguousarray(cube_hw_b.transpose(0, 2, 1).astype("<u2"))
    with path.open("wb") as f:
        f.write(b"\xaa" * header_offset)
        f.write(bil.tobytes())


def _create_mini_wheat_septoria_fixture(root: Path) -> None:
    """Create a realistic mini dataset tree mimicking minor project data/."""
    ann_dir = root / "dataverse_files" / "Data annotation"
    ann_dir.mkdir(parents=True)

    # Data_description.csv covering pots 01..06 (2 sides x 2 leaves each = 24 entries)
    dd_lines = [
        "Table: Identification of wheat leaf samples and their infection status. ;;;;;;;",
        ";;;;;;;",
        "Pot [1];Side [2];Leaf [3];Genotype [4];Treatment [5];Confidence level [6];;Notes",
    ]
    cnt_lines_header = [
        "Table: Counts ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;",
        ";;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;",
        ";;Date (dpi) [1];-1;;0;",
        "Pot [2];Genotype [3];Treatment [4];G [5];D [6];G;D",
    ]
    vnir_lines = list(cnt_lines_header)
    swir_lines = list(cnt_lines_header)

    for pot in range(1, 7):
        geno = "EPO_68" if pot <= 3 else "EPO_67"
        trt = "Infected" if pot % 2 == 1 else "Non-infected"
        conf = "1" if pot != 4 else "2"
        for side in ("G", "D"):
            for leaf in (1, 2):
                dd_lines.append(f"{pot};{side};{leaf};{geno};{trt};{conf};;")
        vnir_lines.append(f"{pot:02d};{geno};{trt};2;2;2;2")
        swir_lines.append(f"{pot:02d};{geno};{trt};2;2;2;2")

    (ann_dir / "Data_description.csv").write_text("\n".join(dd_lines), encoding="latin-1")
    (ann_dir / "VNIR_data.csv").write_text("\n".join(vnir_lines), encoding="latin-1")
    (ann_dir / "SWIR_data.csv").write_text("\n".join(swir_lines), encoding="latin-1")

    # Small synthetic VNIR (lines=32, samples=60, bands=6) & SWIR (lines=24, samples=40, bands=6)
    vnir_wls = np.linspace(411.36, 993.17, 6)
    swir_wls = np.linspace(964.18, 2494.39, 6)

    vnir_base = root / "20210311VNIR"
    swir_base = root / "20210311SWIR"
    vnir_base.mkdir()
    swir_base.mkdir()

    def _populate_group(sensor: str, s_dir: Path, pot: int, side: str, corrupt: str = "") -> None:
        gid = f"{pot:02d}_{side}"
        if corrupt == "missing_folder":
            return
        gdir = s_dir / gid
        gdir.mkdir()
        if sensor == "VNIR":
            lines, samples, bands, offset, wls, dc_true, ann_w = 32, 60, 6, 64, vnir_wls, 10, 40
        else:
            lines, samples, bands, offset, wls, dc_true, ann_w = 24, 40, 6, 32, swir_wls, -2, 34

        cube = np.full((lines, samples, bands), 120, dtype=np.uint16)
        # Bright sloped leaf strips so broadband geometric fit has clear gradient
        xs = np.arange(samples)
        y1_curve = (6 + 0.12 * xs).round().astype(int)
        y2_curve = (16 + 0.08 * xs).round().astype(int)
        for x in xs:
            cube[y1_curve[x] - 2 : y1_curve[x] + 3, x, :] = 2500
            cube[y2_curve[x] - 2 : y2_curve[x] + 3, x, :] = 2400

        if corrupt == "all_zero":
            cube[:] = 0
        elif corrupt == "partial_zero":
            cube[:12, :, :] = 0

        if corrupt != "missing_hdr":
            _write_envi_hdr(
                gdir / f"{gid}.hdr",
                lines=lines,
                samples=samples,
                bands=bands,
                header_offset=offset,
                wls=wls,
                data_ignore=4095 if sensor == "VNIR" else 16383,
                sensor_id=f"{sensor}_SYNTH",
            )

        if corrupt != "missing_bin":
            _write_bil_uint16(gdir / f"{gid}.hyspex", cube, header_offset=offset)
            if corrupt == "truncated_bin":
                raw = (gdir / f"{gid}.hyspex").read_bytes()
                (gdir / f"{gid}.hyspex").write_bytes(raw[: len(raw) // 2])

        # Write fake JPG preview (never loadable as cube)
        (gdir / f"{gid}.jpg").write_bytes(b"\xff\xd8\xff\xe0FAKEJPG")

        # Leaf CSVs in cropped coords: VNIR col1 in [1..ann_w], SWIR col1 in [1..ann_w] flipped
        for lnum, y_curve in ((1, y1_curve), (2, y2_curve)):
            csv_p = gdir / f"{gid}_leaf{lnum}.csv"
            if corrupt == "null_byte_csv" and lnum == 1:
                csv_p.write_bytes(b"\x00" * 128)
                continue
            rows_txt = []
            for c1 in range(1, ann_w + 1):
                x_nat = (samples - c1 + dc_true) if sensor == "SWIR" else (c1 - 1 + dc_true)
                yc = int(y_curve[x_nat])
                for r0b in range(yc - 2, yc + 3):
                    rows_txt.append(f"{r0b + 1},{c1}")
            csv_p.write_text("\n".join(rows_txt), encoding="utf-8")

    # Clean pots: 01_G, 01_D, 02_G, 02_D, 03_G, 04_G, 05_G, 06_G
    for pot in (1, 2):
        for side in ("G", "D"):
            _populate_group("VNIR", vnir_base, pot, side)
            _populate_group("SWIR", swir_base, pot, side)

    # Pot 03..06: clean D, problematic G variants in VNIR
    _populate_group("VNIR", vnir_base, 3, "G")
    _populate_group("VNIR", vnir_base, 3, "D", corrupt="all_zero")
    _populate_group("VNIR", vnir_base, 4, "G")
    _populate_group("VNIR", vnir_base, 4, "D", corrupt="partial_zero")
    _populate_group("VNIR", vnir_base, 5, "G", corrupt="missing_hdr")
    _populate_group("VNIR", vnir_base, 5, "D", corrupt="null_byte_csv")
    _populate_group("VNIR", vnir_base, 6, "G", corrupt="missing_folder")
    _populate_group("VNIR", vnir_base, 6, "D", corrupt="truncated_bin")

    # Clean SWIR for 03_G, 04_G, 05_G, 06_G; put misplaced foreign files inside 03_G
    for pot in (3, 4, 5, 6):
        _populate_group("SWIR", swir_base, pot, "G")
        _populate_group("SWIR", swir_base, pot, "D", corrupt="missing_bin" if pot == 6 else "")
    (swir_base / "03_G" / "06_D.hdr").write_text("ENVI\n", encoding="utf-8")
    (swir_base / "03_G" / "06_D.hyspex").write_bytes(b"\x00" * 100)


def test_envi_header_bil_loading_wavelengths_and_jpg_rejection(tmp_path: Path):
    """Verify ENVI .hdr parsing, BIL uint16 loading, header offset, wavelengths, and JPG block."""
    wls = np.array([411.36, 550.0, 670.5, 800.0, 993.17], dtype=np.float64)
    rng = np.random.default_rng(7)
    arr = rng.integers(50, 3900, size=(12, 16, 5), dtype=np.uint16)
    hdr_p = tmp_path / "cube.hdr"
    bin_p = tmp_path / "cube.hyspex"
    jpg_p = tmp_path / "cube.jpg"

    _write_envi_hdr(hdr_p, lines=12, samples=16, bands=5, header_offset=128, wls=wls, data_ignore=4095)
    _write_bil_uint16(bin_p, arr, header_offset=128)
    jpg_p.write_bytes(b"NOT_A_CUBE")

    hdr = parse_envi_header(hdr_p)
    assert hdr.lines == 12
    assert hdr.samples == 16
    assert hdr.bands == 5
    assert hdr.header_offset == 128
    assert hdr.data_ignore_value == 4095
    assert hdr.acquisition_date == "2021-03-11"
    np.testing.assert_allclose(hdr.wavelengths, wls)

    cube = load_envi_cube(bin_p, hdr_path=hdr_p, use_memmap=True)
    assert cube.shape == (12, 16, 5)
    assert cube.dtype == np.dtype("<u2")
    assert "Raw DN" in cube.radiometric_status
    np.testing.assert_array_equal(cube.cube, arr)
    np.testing.assert_allclose(cube.wavelengths, wls)
    assert cube.metadata["data_ignore_value"] == 4095

    with pytest.raises(ValueError, match="Preview image|Refusing to load preview"):
        load_envi_cube(jpg_p)


def test_binary_validation_rejects_truncated_and_zero_payloads(tmp_path: Path):
    """Ensure truncated, all-zero, and partial-zero binaries are flagged accurately."""
    wls = np.array([500.0, 600.0, 700.0])
    hdr_p = tmp_path / "z.hdr"
    bin_p = tmp_path / "z.hyspex"
    _write_envi_hdr(hdr_p, lines=10, samples=8, bands=3, header_offset=16, wls=wls)
    hdr = parse_envi_header(hdr_p)

    # 1) All-zero payload
    zeros = np.zeros((10, 8, 3), dtype=np.uint16)
    _write_bil_uint16(bin_p, zeros, header_offset=16)
    insp_zero = inspect_envi_binary(bin_p, hdr)
    assert insp_zero.is_all_zero is True
    assert insp_zero.zero_lines_count == 10
    with pytest.raises(ValueError, match="all-zero"):
        load_envi_cube(bin_p, reject_all_zero=True)

    # 2) Partial-zero payload
    partial = np.full((10, 8, 3), 500, dtype=np.uint16)
    partial[:4, :, :] = 0
    _write_bil_uint16(bin_p, partial, header_offset=16)
    insp_part = inspect_envi_binary(bin_p, hdr)
    assert insp_part.is_partial_zero is True
    assert insp_part.zero_lines_count == 4
    with pytest.raises(ValueError, match="partially zero-filled"):
        load_envi_cube(bin_p, reject_partial_zero=True)

    # 3) Truncated binary
    raw = bin_p.read_bytes()
    bin_p.write_bytes(raw[:-20])
    insp_trunc = inspect_envi_binary(bin_p, hdr)
    assert insp_trunc.is_truncated is True
    with pytest.raises(ValueError, match="Truncated binary"):
        load_envi_cube(bin_p)


def test_coordinate_parsing_preservation_transforms_and_qc(tmp_path: Path):
    """Verify untouched original coords, VNIR/SWIR configs, PARTIALLY_VERIFIED tag, and QC rejection."""
    csv_p = tmp_path / "leaf1.csv"
    # Include 1 duplicate and normal pixels
    csv_p.write_text("10,1\n10,1\n11,2\n12,3\n13,4\n14,5\n15,6\n16,7\n17,8\n18,9\n", encoding="utf-8")
    parsed = parse_leaf_coordinate_csv(csv_p, expected_max_row=420, expected_max_col=307)
    assert parsed.is_valid is True
    assert parsed.duplicate_count == 1
    assert parsed.original_coords.shape == (10, 2)
    raw_snapshot = parsed.original_coords.copy()

    # Diagnostic-only mode must refuse pixel export and mark PARTIALLY_VERIFIED
    vnir_diag = create_vnir_transform_config(mode=CoordinateTransformMode.DIAGNOSTIC_ONLY)
    res_diag = map_group_leaf_coordinates([parsed], vnir_diag)[0]
    assert res_diag.verification_status == VerificationStatus.PARTIALLY_VERIFIED
    assert res_diag.transformed_coords is None
    assert res_diag.valid_extracted_coords.shape == (0, 2)
    assert res_diag.pixel_extraction_allowed is False
    np.testing.assert_array_equal(res_diag.original_coords, raw_snapshot)

    # EXPLICIT_FIXED without fixed_dc must fail explicitly
    with pytest.raises(ValueError, match="requires an explicit integer"):
        create_swir_transform_config(mode=CoordinateTransformMode.EXPLICIT_FIXED, fixed_dc=None)

    # SWIR explicit transform flips horizontal axis: cube_col = 320 - col1 + dc
    swir_cfg = create_swir_transform_config(
        mode=CoordinateTransformMode.EXPLICIT_FIXED,
        fixed_dc=-5,
        allow_labelled_pixel_export=True,
    )
    # Use enough width/rows so interior erosion yields valid pixels
    wide_rows = "\n".join(f"{r},{c}" for c in range(1, 51) for r in range(20, 26))
    csv_wide = tmp_path / "swir_leaf.csv"
    csv_wide.write_text(wide_rows, encoding="utf-8")
    parsed_swir = parse_leaf_coordinate_csv(csv_wide, expected_max_row=420, expected_max_col=307)
    res_swir = map_group_leaf_coordinates([parsed_swir], swir_cfg)[0]
    assert res_swir.verification_status == VerificationStatus.PARTIALLY_VERIFIED
    assert res_swir.qc_passed is True
    assert res_swir.pixel_extraction_allowed is True
    # Check transformed col for col1=1 is 320 - 1 + (-5) = 314
    col1_one = res_swir.transformed_coords[parsed_swir.original_coords[:, 1] == 1, 1]
    assert np.all(col1_one == 314)
    assert len(res_swir.valid_extracted_coords) > 0
    assert len(res_swir.valid_extracted_coords) < len(res_swir.transformed_coords)

    # Out-of-bounds fixed offset must fail QC and block export (320 - col1 + 50 >= 320 -> 0% in bounds)
    bad_cfg = create_swir_transform_config(
        mode=CoordinateTransformMode.EXPLICIT_FIXED,
        fixed_dc=50,
        allow_labelled_pixel_export=True,
    )
    res_bad = map_group_leaf_coordinates([parsed_swir], bad_cfg)[0]
    assert res_bad.verification_status == VerificationStatus.QC_FAILED
    assert res_bad.qc_passed is False
    assert res_bad.pixel_extraction_allowed is False
    assert len(res_bad.valid_extracted_coords) == 0

    # High geometric residual RMSE against a real cube slice must fail QC
    bad_cube = np.full((420, 320, 3), 100, dtype=np.float64)
    bad_cube[300:306, :, :] = 3000  # physical leaf sits far from CSV rows 20..25
    misfit_cfg = create_swir_transform_config(
        mode=CoordinateTransformMode.EXPLICIT_FIXED,
        fixed_dc=-5,
        allow_labelled_pixel_export=True,
    )
    res_misfit = map_group_leaf_coordinates([parsed_swir], misfit_cfg, cube_array=bad_cube)[0]
    assert res_misfit.verification_status == VerificationStatus.QC_FAILED
    assert res_misfit.qc_passed is False
    assert res_misfit.pixel_extraction_allowed is False


def test_null_byte_csv_detection(tmp_path: Path):
    """Verify null-byte CSVs are rejected explicitly and never treated as valid annotations."""
    null_csv = tmp_path / "corrupt_leaf.csv"
    null_csv.write_bytes(b"\x00" * 512)
    parsed = parse_leaf_coordinate_csv(null_csv)
    assert parsed.is_valid is False
    assert parsed.has_null_bytes is True
    assert "null bytes" in parsed.error_message.lower()


def test_metadata_integrity_audit_loader_and_leakage_resistant_splits(tmp_path: Path):
    """End-to-end check on mini fixture: integrity defects caught, valid loaded, splits leak-free."""
    _create_mini_wheat_septoria_fixture(tmp_path)

    meta = parse_wheat_septoria_metadata_tables(tmp_path)
    assert len(meta.leaf_metadata) == 24
    assert meta.leaf_metadata[(1, "D", 1)].genotype == "EPO_68"
    assert meta.leaf_metadata[(4, "G", 1)].confidence_level == 2
    assert meta.expected_leaf_counts[("VNIR", 1, "G", -1)] == 2

    integ = audit_wheat_septoria_integrity(tmp_path, scan_binary_payloads=True, dpi=-1)
    assert "VNIR:06_G" in integ.missing_groups
    assert "VNIR:05_G" in integ.missing_hdr_groups
    assert "VNIR:03_D" in integ.all_zero_groups
    assert "VNIR:04_D" in integ.partial_zero_groups
    assert "VNIR:06_D" in integ.truncated_binary_groups
    assert "VNIR:05_D/05_D_leaf1.csv" in integ.null_byte_csv_files
    assert "SWIR:06_D" in integ.missing_binary_groups
    assert "SWIR/03_G/06_D.hdr" in integ.misplaced_files

    # Diagnostic-only load: corrupt groups rejected, valid records retain raw coords but refuse pixel extraction
    ds_diag, rep_diag = load_wheat_septoria_dataset_with_report(tmp_path, dpi=-1)
    assert rep_diag.included_record_count > 0
    assert any(r.group_id == "03_D" and r.stage == "integrity" for r in rep_diag.rejected_samples)
    assert all(r.metadata["coordinate_mapping"]["verification_status"] == "PARTIALLY_VERIFIED" for r in ds_diag.records)
    with pytest.raises(ValueError, match="Refusing pixel-level sample extraction"):
        extract_leaf_pixel_spectra(ds_diag.records[0])

    # Per-image geometric fit with QC & export enabled on clean synthetic slopes
    vnir_fit = create_vnir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        dc_range=(5, 15),
        allow_labelled_pixel_export=True,
    )
    vnir_fit = type(vnir_fit)(**{**vnir_fit.__dict__, "native_height": 32, "native_width": 60, "expected_annotation_width": 40, "trim_margin_x_px": 4})
    swir_fit = create_swir_transform_config(
        mode=CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT,
        dc_range=(-5, 0),
        allow_labelled_pixel_export=True,
    )
    swir_fit = type(swir_fit)(**{**swir_fit.__dict__, "native_height": 24, "native_width": 40, "expected_annotation_width": 34, "trim_margin_x_px": 3})

    ds_fit, _ = load_wheat_septoria_dataset_with_report(
        tmp_path,
        dpi=-1,
        vnir_transform_config=vnir_fit,
        swir_transform_config=swir_fit,
        load_cubes=True,
    )
    assert ds_fit.n_samples > 0
    sample0 = ds_fit.records[0]
    assert sample0.metadata["coordinate_mapping"]["verification_status"] == "PARTIALLY_VERIFIED"
    assert sample0.metadata["coordinate_mapping"]["pixel_extraction_allowed"] is True
    with pytest.raises(ValueError, match="not VERIFIED"):
        extract_leaf_pixel_spectra(sample0)
    coords, spectra = extract_leaf_pixel_spectra(sample0, allow_partially_verified=True)
    assert len(coords) > 0 and spectra.shape == (len(coords), 6)

    # Group-aware split by plant_id keeps leaves & VNIR/SWIR images strictly separated
    sp = split_dataset(
        ds_fit,
        SplitConfig(strategy=SplitStrategy.GROUP_STRATIFIED, group_by="plant_id"),
    )
    assert sp.zero_biological_group_leakage is True
    assert sp.zero_image_overlap is True

    # Single-date temporal split must raise explicit SplitError
    with pytest.raises(SplitError, match="distinct acquisition dates"):
        split_dataset(ds_fit, SplitConfig(strategy=SplitStrategy.TEMPORAL))

    # Insufficient genotype count for 3-way split (only EPO_67 & EPO_68) must raise explicit SplitError
    with pytest.raises(SplitError, match="genotypes"):
        split_dataset(ds_fit, SplitConfig(strategy=SplitStrategy.GENOTYPE_HOLDOUT))
