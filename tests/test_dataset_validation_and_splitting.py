"""
Tests for Dataset Quality Validation and Leakage-Resistant Splitting (TASK 6).
"""

import numpy as np
import pytest

from src.datasets import (
    DatasetProvenance,
    LabelGranularity,
    LabelledDataset,
    SampleRecord,
    SplitConfig,
    SplitError,
    SplitStrategy,
    create_wheat_septoria_candidate_schema,
    get_wheat_septoria_provenance,
    split_dataset,
    validate_dataset,
)


def _build_repeated_leaf_dataset(
    n_leaves: int = 20,
    n_dates: int = 3,
    imbalance: bool = False,
) -> LabelledDataset:
    """Create a realistic longitudinal leaf dataset (multiple dates per leaf, 2 genotypes)."""
    wls = np.linspace(400.0, 900.0, 20)
    dates = [f"2024-05-{1 + d:02d}" for d in range(n_dates)]
    records = []
    idx = 0
    for l_idx in range(n_leaves):
        leaf_id = f"LEAF_{l_idx:03d}"
        plant_idx = l_idx // 2
        genotype = "Genotype_A" if plant_idx % 2 == 0 else "Genotype_B"
        if imbalance:
            label = "healthy" if l_idx < int(0.8 * n_leaves) else "infected"
        else:
            label = "healthy" if l_idx % 2 == 0 else "infected"

        for d_idx, acq_date in enumerate(dates):
            # Two distinct spatial patches per leaf/date sharing source_image_id
            for patch_idx in range(2):
                r0 = patch_idx * 16
                records.append(
                    SampleRecord(
                        sample_id=f"S_{idx:04d}",
                        label=label,
                        label_granularity=LabelGranularity.LEAF_LEVEL,
                        source_image_id=f"IMG_{l_idx % 10}_{d_idx}",
                        leaf_id=leaf_id,
                        plant_id=f"PLANT_{plant_idx:03d}",
                        genotype=genotype,
                        acquisition_date=acq_date,
                        days_post_inoculation=float(d_idx * 3),
                        spectral_range="VNIR",
                        spatial_shape=(64, 64),
                        num_bands=20,
                        wavelengths_nm=wls,
                        spatial_patch_bounds=(r0, r0 + 16, 0, 16),
                        metadata={"patch_idx": patch_idx},
                    )
                )
                idx += 1

    return LabelledDataset(
        provenance=get_wheat_septoria_provenance(),
        label_schema=create_wheat_septoria_candidate_schema(),
        records=records,
    )


def test_dataset_validation_detects_corrupt_invalid_duplicate_and_inconsistent_records(tmp_path):
    """Verify validate_dataset catches all integrity, annotation, and metadata errors."""
    valid_file = tmp_path / "good.bin"
    valid_file.write_bytes(b"ok")
    missing_file = tmp_path / "missing.bin"
    wls = np.array([450.0, 550.0, 650.0, 750.0])

    records = [
        # Valid record
        SampleRecord(
            sample_id="S1",
            label="healthy",
            label_granularity=LabelGranularity.LEAF_LEVEL,
            leaf_id="L1",
            plant_id="P1",
            genotype="G1",
            acquisition_date="2024-05-01",
            spectral_range="VNIR",
            file_path=str(valid_file),
            num_bands=4,
            wavelengths_nm=wls,
        ),
        # Duplicate sample_id + conflicting genotype for L1 + duplicate observation
        SampleRecord(
            sample_id="S1",
            label="healthy",
            label_granularity=LabelGranularity.LEAF_LEVEL,
            leaf_id="L1",
            plant_id="P1",
            genotype="G2",  # Inconsistent with S1's G1 for same leaf_id/plant_id
            acquisition_date="2024-05-01",
            spectral_range="VNIR",
            file_path=str(valid_file),
            num_bands=4,
            wavelengths_nm=wls,
        ),
        # Missing file + missing label + missing wavelengths + missing date
        SampleRecord(
            sample_id="S2",
            label=None,
            label_granularity=LabelGranularity.LEAF_LEVEL,
            leaf_id="L2",
            file_path=str(missing_file),
            num_bands=4,
            wavelengths_nm=None,
            acquisition_date=None,
        ),
        # Invalid label + mismatched wavelength count
        SampleRecord(
            sample_id="S3",
            label="unknown_disease",
            label_granularity=LabelGranularity.LEAF_LEVEL,
            leaf_id="L3",
            acquisition_date="2024-05-02",
            num_bands=4,
            wavelengths_nm=np.array([450.0, 550.0]),
        ),
    ]

    ds = LabelledDataset(
        provenance=get_wheat_septoria_provenance(),
        label_schema=create_wheat_septoria_candidate_schema(),
        records=records,
    )
    report = validate_dataset(ds, check_files_on_disk=True)

    assert report.is_valid is False
    assert report.missing_label_count == 1
    assert report.invalid_label_count == 1
    assert report.duplicate_sample_ids == ["S1"]
    assert len(report.duplicate_observations) == 1
    assert report.missing_wavelength_ids == ["S2"]
    assert report.invalid_spectral_dim_ids == ["S3"]
    assert report.unreadable_file_ids == ["S2"]
    assert report.missing_acquisition_date_ids == ["S2"]
    assert len(report.inconsistent_metadata_messages) >= 2
    assert "L1" in " ".join(report.inconsistent_metadata_messages)


def test_dataset_validation_class_imbalance_and_repeated_observations():
    """Verify repeated observations and class imbalance warnings are reported cleanly."""
    ds = _build_repeated_leaf_dataset(n_leaves=10, n_dates=3, imbalance=True)
    report = validate_dataset(ds, check_files_on_disk=False, imbalance_warning_ratio=3.0)

    assert report.is_valid is True
    assert report.unique_biological_groups == 10
    assert len(report.repeated_observation_groups) == 10  # All 10 leaves appear 6 times
    assert report.imbalance_ratio == pytest.approx(4.0)
    codes = {i.code for i in report.issues}
    assert "CLASS_IMBALANCE" in codes
    assert "REPEATED_OBSERVATIONS_PRESENT" in codes


def test_group_stratified_split_prevents_repeated_leaf_leakage_and_preserves_classes():
    """Verify repeated observations of the same leaf never cross train/val/test."""
    ds = _build_repeated_leaf_dataset(n_leaves=20, n_dates=3, imbalance=False)
    split = split_dataset(
        ds,
        SplitConfig(
            strategy=SplitStrategy.GROUP_STRATIFIED,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            require_all_classes_in_all_splits=True,
        ),
    )

    assert split.zero_biological_group_leakage is True
    assert (split.train_groups & split.val_groups) == set()
    assert (split.train_groups & split.test_groups) == set()
    assert (split.val_groups & split.test_groups) == set()
    assert len(split.train_records) + len(split.val_records) + len(split.test_records) == ds.n_samples

    # Both classes present in every partition
    for part in ("train", "val", "test"):
        assert set(split.class_distributions[part].keys()) == {"healthy", "infected"}


def test_spatial_image_temporal_and_genotype_splits():
    """Verify spatial image grouping, temporal splitting, and genotype holdout."""
    ds = _build_repeated_leaf_dataset(n_leaves=12, n_dates=4, imbalance=False)

    # 1. Spatial image group split: patches from the same source_image_id stay together
    sp_split = split_dataset(
        ds,
        SplitConfig(strategy=SplitStrategy.SPATIAL_IMAGE_GROUP, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
    )
    assert sp_split.zero_image_overlap is True

    # 2. Temporal split: strict chronological date separation
    temp_split = split_dataset(
        ds,
        SplitConfig(strategy=SplitStrategy.TEMPORAL, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25),
    )
    tr_dates = {r.acquisition_date for r in temp_split.train_records}
    va_dates = {r.acquisition_date for r in temp_split.val_records}
    te_dates = {r.acquisition_date for r in temp_split.test_records}
    assert (tr_dates & va_dates) == set()
    assert (tr_dates & te_dates) == set()
    assert (va_dates & te_dates) == set()
    assert max(tr_dates) < min(va_dates) < min(te_dates)
    assert temp_split.zero_biological_group_leakage is False
    assert len(temp_split.warnings) > 0

    # 3. Genotype holdout (2 genotypes -> train/test with val_ratio=0)
    geno_split = split_dataset(
        ds,
        SplitConfig(strategy=SplitStrategy.GENOTYPE_HOLDOUT, train_ratio=0.5, val_ratio=0.0, test_ratio=0.5),
    )
    tr_genos = {r.genotype for r in geno_split.train_records}
    te_genos = {r.genotype for r in geno_split.test_records}
    assert (tr_genos & te_genos) == set()
    assert len(geno_split.val_records) == 0


def test_split_errors_when_insufficient_groups_or_genotypes():
    """Verify explicit SplitError when group/class constraints cannot be met."""
    # Only 2 unique leaves -> cannot create a 3-way leaf-grouped split
    ds_small = _build_repeated_leaf_dataset(n_leaves=2, n_dates=3, imbalance=False)
    with pytest.raises(SplitError, match="distinct group"):
        split_dataset(
            ds_small,
            SplitConfig(strategy=SplitStrategy.GROUP_STRATIFIED, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
        )

    # Only 2 genotypes -> cannot create a 3-way genotype holdout
    with pytest.raises(SplitError, match="genotypes"):
        split_dataset(
            ds_small,
            SplitConfig(strategy=SplitStrategy.GENOTYPE_HOLDOUT, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
        )

    # Minority class exists in only 1 biological group -> cannot populate all 3 splits
    wls = np.linspace(400, 900, 10)
    recs = [
        SampleRecord(sample_id=f"H{i}", label="healthy", label_granularity=LabelGranularity.LEAF_LEVEL, leaf_id=f"LH{i}", wavelengths_nm=wls)
        for i in range(5)
    ] + [
        SampleRecord(sample_id="I0", label="infected", label_granularity=LabelGranularity.LEAF_LEVEL, leaf_id="LI0", wavelengths_nm=wls),
        SampleRecord(sample_id="I1", label="infected", label_granularity=LabelGranularity.LEAF_LEVEL, leaf_id="LI0", wavelengths_nm=wls),
    ]
    ds_one_inf_group = LabelledDataset(
        provenance=get_wheat_septoria_provenance(),
        label_schema=create_wheat_septoria_candidate_schema(),
        records=recs,
    )
    with pytest.raises(SplitError, match="insufficient independent groups"):
        split_dataset(
            ds_one_inf_group,
            SplitConfig(
                strategy=SplitStrategy.GROUP_STRATIFIED,
                train_ratio=0.6,
                val_ratio=0.2,
                test_ratio=0.2,
                require_all_classes_in_all_splits=True,
            ),
        )
