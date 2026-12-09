"""
HyperCrop Health Intelligence System
Hyperspectral Crop Health Assessment and Stress Mapping System

TASK 2: Image-Based Hyperspectral Data Input & Standardized Representation
TASK 3: Hyperspectral Data Inspection, Quality Assessment & Preprocessing Pipeline
TASK 4: Spectral Vegetation Indices, Canopy Masking & Pixel Extraction
TASK 5: Advanced Feature Engineering, Quality Diagnostics & Leakage-Free PCA
TASK 6: Agricultural Hyperspectral Dataset Acquisition, Audit & Label Preparation
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import streamlit as st

from src.data.cube import HyperspectralCube
from src.data.image_loader import (
    create_synthetic_cube,
    load_multiband_tiff,
    load_uploaded_band_files,
)
from src.data.validators import (
    ValidationSeverity,
    validate_cube,
)
from src.data.wavelength_parser import parse_wavelength_from_filename
from src.preprocessing import (
    CubeInspectionReport,
    NormalizationMethod,
    PreprocessingConfig,
    PreprocessingPipeline,
    PreprocessingResult,
    QualityReport,
    QualitySeverity,
    RadiometricStatus,
    assess_cube_quality,
    detect_bad_bands,
    inspect_cube,
)
from src.vegetation import (
    BandSelectionResult,
    IndexStatistics,
    IndexStatus,
    VegetationIndexResult,
    VegetationMaskResult,
    build_index_availability_dataframe,
    calculate_gndvi,
    calculate_index_suite,
    calculate_ndre,
    calculate_ndvi,
    calculate_ndwi,
    calculate_pri,
    calculate_savi,
    compute_index_statistics,
    create_vegetation_mask,
    extract_band_by_wavelength,
    extract_vegetation_pixels,
    find_nearest_band,
    refine_mask_morphology,
)
from src.features import (
    FeatureEngineeringConfig,
    FeatureMatrix,
    FeatureQualityReport,
    LeakageFreePCATransformer,
    PCAMode,
    PCAResult,
    build_feature_matrix,
    validate_feature_matrix,
)
from src.datasets import (
    DEFAULT_ESCHIKON_DIR,
    DEFAULT_WHEAT_SEPTORIA_DIR,
    EXPECTED_ESCHIKON_STRUCTURE,
    EXPECTED_WHEAT_SEPTORIA_STRUCTURE,
    REAL_WHEAT_SEPTORIA_DIR,
    CoordinateTransformMode,
    DatasetStatus,
    SplitConfig,
    SplitError,
    SplitStrategy,
    assess_eschikon_public_compatibility,
    assess_wheat_septoria_public_compatibility,
    audit_eschikon_directory,
    audit_wheat_septoria_directory,
    create_swir_transform_config,
    create_vnir_transform_config,
    get_eschikon_provenance,
    get_wheat_septoria_provenance,
    inspect_annotation_csv,
    load_wheat_septoria_dataset_with_report,
    split_dataset,
    validate_dataset,
)
from src.datasets.grapevine import (
    GRAPEVINE_DATASET_DOI,
    GRAPEVINE_POC_SAMPLE_MANIFEST,
    GRAPEVINE_SUPPORTED_INDICES,
    GrapevineRadiometricConfig,
)
from src.datasets.grapevine_dashboard import (
    DEFAULT_GRAPEVINE_POC_DIR,
    build_comparison_overlay_rgb,
    build_conservative_mask_rgb,
    build_inclusive_mask_rgb,
    check_grapevine_dataset_availability,
    compute_grapevine_supported_indices,
    extract_grapevine_spectrum,
    get_grapevine_sample_spec,
    list_grapevine_sample_ids,
    load_grapevine_sample_cube,
    run_grapevine_sample_analysis,
)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="HyperCrop Health Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Styling (Professional Clean Scientific Design)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Metric Card Styling */
    .metric-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.8));
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    .metric-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        font-family: monospace;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #10b981;
        margin-top: 4px;
    }
    /* Status Badges */
    .status-badge-ok {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-badge-warn {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-badge-err {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    .info-callout {
        background-color: rgba(59, 130, 246, 0.08);
        border-left: 4px solid #3b82f6;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 12px 0;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_header():
    """Top navigation and title header."""
    col1, col2 = st.columns([4, 1])
    with col1:
        st.title("🌾 HyperCrop Health Intelligence")
        st.caption(
            "Hyperspectral Crop Health Assessment & Stress Mapping System | "
            "**TASK 2–6: Ingestion, Preprocessing, Masking, Features & Dataset Audit**"
        )
    with col2:
        st.markdown(
            """
            <div style="text-align: right; padding-top: 15px;">
                <span class="status-badge-ok">Pipeline: Steps 1–5 / 6</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.divider()


def render_scientific_notice():
    """Information note on Hyperspectral vs RGB data."""
    with st.expander("ℹ️ Scientific Notice: Domain Standards & Radiometric Integrity", expanded=False):
        st.markdown(
            """
            - **Hyperspectral Imagery (HSI)** acquires tens or hundreds of narrow, contiguous spectral bands (5–10 nm bandwidth) across visible (VIS), red-edge (RE), and near-infrared (NIR) spectrum (400–1000+ nm).
            - **RGB Photography (JPG/PNG)** captures only 3 broad channels with uncalibrated overlapping spectral responses and is **strictly rejected** as hyperspectral data.
            - **Radiometric Calibration vs. Mathematical Normalization**:
              - Normalization (Min-Max, Standardization, L2) rescales numerical values for mathematical consistency.
              - **Normalization does NOT convert digital numbers into physical surface reflectance.**
              - Physical surface reflectance requires calibrated downwelling irradiance sensors or empirical calibration panels.
            """
        )


def render_cube_metrics(cube: HyperspectralCube, title: str = "Hyperspectral Data Cube Specifications"):
    """Render standardized cube metrics."""
    st.subheader(f"📊 {title}")

    cols = st.columns(4)
    with cols[0]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Spatial Dimensions</div>
                <div class="metric-value">{cube.height} × {cube.width}</div>
                <div class="metric-sub">{cube.height * cube.width:,} pixels per band</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Spectral Channels</div>
                <div class="metric-value">{cube.bands} bands</div>
                <div class="metric-sub">Cube convention: (H, W, B)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[2]:
        wl_str = (
            f"{cube.wavelengths[0]:.1f} – {cube.wavelengths[-1]:.1f} {cube.wavelength_unit}"
            if cube.has_wavelengths
            else "Not provided"
        )
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Spectral Range</div>
                <div class="metric-value" style="font-size: 1.25rem;">{wl_str}</div>
                <div class="metric-sub">{'Validated wavelengths' if cube.has_wavelengths else '⚠️ Missing λ metadata'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[3]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Data Type & Range</div>
                <div class="metric-value" style="font-size: 1.2rem;">{cube.dtype}</div>
                <div class="metric-sub">[{cube.min_val:.4f}, {cube.max_val:.4f}]</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    cols2 = st.columns(4)
    with cols2[0]:
        st.metric("Total Data Points", f"{cube.cube.size:,}")
    with cols2[1]:
        st.metric("NaN Values", f"{cube.nan_count:,}", delta="Clean" if cube.nan_count == 0 else f"{cube.nan_count} detected", delta_color="inverse")
    with cols2[2]:
        st.metric("Infinite Values", f"{cube.inf_count:,}", delta="Clean" if cube.inf_count == 0 else f"{cube.inf_count} detected", delta_color="inverse")
    with cols2[3]:
        st.metric("Radiometric Status", getattr(cube, "radiometric_status", "Unknown"))


def render_band_visualizations(cube: HyperspectralCube, prefix: str = "Spectral"):
    """Display First, Middle, and Last band previews as grayscale, plus band selector."""
    st.subheader(f"🖼️ {prefix} Band Previews")

    first_idx = 0
    mid_idx = cube.bands // 2
    last_idx = cube.bands - 1

    selected_indices = [first_idx, mid_idx, last_idx]
    labels = ["First Band", "Middle Band", "Last Band"]

    cols = st.columns(3)
    for col, idx, label in zip(cols, selected_indices, labels):
        with col:
            band_slice = cube.get_band(idx)
            wl_str = f" ({cube.wavelengths[idx]:.1f} {cube.wavelength_unit})" if cube.has_wavelengths else ""
            st.markdown(f"**{label}: Band #{idx + 1}{wl_str}**")

            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(band_slice, cmap="gray", vmin=cube.min_val, vmax=cube.max_val)
            ax.set_title(f"Band {idx + 1}{wl_str}", fontsize=10)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig)
            plt.close(fig)


# =============================================================================
# TASK 3: INSPECTION & QUALITY COMPONENTS
# =============================================================================

def render_quality_diagnostics(cube: HyperspectralCube, inspection: CubeInspectionReport, quality: QualityReport):
    """Display quality summary and issue warnings."""
    st.subheader("🛡️ Data Quality Assessment & Diagnostics")

    if quality.is_analysis_ready and not quality.warnings:
        st.success("✅ Dataset passed all quality benchmarks! Clean and analysis-ready.")
    elif quality.is_analysis_ready and quality.warnings:
        st.warning(f"⚠️ Dataset contains {len(quality.warnings)} quality advisory warning(s):")
        for w in quality.warnings:
            st.markdown(f"- **[{w.code}]**: {w.message}")
    else:
        st.error(f"❌ Dataset contains {len(quality.errors)} critical error(s) requiring preprocessing:")
        for e in quality.errors:
            st.markdown(f"- **[{e.code}]**: {e.message}")

    # Expandable Per-Band Statistics Table
    with st.expander("📋 Detailed Per-Band Statistics Table", expanded=False):
        df = inspection.to_dataframe()
        st.dataframe(df, use_container_width=True)


def render_spectral_plots(orig_cube: HyperspectralCube, proc_cube: Optional[HyperspectralCube] = None):
    """Render spectral signature and quality diagnostic curves."""
    st.subheader("📈 Spectral Signatures & Diagnostic Plots")

    if not orig_cube.has_wavelengths:
        st.info("Spectral plots require center wavelength metadata.")
        return

    orig_wls = orig_cube.wavelengths
    assert orig_wls is not None

    # Compute mean spectrum across all valid pixels
    orig_mean = np.nanmean(orig_cube.cube, axis=(0, 1))

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(orig_wls, orig_mean, marker="o", markersize=4, color="#10b981", label="Original Cube")

        if proc_cube is not None and proc_cube.has_wavelengths:
            proc_wls = proc_cube.wavelengths
            assert proc_wls is not None
            proc_mean = np.nanmean(proc_cube.cube, axis=(0, 1))
            ax.plot(proc_wls, proc_mean, marker="s", markersize=4, color="#3b82f6", linestyle="--", label="Processed Cube")

        ax.set_title("Average Canopy Spectral Signature", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Wavelength ({orig_cube.wavelength_unit})")
        ax.set_ylabel("Mean Pixel Value")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        # Band Quality Plot: Standard Deviation and Noise Score
        inspection = inspect_cube(orig_cube)
        stds = [b.std_val for b in inspection.bands]
        noises = [b.noise_score for b in inspection.bands]

        fig_q, ax_q = plt.subplots(figsize=(6, 4))
        ax_q.plot(orig_wls, stds, color="#f59e0b", marker="^", markersize=4, label="Band Std Dev")
        ax_q.plot(orig_wls, noises, color="#ef4444", marker="x", markersize=4, label="Spatial Noise Score")
        ax_q.set_title("Band Quality & Dispersion Across Spectrum", fontsize=11, fontweight="bold")
        ax_q.set_xlabel(f"Wavelength ({orig_cube.wavelength_unit})")
        ax_q.set_ylabel("Metric Value")
        ax_q.grid(True, linestyle="--", alpha=0.4)
        ax_q.legend()
        st.pyplot(fig_q)
        plt.close(fig_q)

    # Pixel-level Before/After Comparison Explorer if processed cube exists
    if proc_cube is not None and proc_cube.has_wavelengths:
        with st.expander("🔬 Single-Pixel Spectrum Comparison (Before vs. After)", expanded=False):
            cp1, cp2 = st.columns(2)
            with cp1:
                pix_x = st.slider("Select Pixel X Coordinate:", 0, orig_cube.width - 1, orig_cube.width // 2)
            with cp2:
                pix_y = st.slider("Select Pixel Y Coordinate:", 0, orig_cube.height - 1, orig_cube.height // 2)

            fig_p, ax_p = plt.subplots(figsize=(8, 3.5))
            ax_p.plot(orig_wls, orig_cube.cube[pix_y, pix_x, :], color="#94a3b8", label="Original Raw Pixel", alpha=0.7)
            assert proc_cube.wavelengths is not None
            ax_p.plot(proc_cube.wavelengths, proc_cube.cube[pix_y, pix_x, :], color="#10b981", linewidth=2, label="Processed / Smoothed")
            ax_p.set_title(f"Pixel ({pix_x}, {pix_y}) Spectral Curve Comparison", fontsize=11)
            ax_p.set_xlabel(f"Wavelength ({orig_cube.wavelength_unit})")
            ax_p.set_ylabel("Value")
            ax_p.grid(True, linestyle="--", alpha=0.4)
            ax_p.legend()
            st.pyplot(fig_p)
            plt.close(fig_p)


def render_preprocessing_controls(active_cube: HyperspectralCube):
    """Interactive preprocessing controls and pipeline execution."""
    st.subheader("⚙️ Preprocessing Pipeline Configuration")
    st.caption("Configure invalid-value treatment, bad-band exclusion, spectral smoothing, and normalization.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### 1. Data Integrity & Bad Bands")
        c_handle_invalid = st.checkbox("Handle Isolated Invalid Values (NaN/Inf)", value=True)
        c_invalid_strat = st.selectbox(
            "Invalid Values Strategy:",
            ["spectral_interpolate", "spatial_median", "keep"],
            index=0,
            help="Interpolates isolated dropouts along spectral dimension.",
        )

        c_remove_bad = st.checkbox("Enable Bad-Band Removal", value=True)
        c_auto_bad = st.checkbox("Automatic Quality-Based Detection", value=True, help="Flags bands with excessive NaNs, infinities, or zero variance.")
        c_nan_thresh = st.slider("Missing Values Threshold (% NaN):", 5.0, 50.0, 20.0, 5.0)

        c_wl_excl_str = st.text_input(
            "Optional Wavelength Exclusion Windows (nm):",
            placeholder="e.g. 1340-1450, 1800-1950",
            help="Comma-separated ranges: min-max. Useful for water absorption bands when applicable.",
        )

    with col2:
        st.markdown("##### 2. Filtering & Normalization")
        c_smooth = st.checkbox("Apply Savitzky-Golay Spectral Smoothing", value=False, help="1D polynomial smoothing strictly along the spectral axis.")
        
        # Determine valid window length limits
        max_win = active_cube.bands if active_cube.bands % 2 == 1 else active_cube.bands - 1
        max_win = max(3, max_win)
        default_win = min(5, max_win) if min(5, max_win) % 2 == 1 else max(3, min(5, max_win) - 1)
        
        c_win = st.slider("Savitzky-Golay Window Length (odd int):", 3, max_win, default_win, 2)
        c_poly = st.slider("Polynomial Order:", 1, c_win - 1, min(2, c_win - 1), 1)

        c_norm = st.selectbox(
            "Normalization Method:",
            [
                "None (Preserve Raw Numerical Scale)",
                "Min-Max [0, 1] (Global)",
                "Per-Band Min-Max [0, 1]",
                "Per-Band Standardization (Z-score)",
                "Spectral L2 Vector Normalization",
            ],
            index=0,
        )

        c_rad_status = st.selectbox(
            "Declared Radiometric / Calibration Status:",
            ["Unknown", "Raw/Digital Number", "Radiance", "Reflectance"],
            index=0,
            help="Identify sensor calibration stage without fabricating coefficients.",
        )

    # Parse wavelength exclusions
    parsed_exclusions: List[Tuple[float, float]] = []
    if c_wl_excl_str.strip():
        for chunk in c_wl_excl_str.split(","):
            chunk = chunk.strip()
            if "-" in chunk:
                parts = chunk.split("-")
                try:
                    p1, p2 = float(parts[0]), float(parts[1])
                    parsed_exclusions.append((min(p1, p2), max(p1, p2)))
                except ValueError:
                    st.error(f"Could not parse exclusion window: '{chunk}'")

    # Map normalization
    norm_mapping = {
        "None (Preserve Raw Numerical Scale)": NormalizationMethod.NONE,
        "Min-Max [0, 1] (Global)": NormalizationMethod.MIN_MAX,
        "Per-Band Min-Max [0, 1]": NormalizationMethod.PER_BAND_MIN_MAX,
        "Per-Band Standardization (Z-score)": NormalizationMethod.STANDARDIZATION,
        "Spectral L2 Vector Normalization": NormalizationMethod.L2_VECTOR,
    }

    if st.button("🚀 Run Preprocessing Pipeline", type="primary"):
        config = PreprocessingConfig(
            handle_invalid=c_handle_invalid,
            invalid_strategy=c_invalid_strat,
            remove_bad_bands=c_remove_bad,
            detect_bad_bands_auto=c_auto_bad,
            nan_threshold_pct=c_nan_thresh,
            user_wavelength_exclusions=parsed_exclusions,
            apply_smoothing=c_smooth,
            smoothing_window=c_win,
            smoothing_polyorder=c_poly,
            normalization_method=norm_mapping[c_norm],
            radiometric_status=RadiometricStatus(c_rad_status),
        )

        pipeline = PreprocessingPipeline(config)
        with st.spinner("Executing reproducible preprocessing pipeline..."):
            result = pipeline.run(active_cube)
            st.session_state["preprocessing_result"] = result
            st.session_state["processed_cube"] = result.processed_cube
            st.success("Preprocessing successfully completed!")


def render_preprocessing_results(result: PreprocessingResult):
    """Display before/after comparative summary and provenance."""
    st.subheader("✨ Preprocessing Pipeline Results")

    orig_cube = result.original_cube
    proc_cube = result.processed_cube

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Retained Spectral Bands", f"{proc_cube.bands} / {orig_cube.bands}", delta=f"-{len(result.bad_bands_removed)} removed" if result.bad_bands_removed else "None removed")
    with c2:
        st.metric("Final NaN Values", f"{proc_cube.nan_count:,}", delta=f"-{orig_cube.nan_count - proc_cube.nan_count} resolved" if orig_cube.nan_count > proc_cube.nan_count else "Clean")
    with c3:
        st.metric("Processed Min/Max", f"[{proc_cube.min_val:.3f}, {proc_cube.max_val:.3f}]")
    with c4:
        st.metric("Radiometric Status", getattr(proc_cube, "radiometric_status", "Unknown"))

    if result.bad_bands_removed:
        st.markdown(
            f"**Excluded Bad Bands ({len(result.bad_bands_removed)}):** "
            f"Band Indices: `{result.bad_bands_removed}`, "
            f"Wavelengths: `{', '.join(f'{w:.1f}nm' for w in result.wavelengths_removed)}`"
        )

    with st.expander("📜 Preprocessing Operations & Provenance Record", expanded=False):
        st.json(result.summary())


# =============================================================================
# TASK 4: VEGETATION INDICES & CANOPY MASKING
# =============================================================================

def render_vegetation_analysis(cube: HyperspectralCube, orig_cube: Optional[HyperspectralCube] = None):
    """Render Section 3: Spectral Vegetation Indices, NDVI Canopy Masking, and Refinement."""
    st.header("🌿 3. Vegetation Analysis & Canopy Masking (TASK 4)")
    st.caption(
        "End-to-End Pipeline: Wavelength-Aware Band Selection → Spectral Indices → "
        "NDVI-Based Canopy Masking → Morphological Cleaning → Vegetation Spectral Extraction"
    )

    # Scientific Principles Callout
    st.markdown(
        """
        <div class="info-callout">
            <strong>⚠️ Scientific Integrity Principles:</strong><br>
            • <strong>Distinction Between Canopy Presence and Health:</strong> The NDVI vegetation mask separates photosynthetic plant canopies from background soil, litter, and shadow. A pixel with NDVI &ge; threshold is <em>not</em> classified as "healthy". Crop health assessment and stress diagnostics will be performed using multi-spectral feature vectors and machine learning in subsequent milestones.<br>
            • <strong>Wavelength-Aware Band Matching:</strong> Target bands are selected by evaluating actual sensor center wavelengths within a strict tolerance limit. Hardcoded band indices are strictly prohibited.<br>
            • <strong>PRI Narrowband Distinction:</strong> PRI requires two distinct spectral bands near 531 nm and 570 nm. If both target wavelengths resolve to the same sensor band, PRI is marked UNAVAILABLE regardless of tolerance.<br>
            • <strong>SWIR Integrity:</strong> NDWI requires actual Short-Wave Infrared (~1240 nm). If SWIR bands are not present in the sensor, NDWI is reported as UNAVAILABLE rather than substituting inappropriate visible/NIR bands.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not cube.has_wavelengths or cube.wavelengths is None:
        st.error("❌ The active cube does not contain wavelength metadata. Spectral vegetation indices require calibrated center wavelengths.")
        return

    # -------------------------------------------------------------------------
    # 3.1 Spectral Indices Configuration & Availability
    # -------------------------------------------------------------------------
    st.subheader("📐 Spectral Vegetation Indices Framework")

    c_cfg1, c_cfg2 = st.columns(2)
    with c_cfg1:
        tolerance_nm = st.slider(
            "Wavelength Matching Tolerance (± nm):",
            min_value=5.0,
            max_value=50.0,
            value=20.0,
            step=1.0,
            help="Maximum acceptable difference between requested scientific target wavelength and actual sensor wavelength.",
            key="veg_tolerance_slider",
        )
    with c_cfg2:
        savi_L = st.slider(
            "SAVI Soil Adjustment Factor (L):",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Correction factor for soil background reflectance (L=0.5 standard for intermediate canopy cover).",
            key="veg_savi_l_slider",
        )

    # Evaluate all index calculators
    all_index_results = calculate_index_suite(
        cube,
        tolerance_nm=tolerance_nm,
        savi_L=savi_L,
    )

    # Availability Table
    avail_df = build_index_availability_dataframe(all_index_results)
    st.markdown("##### Index Availability Table")
    st.dataframe(avail_df, use_container_width=True)

    available_keys = [k for k, v in all_index_results.items() if v.is_available]
    unavailable_keys = [k for k, v in all_index_results.items() if not v.is_available]

    if unavailable_keys:
        reasons_lines = "\n".join(
            [f"- **{k}**: {all_index_results[k].unavailability_reason}" for k in unavailable_keys]
        )
        st.info(f"ℹ️ **Unavailable indices in current cube:**\n{reasons_lines}")

    selected_indices = st.multiselect(
        "Select available indices to calculate and visualize:",
        options=available_keys,
        default=available_keys,
        key="veg_selected_indices",
    )

    # -------------------------------------------------------------------------
    # 3.2 NDVI Canopy Masking & Spatial Refinement
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🎭 NDVI Canopy Masking & Spatial Refinement")
    st.caption("Segments green crop canopies from soil, dry residues, and shadows using configurable NDVI thresholding and spatial morphology.")

    col_mask1, col_mask2 = st.columns(2)
    with col_mask1:
        st.markdown("##### 1. Canopy Separation Threshold")
        ndvi_thresh = st.slider(
            "NDVI Vegetation Threshold:",
            min_value=0.0,
            max_value=0.8,
            value=0.35,
            step=0.02,
            help="Heuristic threshold separating green canopy from background. Note: Does NOT define crop health status.",
            key="veg_ndvi_thresh_slider",
        )
        st.caption(f"Pixels with NDVI &ge; {ndvi_thresh:.2f} are classified as vegetation canopy. Underlying cube remains completely unmodified.")

    with col_mask2:
        st.markdown("##### 2. Spatial Morphological Refinement")
        apply_cleanup = st.checkbox(
            "Enable Morphological Refinement (scikit-image)",
            value=True,
            key="veg_apply_cleanup",
        )
        if apply_cleanup:
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                opt_opening = st.checkbox("Binary Opening (Speckle noise removal)", value=True, key="veg_opt_opening")
                opt_open_rad = st.slider("Opening Radius (px):", 1, 4, 1, key="veg_opt_open_rad")
            with col_m2:
                opt_closing = st.checkbox("Binary Closing (Fill interior canopy holes)", value=True, key="veg_opt_closing")
                opt_close_rad = st.slider("Closing Radius (px):", 1, 4, 1, key="veg_opt_close_rad")
            opt_min_size = st.slider(
                "Minimum Connected Component Size (px):",
                1,
                50,
                10,
                help="Eliminates spurious isolated pixels smaller than this area.",
                key="veg_opt_min_size",
            )
        else:
            opt_opening, opt_open_rad = False, 1
            opt_closing, opt_close_rad = False, 1
            opt_min_size = 0

    # Retrieve NDVI calculation
    ndvi_result = all_index_results.get("NDVI")
    if ndvi_result is None or not ndvi_result.is_available:
        st.error("❌ NDVI cannot be calculated with current wavelength parameters. Vegetation mask requires valid Red and NIR bands.")
        return

    # Generate vegetation mask
    mask_result = create_vegetation_mask(
        cube,
        ndvi_map=ndvi_result.index_map,
        ndvi_result=ndvi_result,
        threshold=ndvi_thresh,
        apply_cleanup=apply_cleanup,
        apply_opening=opt_opening,
        opening_radius=opt_open_rad,
        apply_closing=opt_closing,
        closing_radius=opt_close_rad,
        min_component_size=opt_min_size,
    )

    # Extract vegetation pixels & coordinates
    veg_spectra, veg_coords = extract_vegetation_pixels(cube, mask_result.active_mask)

    # Cache in session state
    st.session_state["vegetation_mask_result"] = mask_result
    st.session_state["vegetation_spectra"] = veg_spectra
    st.session_state["vegetation_coords"] = veg_coords
    st.session_state["all_index_results"] = all_index_results

    # -------------------------------------------------------------------------
    # 3.3 Canopy Metrics & Statistics
    # -------------------------------------------------------------------------
    st.markdown("##### Canopy Masking Summary Metrics")
    mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
    with mcol1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Vegetation Pixels</div>
                <div class="metric-value">{mask_result.vegetation_pixel_count:,}</div>
                <div class="metric-sub">of {mask_result.total_pixels:,} total</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mcol2:
        non_veg_count = mask_result.total_pixels - mask_result.vegetation_pixel_count
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Non-Veg / Background</div>
                <div class="metric-value">{non_veg_count:,}</div>
                <div class="metric-sub">soil, path, shadows</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mcol3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Canopy Coverage</div>
                <div class="metric-value">{mask_result.vegetation_percentage:.1f}%</div>
                <div class="metric-sub">spatial density</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mcol4:
        ndvi_veg_stats = ndvi_result.statistics(mask=mask_result.active_mask)
        mean_v = f"{ndvi_veg_stats.mean_val:.3f}" if ndvi_veg_stats else "N/A"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Mean Canopy NDVI</div>
                <div class="metric-value">{mean_v}</div>
                <div class="metric-sub">over vegetation mask</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mcol5:
        med_v = f"{ndvi_veg_stats.median_val:.3f}" if ndvi_veg_stats else "N/A"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Median Canopy NDVI</div>
                <div class="metric-value">{med_v}</div>
                <div class="metric-sub">over vegetation mask</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if mask_result.cleanup_applied:
        raw_pct = mask_result.raw_vegetation_percentage
        clean_pct = mask_result.cleaned_vegetation_percentage
        st.caption(
            f"🧹 **Morphological Refinement Output**: Raw thresholding detected {mask_result.raw_vegetation_pixels:,} pixels "
            f"({raw_pct:.1f}%). After morphological opening, closing, and small-object removal: {mask_result.cleaned_vegetation_pixels:,} pixels "
            f"({clean_pct:.1f}%)."
        )

    # Detailed Index Statistics Table
    with st.expander("📊 Detailed Vegetation Index Statistics (Valid vs. Canopy Pixels)", expanded=False):
        stats_rows = []
        for idx_name in selected_indices:
            res = all_index_results[idx_name]
            if not res.is_available or res.index_map is None:
                continue
            all_s = res.global_statistics
            veg_s = res.statistics(mask=mask_result.active_mask)
            if all_s is not None:
                stats_rows.append({
                    "Index": idx_name,
                    "Domain": "All Valid Image Pixels",
                    "Pixel Count": all_s.valid_pixel_count,
                    "Min": f"{all_s.min_val:.3f}",
                    "Max": f"{all_s.max_val:.3f}",
                    "Mean": f"{all_s.mean_val:.3f}",
                    "Median": f"{all_s.median_val:.3f}",
                    "Std Dev": f"{all_s.std_val:.3f}",
                    "5th %": f"{all_s.p05_val:.3f}",
                    "25th %": f"{all_s.p25_val:.3f}",
                    "75th %": f"{all_s.p75_val:.3f}",
                    "95th %": f"{all_s.p95_val:.3f}",
                })
            if veg_s is not None:
                stats_rows.append({
                    "Index": idx_name,
                    "Domain": "🌿 Vegetation Canopy Only",
                    "Pixel Count": veg_s.valid_pixel_count,
                    "Min": f"{veg_s.min_val:.3f}",
                    "Max": f"{veg_s.max_val:.3f}",
                    "Mean": f"{veg_s.mean_val:.3f}",
                    "Median": f"{veg_s.median_val:.3f}",
                    "Std Dev": f"{veg_s.std_val:.3f}",
                    "5th %": f"{veg_s.p05_val:.3f}",
                    "25th %": f"{veg_s.p25_val:.3f}",
                    "75th %": f"{veg_s.p75_val:.3f}",
                    "95th %": f"{veg_s.p95_val:.3f}",
                })
        if stats_rows:
            st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

    # -------------------------------------------------------------------------
    # 3.4 Spatial Visualizations
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🖼️ Spatial Visualizations & Inspection")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🎭 Canopy Mask & Overlay",
        "🗺️ Spectral Index Maps",
        "📈 Canopy vs Non-Canopy Signatures",
        "💾 Extracted Vegetation Data (ML Input)",
    ])

    with tab1:
        st.markdown("##### Vegetation Canopy Segmentation & Spatial Verification")
        st.caption("Inspect whether crop canopy is properly preserved and soil, paths, and shadows are excluded.")

        # Determine representative band (prefer ~665nm RED or first NIR ~800nm)
        rep_idx = 0
        if cube.has_wavelengths and cube.wavelengths is not None:
            red_sel = find_nearest_band(cube, 665.0, tolerance_nm=50.0)
            if red_sel.is_available and red_sel.band_index is not None:
                rep_idx = red_sel.band_index
            else:
                rep_idx = min(len(cube.wavelengths) - 1, cube.bands // 2)

        rep_slice = cube.get_band(rep_idx)
        rep_wl = cube.wavelengths[rep_idx] if cube.has_wavelengths and cube.wavelengths is not None else None
        rep_label = f"Band {rep_idx + 1} ({rep_wl:.1f} nm)" if rep_wl is not None else f"Band {rep_idx + 1}"

        # Normalize representative band for background visualization
        valid_vals = rep_slice[np.isfinite(rep_slice)]
        if valid_vals.size > 0:
            vmin, vmax = np.percentile(valid_vals, 2), np.percentile(valid_vals, 98)
            norm_bg = np.clip((rep_slice - vmin) / (vmax - vmin) if vmax > vmin else 0.0, 0.0, 1.0)
        else:
            norm_bg = np.zeros_like(rep_slice)

        # 3 columns for primary maps
        r1_c1, r1_c2, r1_c3 = st.columns(3)
        with r1_c1:
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(rep_slice, cmap="gray")
            ax.set_title(f"A. Representative Band\n{rep_label}", fontsize=10, fontweight="bold")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig)
            plt.close(fig)

        with r1_c2:
            fig, ax = plt.subplots(figsize=(4, 4))
            cmap_ndvi = plt.get_cmap("YlGn").copy()
            cmap_ndvi.set_bad(color="#475569")
            im = ax.imshow(ndvi_result.index_map, cmap=cmap_ndvi, vmin=-0.2, vmax=1.0)
            ax.set_title("B. Continuous NDVI Map\n(Soil < 0.2, Canopy > 0.4)", fontsize=10, fontweight="bold")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig)
            plt.close(fig)

        with r1_c3:
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(mask_result.raw_mask, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"C. Raw Vegetation Mask\n(Threshold ≥ {ndvi_thresh:.2f})", fontsize=10, fontweight="bold")
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)

        r2_c1, r2_c2 = st.columns(2)
        with r2_c1:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(mask_result.cleaned_mask, cmap="gray", vmin=0, vmax=1)
            cl_title = "D. Refined Cleaned Mask" if mask_result.cleanup_applied else "D. Mask (No Refinement Applied)"
            ax.set_title(f"{cl_title}\n(Opening + Closing + Small-Object Removal)", fontsize=10, fontweight="bold")
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)

        with r2_c2:
            # Composite Overlay: Grayscale background + bright translucent green canopy
            fig, ax = plt.subplots(figsize=(5, 4))
            bg_rgb = np.dstack([norm_bg, norm_bg, norm_bg])
            ax.imshow(bg_rgb)

            # Overlay mask in green
            active_mask = mask_result.active_mask
            overlay_rgba = np.zeros((*active_mask.shape, 4), dtype=np.float32)
            # Bright emerald green [R, G, B, Alpha]
            overlay_rgba[active_mask] = [0.1, 0.9, 0.2, 0.55]
            ax.imshow(overlay_rgba)
            ax.set_title("E. High-Contrast Canopy Overlay\n(Green = Retained Canopy, Gray = Excluded Soil)", fontsize=10, fontweight="bold")
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)

    with tab2:
        st.markdown("##### 2D Spatial Maps of Computed Vegetation Indices")
        st.caption("Displays continuous numerical values. Note: These are scientific index values, NOT health classes.")

        # Non-health color palettes for raw indices
        index_cmaps = {
            "NDVI": "viridis",
            "NDRE": "plasma",
            "GNDVI": "cividis",
            "SAVI": "magma",
            "PRI": "coolwarm",
            "NDWI": "Blues",
        }

        # Grid layout for selected indices
        num_selected = len(selected_indices)
        if num_selected == 0:
            st.info("No indices selected. Please select at least one available index above.")
        else:
            cols = st.columns(2)
            for idx_i, idx_name in enumerate(selected_indices):
                res = all_index_results[idx_name]
                if not res.is_available or res.index_map is None:
                    continue

                col_target = cols[idx_i % 2]
                with col_target:
                    fig, ax = plt.subplots(figsize=(5.5, 4.5))
                    chosen_cmap = plt.get_cmap(index_cmaps.get(idx_name, "viridis")).copy()
                    chosen_cmap.set_bad(color="#64748b")

                    # Robust display limits
                    stats = res.global_statistics
                    if stats is not None:
                        vmin = max(-1.0, stats.p05_val)
                        vmax = min(1.0, stats.p95_val)
                        if vmax <= vmin:
                            vmin, vmax = -0.1, 1.0
                    else:
                        vmin, vmax = -1.0, 1.0

                    im = ax.imshow(res.index_map, cmap=chosen_cmap, vmin=vmin, vmax=vmax)

                    # Selected wavelength subtitle
                    wl_sub = ", ".join([f"{r}: {s.selected_wavelength:.1f}nm" for r, s in res.band_selections.items() if s.selected_wavelength is not None])
                    ax.set_title(f"{idx_name}: {res.formula}\nBands: {wl_sub}", fontsize=10, fontweight="bold")
                    ax.set_xlabel("Pixel Column (X)")
                    ax.set_ylabel("Pixel Row (Y)")
                    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label(f"{idx_name} Value", fontsize=8)
                    st.pyplot(fig)
                    plt.close(fig)

    with tab3:
        st.markdown("##### Spectral Signatures: Retained Canopy vs. Excluded Background")
        st.caption("Validates canopy extraction: true vegetation exhibits the green reflectance peak, chlorophyll absorption trough, and steep red-edge / NIR plateau.")

        if cube.has_wavelengths and cube.wavelengths is not None:
            wls = cube.wavelengths
            active_m = mask_result.active_mask
            non_veg_m = (~active_m) & np.all(np.isfinite(cube.cube), axis=-1)

            fig, ax = plt.subplots(figsize=(8, 4.5))

            if veg_spectra.shape[0] > 0:
                mean_veg = np.nanmean(veg_spectra, axis=0)
                std_veg = np.nanstd(veg_spectra, axis=0)
                ax.plot(wls, mean_veg, color="#10b981", linewidth=2.5, marker="o", label=f"Vegetation Canopy (N={veg_spectra.shape[0]:,})")
                ax.fill_between(wls, mean_veg - std_veg, mean_veg + std_veg, color="#10b981", alpha=0.2, label="Canopy ±1 Std Dev")

            non_veg_spectra, _ = extract_vegetation_pixels(cube, non_veg_m)
            if non_veg_spectra.shape[0] > 0:
                mean_non = np.nanmean(non_veg_spectra, axis=0)
                std_non = np.nanstd(non_veg_spectra, axis=0)
                ax.plot(wls, mean_non, color="#94a3b8", linewidth=2.0, linestyle="--", marker="s", label=f"Non-Vegetation / Soil (N={non_veg_spectra.shape[0]:,})")
                ax.fill_between(wls, mean_non - std_non, mean_non + std_non, color="#94a3b8", alpha=0.15, label="Non-Veg ±1 Std Dev")

            ax.set_title("Canopy vs Background Mean Spectral Signatures", fontsize=11, fontweight="bold")
            ax.set_xlabel(f"Wavelength ({cube.wavelength_unit})")
            ax.set_ylabel("Reflectance / Pixel Value")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Wavelength metadata is required to plot spectral profiles.")

    with tab4:
        st.markdown("##### Extracted Vegetation Spectral Vectors & Spatial Coordinates (TASK 5 Input)")
        st.caption("The extracted spectral array and 2D spatial coordinate mapping strictly preserve spatial registration for future machine learning.")

        ecol1, ecol2 = st.columns(2)
        with ecol1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Vegetation Spectra Array Shape</div>
                    <div class="metric-value">{veg_spectra.shape[0]:,} × {veg_spectra.shape[1]}</div>
                    <div class="metric-sub">(N_vegetation_pixels, bands)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ecol2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Spatial Coordinates Array Shape</div>
                    <div class="metric-value">{veg_coords.shape[0]:,} × {veg_coords.shape[1]}</div>
                    <div class="metric-sub">(N_vegetation_pixels, 2) [row, col]</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if veg_spectra.shape[0] > 0:
            preview_n = min(10, veg_spectra.shape[0])
            preview_dict: Dict[str, Any] = {
                "Row (Y)": veg_coords[:preview_n, 0],
                "Col (X)": veg_coords[:preview_n, 1],
            }
            if cube.has_wavelengths and cube.wavelengths is not None:
                for b_i in range(min(8, cube.bands)):
                    preview_dict[f"{cube.wavelengths[b_i]:.1f}nm"] = np.round(veg_spectra[:preview_n, b_i], 4)
            else:
                for b_i in range(min(8, cube.bands)):
                    preview_dict[f"Band_{b_i+1}"] = np.round(veg_spectra[:preview_n, b_i], 4)

            preview_df = pd.DataFrame(preview_dict)
            st.markdown("##### First 10 Extracted Vegetation Pixels Preview")
            st.dataframe(preview_df, use_container_width=True)

            csv_buf = io.StringIO()
            preview_df.to_csv(csv_buf, index=False)
            st.download_button(
                label="📥 Download Sample Extracted Vegetation CSV",
                data=csv_buf.getvalue(),
                file_name="hypercrop_extracted_vegetation_sample.csv",
                mime="text/csv",
                key="veg_download_csv_btn",
            )
            st.success("✅ Vegetation spectral vectors and coordinate matrix successfully extracted and cached for TASK 5 Feature Engineering.")


# =============================================================================
# TASK 5: ADVANCED FEATURE ENGINEERING
# =============================================================================

def render_feature_engineering(
    cube: HyperspectralCube,
    mask_result: VegetationMaskResult,
    veg_spectra: np.ndarray,
    veg_coords: np.ndarray,
    index_results: Dict[str, VegetationIndexResult],
    preprocessing_result: Optional[PreprocessingResult] = None,
):
    """Render Section 4: Advanced Feature Engineering, Quality Report, and Leakage-Free PCA."""
    st.header("🧬 4. Feature Engineering (TASK 5)")
    st.caption(
        "Structured Tabular Feature Generation for Traditional ML (Random Forest / SVM) "
        "with Preserved Hyperspectral Cube & Coordinates for HybridSN Deep Learning"
    )

    st.markdown(
        """
        <div class="info-callout">
            <strong>⚠️ Scientific & Architectural Guardrails:</strong><br>
            • <strong>No Coordinate Leakage:</strong> Spatial pixel coordinates <code>[row, col]</code> are strictly preserved for downstream spatial mapping, and are excluded from the predictive feature matrix <code>X</code> by default.<br>
            • <strong>Non-Uniform Wavelength Derivatives:</strong> Spectral derivatives and red-edge descriptors divide by actual calibrated wavelength intervals (<code>Δλ</code>) and never assume uniform band spacing.<br>
            • <strong>Deep-Learning Compatibility:</strong> The original preprocessed hyperspectral cube, calibrated wavelengths, 2D vegetation mask, and spatial coordinates remain intact for future 3D/2D spatial-spectral patch extraction in <strong>HybridSN</strong>.<br>
            • <strong>No Ground-Truth Health Claims:</strong> Engineered features describe spectral physics and do not independently classify crop disease or stress without validated labels.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if veg_spectra.shape[0] == 0:
        st.warning("⚠️ Zero vegetation pixels were extracted with the current NDVI threshold. Adjust the canopy threshold in Section 3 to generate features.")
        return

    # -------------------------------------------------------------------------
    # 4.1 Feature Extraction Configuration
    # -------------------------------------------------------------------------
    st.subheader("⚙️ Feature Extraction Configuration")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        inc_summary = st.checkbox("Spectral Summary Statistics", value=True, key="fe_inc_summary")
        inc_d1 = st.checkbox("Spectral First Derivative (dR/dλ)", value=True, key="fe_inc_d1")
    with fc2:
        inc_d2 = st.checkbox("Spectral Second Derivative (d²R/dλ²)", value=False, key="fe_inc_d2")
        inc_re_slope = st.checkbox("Red-Edge Slope", value=True, key="fe_inc_re_slope")
    with fc3:
        inc_reip = st.checkbox("Red-Edge Inflection Position (REIP)", value=True, key="fe_inc_reip")
        inc_indices = st.checkbox("Valid Vegetation Indices (from Task 4)", value=True, key="fe_inc_indices")

    corr_threshold = st.slider(
        "High-Correlation Reporting Threshold (|r| ≥):",
        min_value=0.70,
        max_value=0.99,
        value=0.95,
        step=0.01,
        help="Flags highly correlated feature pairs for inspection without deleting them automatically.",
        key="fe_corr_thresh_slider",
    )

    provenance = preprocessing_result.summary() if preprocessing_result is not None else {
        "input_stage": "raw_cube",
        "radiometric_status": cube.radiometric_status,
    }
    fe_config = FeatureEngineeringConfig(
        include_summary_stats=inc_summary,
        include_first_derivative=inc_d1,
        include_second_derivative=inc_d2,
        include_red_edge_slope=inc_re_slope,
        include_reip=inc_reip,
        include_indices=inc_indices,
    )

    raw_feature_matrix = build_feature_matrix(
        cube=cube,
        vegetation_spectra=veg_spectra,
        vegetation_coords=veg_coords,
        vegetation_mask=mask_result.active_mask,
        index_results=index_results,
        preprocessing_provenance=provenance,
        config=fe_config,
    )

    # Clear warnings for unavailable features (insufficient wavelengths / resolution)
    if raw_feature_matrix.unavailable_features:
        unavail_lines = "\n".join(
            [f"- **{u.name}** ({u.category}): {u.unavailability_reason}" for u in raw_feature_matrix.unavailable_features]
        )
        st.warning(
            f"⚠️ **Unavailable Features due to Insufficient Wavelengths / Spectral Resolution:**\n{unavail_lines}"
        )

    if raw_feature_matrix.n_features == 0:
        st.warning("⚠️ No available features were generated with the current configuration.")
        return

    # Explicit Feature Selection (do not auto-remove correlated features)
    selected_feature_names = st.multiselect(
        "Explicit Feature Selection (all valid generated features retained by default; correlated features are NOT auto-removed):",
        options=raw_feature_matrix.feature_names,
        default=raw_feature_matrix.feature_names,
        key="fe_explicit_feature_select",
    )

    if not selected_feature_names:
        st.warning("⚠️ Select at least one feature to inspect quality, correlations, and PCA.")
        return

    active_feature_matrix = raw_feature_matrix.select_features(selected_feature_names)
    quality_report = validate_feature_matrix(
        active_feature_matrix,
        correlation_threshold=corr_threshold,
    )

    st.session_state["feature_matrix"] = active_feature_matrix
    st.session_state["feature_quality_report"] = quality_report

    # -------------------------------------------------------------------------
    # 4.2 Summary Metrics
    # -------------------------------------------------------------------------
    st.markdown("##### Feature Engineering Summary")
    fcol1, fcol2, fcol3, fcol4 = st.columns(4)
    with fcol1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Vegetation Pixels</div>
                <div class="metric-value">{active_feature_matrix.n_samples:,}</div>
                <div class="metric-sub">Rows in feature matrix</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with fcol2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Generated Features</div>
                <div class="metric-value">{active_feature_matrix.n_features}</div>
                <div class="metric-sub">Coordinates excluded from X</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with fcol3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Unavailable Features</div>
                <div class="metric-value">{len(active_feature_matrix.unavailable_features)}</div>
                <div class="metric-sub">Flagged transparently</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with fcol4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Preserved Cube (HybridSN)</div>
                <div class="metric-value">{cube.height}×{cube.width}×{cube.bands}</div>
                <div class="metric-sub">Mask &amp; coords intact</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # 4.3 Tabs: Feature Table, Quality & Correlation, PCA, DL Readiness
    # -------------------------------------------------------------------------
    fe_tab1, fe_tab2, fe_tab3, fe_tab4 = st.tabs(
        [
            "📋 Feature Table & Metadata",
            "🩺 Quality & Correlation Heatmap",
            "📉 PCA & Dimensionality Reduction",
            "🧠 HybridSN & ML Provenance",
        ]
    )

    with fe_tab1:
        st.markdown("##### Engineered Feature Matrix Preview (First 20 Vegetation Pixels)")
        st.caption("Reference `row` and `col` columns identify each source pixel; they are excluded from predictive feature array `X`.")
        preview_df = active_feature_matrix.to_dataframe(include_coordinates=True).head(20)
        st.dataframe(preview_df, use_container_width=True)

        full_csv_df = active_feature_matrix.to_dataframe(include_coordinates=True)
        fe_csv_buf = io.StringIO()
        full_csv_df.to_csv(fe_csv_buf, index=False)
        st.download_button(
            label="📥 Download Engineered Features CSV (with Pixel Coordinates)",
            data=fe_csv_buf.getvalue(),
            file_name="hypercrop_engineered_features.csv",
            mime="text/csv",
            key="fe_download_csv_btn",
        )

        st.markdown("##### Feature Provenance & Metadata")
        meta_df = active_feature_matrix.metadata_dataframe(include_unavailable=True)
        st.dataframe(meta_df, use_container_width=True)

    with fe_tab2:
        st.markdown("##### Feature Quality Diagnostics")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Total NaN Values", f"{quality_report.total_nan_count:,}")
        q2.metric("Total Inf Values", f"{quality_report.total_inf_count:,}")
        q3.metric("Constant / Zero-Var Features", f"{len(quality_report.constant_features)}")
        q4.metric("Duplicate Feature Pairs", f"{len(quality_report.duplicate_pairs)}")

        if quality_report.has_invalid_values:
            st.warning(
                f"⚠️ Invalid values detected — NaN features: {quality_report.features_with_nan or 'None'}; "
                f"Inf features: {quality_report.features_with_inf or 'None'}."
            )
        if quality_report.constant_features:
            st.warning(f"⚠️ Constant / zero-variance features: {', '.join(quality_report.constant_features)}")
        if quality_report.duplicate_pairs:
            dup_txt = ", ".join(f"{d.feature_a} == {d.feature_b}" for d in quality_report.duplicate_pairs)
            st.warning(f"⚠️ Duplicate feature pairs detected: {dup_txt}")

        st.markdown("##### Per-Feature Quality Table")
        st.dataframe(quality_report.stats_dataframe(), use_container_width=True)

        st.markdown(f"##### Highly Correlated Feature Pairs (|r| ≥ {corr_threshold:.2f})")
        corr_pairs_df = quality_report.correlation_pairs_dataframe()
        if corr_pairs_df.empty:
            st.success(f"✅ No feature pairs exceed |r| ≥ {corr_threshold:.2f}.")
        else:
            st.info(
                f"ℹ️ Found {len(corr_pairs_df)} correlated pair(s). Features are retained unless explicitly deselected above."
            )
            st.dataframe(corr_pairs_df, use_container_width=True)

        st.markdown("##### Feature Correlation Heatmap")
        corr_df = quality_report.correlation_matrix
        if not corr_df.empty and active_feature_matrix.n_features >= 2:
            fig_h = max(5.0, min(11.0, 0.42 * active_feature_matrix.n_features))
            fig, ax = plt.subplots(figsize=(fig_h + 1.5, fig_h))
            corr_arr = corr_df.to_numpy(dtype=np.float64)
            cmap = plt.get_cmap("coolwarm").copy()
            cmap.set_bad(color="#64748b")
            im = ax.imshow(corr_arr, cmap=cmap, vmin=-1.0, vmax=1.0)
            ax.set_xticks(range(len(corr_df.columns)))
            ax.set_yticks(range(len(corr_df.index)))
            ax.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(corr_df.index, fontsize=8)
            ax.set_title("Engineered Feature Pearson Correlation Matrix", fontsize=11, fontweight="bold")
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Pearson r", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("At least 2 features and 2 pixels are required to render a correlation heatmap.")

    with fe_tab3:
        st.markdown("##### PCA Dimensionality Reduction (Leakage-Free Transformer)")
        st.info(
            "🔬 **Exploratory Visualization vs. Model Evaluation**: Unlabeled PCA plots below are strictly "
            "**exploratory** and do **not** represent genuine supervised evaluation. In downstream modeling, "
            "imputation, scaling, and PCA must be fitted strictly on the training partition (`fit(X_train)`) and "
            "applied unchanged to validation/test splits (`transform(X_test)`). **Task 6** will establish "
            "group-aware and spatially separated train/validation/test partitions before model evaluation."
        )

        pca_c1, pca_c2, pca_c3 = st.columns(3)
        with pca_c1:
            pca_mode_label = st.selectbox(
                "PCA Configuration:",
                options=[
                    "Variance-retention target (e.g. 95%)",
                    "User-selected number of components",
                    "No PCA (keep raw engineered features only)",
                ],
                index=0,
                key="fe_pca_mode_select",
            )

        max_pcs = min(active_feature_matrix.n_samples, active_feature_matrix.n_features)
        with pca_c2:
            if "User-selected" in pca_mode_label:
                pca_mode = PCAMode.N_COMPONENTS
                if max_pcs <= 1:
                    n_comp_val = 1
                    st.caption("Only 1 principal component is possible with current feature/sample count.")
                else:
                    n_comp_val = st.slider(
                        "Number of Principal Components:",
                        min_value=1,
                        max_value=max_pcs,
                        value=min(3, max_pcs),
                        key="fe_pca_n_comp_slider",
                    )
                var_target_val = 0.95
            elif "Variance-retention" in pca_mode_label:
                pca_mode = PCAMode.VARIANCE_TARGET
                var_target_pct = st.slider(
                    "Target Explained Variance (%):",
                    min_value=50,
                    max_value=99,
                    value=95,
                    step=1,
                    key="fe_pca_var_slider",
                )
                var_target_val = var_target_pct / 100.0
                n_comp_val = None
            else:
                pca_mode = PCAMode.NONE
                n_comp_val = None
                var_target_val = 0.95

        with pca_c3:
            pca_standardize = st.checkbox("Standardize features before PCA (fit on train only)", value=True, key="fe_pca_std")
            demo_split = st.checkbox(
                "Simulate leakage-free train/test split (fit on train only)",
                value=False,
                key="fe_pca_demo_split",
            )

        if pca_mode == PCAMode.NONE:
            st.session_state.pop("pca_result", None)
            st.success("✅ `No PCA` selected: raw engineered features are preserved without PCA transformation.")
        elif active_feature_matrix.n_samples < 2:
            st.warning("⚠️ At least 2 vegetation pixels are required to compute PCA.")
        else:
            try:
                transformer = LeakageFreePCATransformer(
                    mode=pca_mode,
                    n_components=n_comp_val,
                    variance_target=var_target_val,
                    standardize=pca_standardize,
                )

                if demo_split and active_feature_matrix.n_samples >= 4:
                    rng = np.random.default_rng(42)
                    perm = rng.permutation(active_feature_matrix.n_samples)
                    split_idx = max(2, int(0.7 * active_feature_matrix.n_samples))
                    train_idx, test_idx = perm[:split_idx], perm[split_idx:]
                    transformer.fit(active_feature_matrix.X[train_idx], feature_names=active_feature_matrix.feature_names)
                    _ = transformer.transform(active_feature_matrix.X[test_idx])
                    pca_res = transformer.transform_feature_matrix(active_feature_matrix)
                    st.warning(
                        f"⚠️ **Leakage-Isolation Demo Only (70/30 Random Split)**: Fitted strictly on {len(train_idx):,} "
                        f"training pixels and applied unchanged via `transform()` to {len(test_idx):,} held-out pixels. "
                        "A random pixel split is **NOT a valid spatially independent evaluation** due to spatial "
                        "autocorrelation; **Task 6** must establish group-aware, spatially separated partitions."
                    )
                else:
                    transformer.fit_feature_matrix(active_feature_matrix)
                    pca_res = transformer.transform_feature_matrix(active_feature_matrix)
                    st.caption(
                        f"Exploratory PCA projection across {active_feature_matrix.n_samples:,} unlabeled canopy pixels "
                        "(not model evaluation). Re-fit strictly on Task 6 group-aware training splits once labels are loaded."
                    )

                if pca_res.excluded_all_missing_features:
                    miss_lines = "\n".join(
                        f"- **{name}**: {pca_res.excluded_all_missing_reasons.get(name, 'All values missing in training split.')}"
                        for name in pca_res.excluded_all_missing_features
                    )
                    st.warning(
                        f"⚠️ **All-Missing Features Excluded from PCA Subspace (Dimensions Preserved):**\n{miss_lines}"
                    )

                st.session_state["pca_result"] = pca_res

                pm1, pm2, pm3 = st.columns(3)
                pm1.metric("Selected Components", f"{pca_res.n_components_selected} / {len(pca_res.full_explained_variance_ratio)}")
                pm2.metric(
                    "Cumulative Variance Retained",
                    f"{float(pca_res.cumulative_explained_variance[-1]) * 100.0:.2f}%",
                )
                pm3.metric("Raw Features Preserved Separately", f"{active_feature_matrix.n_features}")

                st.markdown("##### PCA Explained Variance Table")
                st.dataframe(pca_res.variance_dataframe(), use_container_width=True)

                # Scree Plot and Cumulative Explained Variance Plot
                pcol1, pcol2 = st.columns(2)
                comp_x = np.arange(1, len(pca_res.full_explained_variance_ratio) + 1)

                with pcol1:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.bar(comp_x, pca_res.full_explained_variance_ratio * 100.0, color="#3b82f6", alpha=0.85, label="Individual Variance")
                    ax.plot(comp_x, pca_res.full_explained_variance_ratio * 100.0, color="#1d4ed8", marker="o", linewidth=1.5)
                    ax.set_title("PCA Scree Plot", fontsize=11, fontweight="bold")
                    ax.set_xlabel("Principal Component")
                    ax.set_ylabel("Explained Variance (%)")
                    ax.set_xticks(comp_x)
                    ax.grid(True, linestyle="--", alpha=0.4)
                    st.pyplot(fig)
                    plt.close(fig)

                with pcol2:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    cum_pct = pca_res.full_cumulative_explained_variance * 100.0
                    ax.plot(comp_x, cum_pct, color="#10b981", marker="s", linewidth=2.0, label="Cumulative Variance")
                    if pca_mode == PCAMode.VARIANCE_TARGET:
                        ax.axhline(var_target_val * 100.0, color="#f59e0b", linestyle="--", linewidth=1.5, label=f"Target ({var_target_val * 100.0:.0f}%)")
                    ax.axvline(pca_res.n_components_selected, color="#ef4444", linestyle=":", linewidth=1.5, label=f"Selected k={pca_res.n_components_selected}")
                    ax.set_title("Cumulative Explained Variance", fontsize=11, fontweight="bold")
                    ax.set_xlabel("Number of Components")
                    ax.set_ylabel("Cumulative Explained Variance (%)")
                    ax.set_xticks(comp_x)
                    ax.set_ylim(0, 105)
                    ax.grid(True, linestyle="--", alpha=0.4)
                    ax.legend(fontsize=8)
                    st.pyplot(fig)
                    plt.close(fig)

                # PC1 vs PC2 Scatter Plot
                if pca_res.transformed_data is not None and pca_res.n_components_selected >= 2:
                    st.markdown("##### Exploratory PC1 vs PC2 Projection")
                    fig, ax = plt.subplots(figsize=(7, 4.8))
                    pc1 = pca_res.transformed_data[:, 0]
                    pc2 = pca_res.transformed_data[:, 1]
                    if "NDVI" in active_feature_matrix.feature_names:
                        ndvi_idx = active_feature_matrix.feature_names.index("NDVI")
                        c_vals = active_feature_matrix.X[:, ndvi_idx]
                        sc = ax.scatter(pc1, pc2, c=c_vals, cmap="viridis", s=14, alpha=0.75)
                        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                        cbar.set_label("NDVI (reference only, not health label)", fontsize=8)
                    else:
                        ax.scatter(pc1, pc2, color="#10b981", s=14, alpha=0.75)
                    ax.set_title(
                        f"PC1 ({pca_res.explained_variance_ratio[0]*100:.1f}%) vs "
                        f"PC2 ({pca_res.explained_variance_ratio[1]*100:.1f}%)",
                        fontsize=11,
                        fontweight="bold",
                    )
                    ax.set_xlabel("Principal Component 1 (PC1)")
                    ax.set_ylabel("Principal Component 2 (PC2)")
                    ax.grid(True, linestyle="--", alpha=0.4)
                    st.pyplot(fig)
                    plt.close(fig)
                elif pca_res.n_components_selected < 2:
                    st.info("Select at least 2 principal components (or higher variance target) to display PC1 vs PC2 scatter plot.")
            except Exception as exc:
                st.error(f"❌ PCA computation failed: {exc}")

    with fe_tab4:
        st.markdown("##### Dual-Track Readiness: Traditional ML & HybridSN Deep Learning")
        st.write(
            {
                "traditional_ml_feature_matrix_shape": active_feature_matrix.shape,
                "coordinates_shape_row_col": active_feature_matrix.coordinates.shape,
                "coordinates_excluded_from_X": True,
                "preserved_cube_shape_for_HybridSN": cube.shape,
                "preserved_wavelengths_count": len(cube.wavelengths) if cube.wavelengths is not None else 0,
                "preserved_vegetation_mask_shape": mask_result.active_mask.shape,
                "radiometric_status": active_feature_matrix.radiometric_status,
                "preprocessing_provenance": active_feature_matrix.preprocessing_provenance,
            }
        )


# =============================================================================
# TASK 6: DATASET & LABELS AUDIT
# =============================================================================

@st.cache_data(show_spinner=False)
def _cached_wheat_septoria_audit_and_load(
    root_dir: str,
    sensors_tuple: tuple,
    scan_payloads: bool,
    coord_mode_val: str,
):
    """Run real Wheat Septoria integrity audit & metadata load with Streamlit caching."""
    mode = CoordinateTransformMode(coord_mode_val)
    # Section 7/9 rule: never enable labelled-pixel extraction for PARTIALLY_VERIFIED mappings
    ind_val = mode == CoordinateTransformMode.PER_IMAGE_GEOMETRIC_FIT
    vnir_cfg = create_vnir_transform_config(
        mode=mode,
        allow_labelled_pixel_export=False,
        require_independent_validation=ind_val,
    )
    swir_cfg = create_swir_transform_config(
        mode=mode,
        allow_labelled_pixel_export=False,
        require_independent_validation=ind_val,
    )
    dataset, report = load_wheat_septoria_dataset_with_report(
        root_dir=root_dir,
        sensors=sensors_tuple,
        dpi=-1,
        vnir_transform_config=vnir_cfg,
        swir_transform_config=swir_cfg,
        scan_binary_payloads=scan_payloads,
        load_cubes=False,
        max_groups_per_sensor=12 if ind_val else None,
    )
    return dataset, report


def render_dataset_and_labels():
    """Render Section 5: Real Agricultural Dataset Integration, Integrity & Labels (TASK 6 / 6.1)."""
    st.header("📚 5. Dataset & Labels (TASK 6 / 6.1)")
    st.caption(
        "Genuine Labelled Agricultural Hyperspectral Datasets, File Integrity Auditing, "
        "Partially-Verified Coordinate Mapping, Leakage-Resistant Splitting & HybridSN Readiness"
    )

    st.markdown(
        """
        <div class="info-callout">
            <strong>⚠️ Scientific &amp; Data-Integrity Policy:</strong><br>
            • <strong>Raw DN &ne; Reflectance:</strong> Real HySpex <code>.hyspex</code> cubes contain <code>uint16</code> Raw Digital Numbers, not calibrated reflectance.<br>
            • <strong>Treatment &ne; Pixel Disease Mask:</strong> Leaf-level inoculation status (<code>Infected</code> / <code>Non-infected</code>) is preserved strictly at leaf granularity; never infer disease from NDVI or folder names.<br>
            • <strong>Crop Offset Caution (<code>PARTIALLY_VERIFIED</code>):</strong> VNIR (<code>~95–120 px</code>) and SWIR (<code>-13..0 px</code>, horizontally flipped) leaf CSV offsets are NOT exported as verified pixel labels under diagnostic mode.
        </div>
        """,
        unsafe_allow_html=True,
    )

    ds_choice = st.selectbox(
        "Select Agricultural Dataset Candidate to Audit:",
        options=[
            "Dataset A (Integrated Real Data): Wheat Septoria Hyperspectral Dataset (DOI: 10.57745/WVP0FJ)",
            "Dataset B (Auxiliary / Multimodal): Eschikon Plant Stress Phenotyping Dataset (DOI: 10.3929/ethz-c-000788562)",
        ],
        index=0,
        key="ds_candidate_select",
    )

    is_wheat = "Dataset A" in ds_choice
    if is_wheat:
        default_dir = (
            REAL_WHEAT_SEPTORIA_DIR
            if Path(REAL_WHEAT_SEPTORIA_DIR).exists()
            else DEFAULT_WHEAT_SEPTORIA_DIR
        )
        prov = get_wheat_septoria_provenance(default_dir)
        dir_cols = st.columns([2, 1, 1])
        local_dir = dir_cols[0].text_input(
            "Dataset Directory:",
            value=default_dir,
            key="ds_wheat_local_dir",
        )
        sensor_sel = dir_cols[1].selectbox(
            "Sensor Scope:",
            options=["Both (VNIR + SWIR)", "VNIR only", "SWIR only"],
            index=0,
            key="ds_wheat_sensor_scope",
        )
        coord_mode_choice = dir_cols[2].selectbox(
            "Coordinate Registration:",
            options=["diagnostic_only", "per_image_geometric_fit"],
            index=0,
            help=(
                "diagnostic_only: preserves raw CSV coords without assuming crop offset dc (0 pixel labels exported). "
                "per_image_geometric_fit: runs QC-gated broadband alignment on a subset preview, still marked PARTIALLY_VERIFIED."
            ),
            key="ds_wheat_coord_mode",
        )
        scan_payloads = st.checkbox(
            "Verify binary .hyspex line payloads for zero-filled / partial-zero frames (scans ~55 GB)",
            value=False,
            key="ds_wheat_scan_payloads",
        )
        dir_audit = audit_wheat_septoria_directory(local_dir)
        compat = assess_wheat_septoria_public_compatibility(dir_audit)
        expected_tree = EXPECTED_WHEAT_SEPTORIA_STRUCTURE
        sample_expectation = prov.expected_sample_count_note
    else:
        prov = get_eschikon_provenance()
        local_dir = st.text_input(
            "Local Dataset Directory:",
            value=DEFAULT_ESCHIKON_DIR,
            key="ds_eschikon_local_dir",
        )
        dir_audit = audit_eschikon_directory(local_dir)
        compat = assess_eschikon_public_compatibility()
        expected_tree = EXPECTED_ESCHIKON_STRUCTURE
        sample_expectation = prov.expected_sample_count_note
        sensor_sel = "N/A"
        coord_mode_choice = "diagnostic_only"
        scan_payloads = False

    # Load real dataset & integrity report when Wheat Septoria directory is present
    real_dataset = None
    load_report = None
    load_error = None
    if is_wheat and dir_audit.status != DatasetStatus.NOT_PRESENT_LOCALLY:
        sensors_tup = (
            ("VNIR", "SWIR")
            if "Both" in sensor_sel
            else (("VNIR",) if "VNIR" in sensor_sel else ("SWIR",))
        )
        try:
            with st.spinner("Auditing metadata, ENVI headers, and leaf coordinate CSVs..."):
                real_dataset, load_report = _cached_wheat_septoria_audit_and_load(
                    local_dir, sensors_tup, scan_payloads, coord_mode_choice
                )
        except Exception as exc:
            load_error = str(exc)

    # Status Banners
    if dir_audit.status == DatasetStatus.NOT_PRESENT_LOCALLY:
        st.warning(
            f"📥 **Local Dataset Status: NOT PRESENT LOCALLY** (`{dir_audit.expected_dir}`). "
            "No sample counts, class distributions, or split partitions are fabricated."
        )
    elif load_error:
        st.error(f"❌ Dataset audit/load error: {load_error}")
    elif load_report is not None:
        st.success(
            f"✅ **Real Dataset Audited** (`{local_dir}`) — Acquisition `2021-03-11` (`-1 dpi`, pre-inoculation baseline) | "
            f"**{load_report.included_record_count}** clean leaf records | "
            f"**{len(load_report.rejected_samples)}** integrity/QC rejections."
        )
        st.warning(
            "⚠️ **Coordinate Mapping Status: PARTIALLY_VERIFIED** — VNIR (`dc ~ 95–120 px`) and "
            "SWIR (`flipped, dc ~ -13..0 px`) crop offsets remain uncertain; "
            "uncertain annotations are NEVER presented as verified ground-truth pixel masks, "
            "and single-date `-1 dpi` baseline data cannot support early disease detection claims."
        )
    else:
        st.info(
            f"📁 **Local Directory Audit Status:** `{dir_audit.status.value}` — "
            f"{dir_audit.total_files_found} file(s) detected in `{dir_audit.expected_dir}`."
        )

    d_col1, d_col2, d_col3, d_col4 = st.columns(4)
    d_col1.metric("Dataset Type", "Real Agricultural" if not prov.is_synthetic else "Synthetic")
    d_col2.metric("Local Files Found", f"{dir_audit.total_files_found}")
    d_col3.metric(
        "Clean Leaf Records",
        f"{load_report.included_record_count}" if load_report is not None else f"{len(prov.available_classes)} classes",
    )
    d_col4.metric("HybridSN Status", "Conditional Ready" if compat.is_compatible else "Pending / Blocked")

    ds_tab1, ds_tab2, ds_tab3, ds_tab4 = st.tabs(
        [
            "📄 Provenance & Acquisition Info",
            "🛡️ Dataset Inventory & Integrity",
            "🧭 Annotation Mapping & Leaf Metadata",
            "🧠 Splits & HybridSN Readiness",
        ]
    )

    with ds_tab1:
        st.markdown(f"##### {prov.name}")
        st.markdown(f"- **DOI:** `{prov.doi}` | **Repository:** {prov.repository_url}")
        if prov.associated_publication_doi:
            st.markdown(f"- **Associated Publication DOI:** `{prov.associated_publication_doi}`")
        st.markdown(f"- **Licence:** {prov.license_name}")
        st.markdown(f"- **Crop Species:** {prov.crop_species}")
        st.markdown(f"- **Sensor Specs:** {prov.number_of_bands_note}")
        st.markdown(f"- **Spectral Coverage:** {prov.spectral_range_nm}")
        st.markdown(f"- **Radiometric Status:** `Raw DN (Digital Numbers; not calibrated reflectance)`")
        st.markdown(
            "- **Acquisition Date Scope:** `2021-03-11` (`dpi = -1` baseline from `VNIR_data.csv` / `SWIR_data.csv`; "
            "only 1 of 18 documented dates is present locally)."
        )
        st.markdown(f"- **Label Granularity:** `{', '.join(g.value for g in prov.label_types)}`")
        st.markdown(f"- **Grouping Keys:** `{', '.join(prov.grouping_identifiers)}`")
        if dir_audit.status == DatasetStatus.NOT_PRESENT_LOCALLY:
            st.info("Download files locally to inspect real inventory, integrity, and leaf metadata.")

    with ds_tab2:
        st.markdown("##### Dataset Inventory & File Integrity Summary")
        if load_report is not None:
            integ = load_report.integrity_report
            isum = integ.summary()
            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Groups Audited", isum["total_groups_audited"])
            ic2.metric("Valid Clean Groups", isum["valid_clean_groups"])
            ic3.metric("Missing Groups / .hdr", f"{len(integ.missing_groups)} / {len(integ.missing_hdr_groups)}")
            ic4.metric("Null-Byte CSVs / Misplaced", f"{isum['null_byte_csv_count']} / {len(integ.misplaced_files)}")

            if integ.missing_groups:
                st.error(f"**Missing Group Directories:** `{', '.join(integ.missing_groups)}`")
            if integ.missing_hdr_groups:
                st.error(f"**Missing `.hdr` Header Files:** `{', '.join(integ.missing_hdr_groups)}`")
            if integ.missing_binary_groups:
                st.error(f"**Missing `.hyspex` Binaries:** `{', '.join(integ.missing_binary_groups)}`")
            if integ.all_zero_groups or integ.partial_zero_groups:
                st.error(
                    f"**Zero / Partial-Zero Binaries:** All-zero=`{integ.all_zero_groups}`, "
                    f"Partial-zero=`{integ.partial_zero_groups}`"
                )
            elif not scan_payloads:
                st.info(
                    "ℹ️ Line-by-line zero-payload check skipped for speed (`scan_binary_payloads=False`). "
                    "Known Audit-2 VNIR corrupt G-side groups (`09_G–26_G`) require enabling binary scan above or full load; "
                    "null-byte CSVs & missing `.hdr` groups are already detected and excluded."
                )
            if integ.misplaced_files:
                st.warning(f"**Misplaced Files Detected:** `{', '.join(integ.misplaced_files)}`")
            if integ.null_byte_csv_files:
                st.warning(f"**Null-Byte Corrupt Leaf CSVs ({len(integ.null_byte_csv_files)}):** `{', '.join(integ.null_byte_csv_files[:10])}`")

            inv_df = integ.to_dataframe()
            show_only_issues = st.checkbox("Show only groups with warnings/errors", value=True, key="ds_inv_issues_only")
            if show_only_issues:
                inv_view = inv_df[~inv_df["is_clean"] | (inv_df["misplaced_foreign_files"] != "")]
            else:
                inv_view = inv_df
            st.dataframe(inv_view, use_container_width=True, height=320)
        else:
            st.write(
                {
                    "expected_dir": dir_audit.expected_dir,
                    "directory_exists": dir_audit.exists,
                    "status": dir_audit.status.value,
                    "total_files_found": dir_audit.total_files_found,
                    "file_extension_counts": dir_audit.file_extension_counts,
                }
            )
            st.code(expected_tree, language="text")

    with ds_tab3:
        st.markdown("##### Annotation Mapping Status & Leaf-Level Metadata Inspector")
        if real_dataset is not None and load_report is not None:
            st.info(
                f"**Transform Modes:** VNIR=`{load_report.vnir_transform_mode}` (`col1 ∈ [1..781]`, unflipped, `dc ~ 95–120 px`) | "
                f"SWIR=`{load_report.swir_transform_mode}` (`col1 ∈ [1..307]`, flipped, `dc ∈ [-13, 0]`) | "
                f"**Status Counts:** `{load_report.mapping_status_counts}`"
            )
            rows_meta = []
            for rec in real_dataset.records:
                cm = rec.metadata.get("coordinate_mapping", {})
                rows_meta.append(
                    {
                        "sample_id": rec.sample_id,
                        "sensor": rec.spectral_range,
                        "pot_id": rec.metadata.get("pot_id"),
                        "side": rec.metadata.get("side"),
                        "leaf_id": rec.leaf_id,
                        "genotype": rec.genotype,
                        "treatment": rec.treatment,
                        "confidence": rec.metadata.get("confidence_level"),
                        "acq_date": rec.acquisition_date,
                        "dpi": rec.days_post_inoculation,
                        "raw_csv_pixels": cm.get("original_pixel_count", 0),
                        "valid_extracted_pixels": cm.get("valid_extracted_pixel_count", 0),
                        "applied_dc": cm.get("applied_dc"),
                        "rmse_px": cm.get("residual_rmse_px"),
                        "mapping_status": cm.get("verification_status"),
                        "pixel_export_allowed": cm.get("pixel_extraction_allowed", False),
                    }
                )
            leaf_df = pd.DataFrame(rows_meta)
            fcol1, fcol2, fcol3 = st.columns(3)
            geno_f = fcol1.multiselect("Filter Genotype:", sorted(leaf_df["genotype"].dropna().unique()), key="ds_leaf_geno")
            trt_f = fcol2.multiselect("Filter Treatment:", sorted(leaf_df["treatment"].dropna().unique()), key="ds_leaf_trt")
            sens_f = fcol3.multiselect("Filter Sensor:", sorted(leaf_df["sensor"].dropna().unique()), key="ds_leaf_sens")
            view_df = leaf_df.copy()
            if geno_f:
                view_df = view_df[view_df["genotype"].isin(geno_f)]
            if trt_f:
                view_df = view_df[view_df["treatment"].isin(trt_f)]
            if sens_f:
                view_df = view_df[view_df["sensor"].isin(sens_f)]
            st.dataframe(view_df, use_container_width=True, height=300)

            if load_report.rejected_samples:
                with st.expander(f"Excluded / Rejected Samples ({len(load_report.rejected_samples)})"):
                    st.dataframe(
                        pd.DataFrame([vars(r) for r in load_report.rejected_samples]),
                        use_container_width=True,
                        height=220,
                    )

            task62_reg_p = Path("diagnostics/roi_mapping/task_6_2/registration_evidence.csv")
            task62_read_p = Path("diagnostics/roi_mapping/task_6_2/extraction_readiness.csv")
            if task62_reg_p.exists() and task62_read_p.exists():
                with st.expander("Task 6.2 Independent Landmark Registration & Leaf Extraction Readiness (192 Groups / 495 Leaves)"):
                    reg_t62 = pd.read_csv(task62_reg_p)
                    read_t62 = pd.read_csv(task62_read_p)
                    rc1, rc2, rc3, rc4 = st.columns(4)
                    rc1.metric("VNIR Supported Groups", f"{int((reg_t62['sensor']=='VNIR').mul(reg_t62['has_sufficient_evidence']).sum())}/96")
                    rc2.metric("SWIR Supported Groups", f"{int((reg_t62['sensor']=='SWIR').mul(reg_t62['has_sufficient_evidence']).sum())}/96")
                    rc3.metric("Conditionally Geo-Ready Leaves", f"{int(read_t62['conditional_geometrically_ready'].sum())}/{len(read_t62)}")
                    rc4.metric("Verified Pixel Export Allowed", f"{int(read_t62['labelled_pixel_export_allowed'].sum())}")
                    st.markdown("**Per-Image Independent Registration Residuals & Confidence:**")
                    st.dataframe(
                        reg_t62[["sensor", "group_id", "verification_status", "confidence", "dc_fit", "fit_rmse_px", "val_rmse_px", "val_max_error_px", "fit_val_dc_gap_px", "rejection_reason"]],
                        use_container_width=True,
                        height=240,
                    )
                    st.markdown("**Per-Leaf Spectral Extraction Readiness & Rejection Reasons:**")
                    st.dataframe(
                        read_t62[["sensor", "group_id", "leaf_num", "cube_valid", "csv_valid", "transformation_supported", "contamination_risk", "conditional_geometrically_ready", "labelled_pixel_export_allowed", "rejection_reasons"]],
                        use_container_width=True,
                        height=240,
                    )
        else:
            st.info("Load a valid local dataset directory above to inspect leaf-level metadata and ROI QC status.")

    with ds_tab4:
        st.markdown("##### Dataset Validation, Leakage-Resistant Splitting & HybridSN Compatibility")
        st.json(compat.to_dict())
        if real_dataset is not None and real_dataset.n_samples > 0:
            val_rep = validate_dataset(real_dataset, check_files_on_disk=False, require_acquisition_dates=True)
            st.write("**Dataset Validation Summary:**", val_rep.summary())
            st.write("**Class Distribution (Treatment Baseline, `-1 dpi`):**", real_dataset.class_distribution())

            split_strat = st.selectbox(
                "Preview Group-Aware Split Strategy:",
                options=["group_stratified (group by plant_id / pot-side)", "genotype_holdout (2 genotypes -> train/test)"],
                key="ds_split_preview_sel",
            )
            try:
                if "plant_id" in split_strat:
                    sp = split_dataset(
                        real_dataset,
                        SplitConfig(strategy=SplitStrategy.GROUP_STRATIFIED, group_by="plant_id"),
                    )
                else:
                    sp = split_dataset(
                        real_dataset,
                        SplitConfig(strategy=SplitStrategy.GENOTYPE_HOLDOUT, val_ratio=0.0, test_ratio=0.30),
                    )
                st.success(
                    f"Zero biological group leakage: `{sp.zero_biological_group_leakage}` | "
                    f"Zero source-image overlap: `{sp.zero_image_overlap}`"
                )
                st.write(sp.summary())
            except SplitError as exc:
                st.error(f"SplitError: {exc}")


@st.cache_resource(max_entries=1, show_spinner="Authenticating & loading Specim IQ reflectance cube...")
def _cached_load_grapevine_cube(sample_id: str, dataset_root: str):
    """Load only the active MD5-authenticated Grapevine cube (bounded single-cube cache)."""
    return load_grapevine_sample_cube(sample_id=sample_id, dataset_root=dataset_root)


@st.cache_data(max_entries=2, show_spinner="Running Grapevine masks, composites & index suite...")
def _cached_grapevine_analysis(
    sample_id: str,
    dataset_root: str,
    tolerance_nm: float,
    savi_l: float,
):
    """Cache mask pipelines, composites, and index maps for the currently active cube."""
    _, cube = _cached_load_grapevine_cube(sample_id, dataset_root)
    return run_grapevine_sample_analysis(cube, tolerance_nm=tolerance_nm, savi_l=savi_l)


def render_grapevine_poc_dashboard():
    """Render the Task 8A Grapevine Leaf Hyperspectral POC interactive dashboard."""
    st.header("🍇 Grapevine Leaf Hyperspectral POC Explorer (Task 8A)")
    st.caption(
        f"Authenticated Specim IQ Reflectance POC (DOI: `{GRAPEVINE_DATASET_DOI}` | "
        "`512 × 512 × 204` | `397.32–1003.58 nm`)"
    )

    st.info(
        "**Scientific Scope Notice:** Exploratory & technical POC across **8** calibrated grapevine cubes "
        "(no pixel-level lesion masks and no supervised disease classification). "
        "Sample condition labels apply at the leaf acquisition level only, reflectance values `> 1.0` "
        "are preserved unclipped, and Gao `NDWI` (~1240 nm) is omitted as out-of-range for Specim IQ."
    )

    # -------------------------------------------------------------------------
    # A. Dataset Selection & Validation
    # -------------------------------------------------------------------------
    st.subheader("A. Dataset Selection & Validation")
    sample_ids = list(list_grapevine_sample_ids())
    spec_by_id = {entry.image_id: entry for entry in GRAPEVINE_POC_SAMPLE_MANIFEST}

    sel_col1, sel_col2 = st.columns([2, 1])
    with sel_col1:
        selected_id = st.selectbox(
            "Select Approved Grapevine Sample:",
            options=sample_ids,
            format_func=lambda sid: (
                f"{sid} — {spec_by_id[sid].variety} | {spec_by_id[sid].plot_location} | "
                f"{spec_by_id[sid].symptom}"
            ),
            index=0,
            key="gv_sample_select",
        )
    with sel_col2:
        dataset_root = st.text_input(
            "Grapevine POC Directory:",
            value=str(DEFAULT_GRAPEVINE_POC_DIR),
            key="gv_dataset_root",
        )

    avail = check_grapevine_dataset_availability(dataset_root)
    if not avail["root_exists"]:
        st.error(
            f"❌ Dataset root `{avail['dataset_root']}` does not exist. "
            "Place the 8 MD5-authenticated Grapevine sample folders under `datasets/grapevine_poc/`."
        )
        return
    if selected_id not in avail["available_sample_ids"]:
        st.error(
            f"❌ Required files for sample `{selected_id}` were not found under `{avail['dataset_root']}`. "
            f"Available locally: {', '.join(avail['available_sample_ids']) or 'none'}."
        )
        return

    entry = get_grapevine_sample_spec(selected_id)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sample ID", entry.image_id)
    m2.metric("Variety", entry.variety)
    m3.metric("Location", entry.plot_location)
    m4.metric("Condition (Leaf-Level)", entry.symptom)

    try:
        _, cube = _cached_load_grapevine_cube(selected_id, dataset_root)
    except Exception as exc:
        st.error(f"❌ Failed MD5 / ENVI authentication for `{selected_id}`: {exc}")
        return

    st.success(
        f"✅ Loaded & MD5-authenticated `{entry.dat_filename}` (`{cube.height} × {cube.width} × {cube.bands}`, "
        f"`{cube.wavelengths[0]:.2f}–{cube.wavelengths[-1]:.2f} {cube.wavelength_unit}`, "
        f"`{cube.radiometric_status}`)"
    )

    # Sidebar / compact analysis controls
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
    with ctrl_col1:
        tol_nm = st.slider(
            "Band Matching Tolerance (± nm):",
            min_value=5.0,
            max_value=30.0,
            value=20.0,
            step=1.0,
            key="gv_tolerance_nm",
        )
    with ctrl_col2:
        savi_l = st.slider(
            "SAVI Soil Factor (L):",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            key="gv_savi_l",
        )
    with ctrl_col3:
        stats_scope = st.selectbox(
            "Index Statistics Region:",
            options=[
                "Inclusive Leaf Total {3,4,5}",
                "Conservative Leaf Total {3,4}",
                "Full Valid Scene",
            ],
            index=0,
            key="gv_stats_scope",
        )

    analysis = _cached_grapevine_analysis(selected_id, dataset_root, float(tol_nm), float(savi_l))
    cons_res = analysis["conservative"]
    inc_res = analysis["inclusive"]
    composites = analysis["composites"]
    index_results = analysis["index_results"]

    # -------------------------------------------------------------------------
    # B. Image Visualization & Mask Comparison
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("B. Image Visualization & Leaf Segmentation Comparison")

    rgb = composites["rgb"]
    cir = composites["cir"]
    cons_rgb = build_conservative_mask_rgb(cons_res)
    inc_rgb = build_inclusive_mask_rgb(inc_res)
    blend_rgb = build_comparison_overlay_rgb(rgb, inc_res)

    vis_tab1, vis_tab2 = st.tabs(["Overview (4 Views)", "Conservative vs. Inclusive Comparison"])

    with vis_tab1:
        fig_b, axes_b = plt.subplots(1, 4, figsize=(17.0, 4.4), dpi=130)
        titles_b = [
            f"Visible RGB\n({composites['rgb_bands_nm'][0]:.1f}/{composites['rgb_bands_nm'][1]:.1f}/{composites['rgb_bands_nm'][2]:.1f} nm)",
            f"CIR False-Color\n({composites['cir_bands_nm'][0]:.1f}/{composites['cir_bands_nm'][1]:.1f}/{composites['cir_bands_nm'][2]:.1f} nm)",
            f"Conservative Mask (Task 7E)\nLeaf: {cons_res.stats['candidate_leaf_total_pixels']:,} px ({cons_res.stats['candidate_leaf_total_pct']:.2f}%)",
            f"Inclusive Mask (Task 7E-R2)\nLeaf: {inc_res.stats['inclusive_leaf_total_pixels']:,} px ({inc_res.stats['inclusive_leaf_total_pct']:.2f}%)",
        ]
        for ax, img, ttl in zip(axes_b, [rgb, cir, cons_rgb, inc_rgb], titles_b):
            ax.imshow(img, origin="upper")
            ax.set_title(ttl, fontsize=9)
            ax.set_xticks([0, 255, 511])
            ax.set_yticks([0, 255, 511])

        legend_handles = [
            Patch(facecolor=[0.16, 0.20, 0.28], label="background (0)"),
            Patch(facecolor=[0.55, 0.82, 0.95], label="calibration_puck (1)"),
            Patch(facecolor=[1.00, 0.78, 0.05], label="uncertain (2)"),
            Patch(facecolor=[0.15, 0.62, 0.28], label="conservative_leaf (3)"),
            Patch(facecolor=[0.00, 0.88, 0.96], label="inclusive_extension (4)"),
            Patch(facecolor=[0.95, 0.12, 0.58], label="specular_glare"),
            Patch(facecolor=[0.48, 0.25, 0.78], label="internal_shadow (6)"),
        ]
        fig_b.legend(handles=legend_handles, loc="lower center", ncol=7, fontsize=7.5)
        fig_b.tight_layout(rect=[0.0, 0.10, 1.0, 1.0])
        st.pyplot(fig_b, width="stretch")
        plt.close(fig_b)

    with vis_tab2:
        fig_cmp, axes_c = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=130)
        cmp_panels = [
            (
                cons_rgb,
                f"Conservative Baseline (5-Class)\nLeaf Total: {cons_res.stats['candidate_leaf_total_pixels']:,} px",
            ),
            (
                inc_rgb,
                f"Inclusive Segmentation (7-Class)\n+Recovered Extension: {inc_res.stats['recovered_pixels']:,} px",
            ),
            (
                blend_rgb,
                f"Blended Comparison Overlay on RGB\nInternal Shadows: {inc_res.stats['internal_shadow_candidate_pixels']:,} px",
            ),
        ]
        for ax, (img, ttl) in zip(axes_c, cmp_panels):
            ax.imshow(img, origin="upper")
            ax.set_title(ttl, fontsize=9.5)
            ax.set_xticks([0, 255, 511])
            ax.set_yticks([0, 255, 511])
        fig_cmp.legend(handles=legend_handles, loc="lower center", ncol=7, fontsize=7.5)
        fig_cmp.tight_layout(rect=[0.0, 0.10, 1.0, 1.0])
        st.pyplot(fig_cmp, width="stretch")
        plt.close(fig_cmp)

    # -------------------------------------------------------------------------
    # C. Vegetation Analysis (NDVI, NDRE, GNDVI, SAVI, PRI — no NDWI)
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("C. Vegetation Indices (NDVI, NDRE, GNDVI, SAVI, PRI)")
    st.caption(
        "Calculated dynamically from actual Specim IQ wavelengths (`397.32–1003.58 nm`). "
        "**NDWI (~1240 nm) is omitted / UNAVAILABLE** because SWIR bands beyond `1003.58 nm` do not exist."
    )

    if stats_scope.startswith("Inclusive"):
        eval_mask = inc_res.inclusive_leaf_total
        stats_df = analysis["leaf_index_stats_df"]
    elif stats_scope.startswith("Conservative"):
        eval_mask = cons_res.candidate_leaf_total
        _, stats_df = compute_grapevine_supported_indices(
            cube, eval_mask=eval_mask, tolerance_nm=float(tol_nm), savi_l=float(savi_l)
        )
    else:
        eval_mask = None
        stats_df = analysis["full_index_stats_df"]

    fig_idx, axes_idx = plt.subplots(1, 5, figsize=(18.0, 3.8), dpi=130)
    for ax, idx_name in zip(axes_idx, GRAPEVINE_SUPPORTED_INDICES):
        idx_res = index_results.get(idx_name)
        if idx_res is None or not idx_res.is_available or idx_res.index_map is None:
            ax.set_title(f"{idx_name}\nUnavailable", fontsize=9)
            ax.axis("off")
            continue
        arr = idx_res.index_map
        vmin, vmax = (-0.25, 0.25) if idx_name == "PRI" else (-0.2, 0.9)
        cmap_name = "RdBu_r" if idx_name == "PRI" else "RdYlGn"
        im = ax.imshow(arr, cmap=cmap_name, vmin=vmin, vmax=vmax, origin="upper")
        wls_txt = "/".join(
            f"{sel.selected_wavelength:.0f}"
            for sel in idx_res.band_selections.values()
            if sel.selected_wavelength is not None
        )
        ax.set_title(f"{idx_name} ({wls_txt} nm)", fontsize=9)
        ax.set_xticks([0, 255, 511])
        ax.set_yticks([0, 255, 511])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig_idx.tight_layout()
    st.pyplot(fig_idx, width="stretch")
    plt.close(fig_idx)

    st.markdown(f"**Descriptive Statistics (`{stats_scope}`):**")
    st.dataframe(stats_df, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # D. Spectral Analysis (Pixel / Region Reflectance Explorer)
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("D. Spectral Reflectance Explorer (204 Bands)")

    spec_mode = st.radio(
        "Selection Mode:",
        options=["Single Pixel (col, row)", "Rectangular Region"],
        horizontal=True,
        key="gv_spec_mode",
    )
    sc1, sc2, sc3 = st.columns([1, 1, 2])
    if spec_mode.startswith("Single Pixel"):
        with sc1:
            sel_col = st.slider("Column (x):", 0, cube.width - 1, cube.width // 2, key="gv_pix_col")
        with sc2:
            sel_row = st.slider("Row (y):", 0, cube.height - 1, cube.height // 2, key="gv_pix_row")
        r0, r1, c0, c1 = sel_row, sel_row + 1, sel_col, sel_col + 1
    else:
        with sc1:
            c0 = st.slider("Col Start:", 0, cube.width - 10, 180, key="gv_roi_c0")
            c1 = st.slider("Col End:", c0 + 1, cube.width, min(c0 + 40, cube.width), key="gv_roi_c1")
        with sc2:
            r0 = st.slider("Row Start:", 0, cube.height - 10, 180, key="gv_roi_r0")
            r1 = st.slider("Row End:", r0 + 1, cube.height, min(r0 + 40, cube.height), key="gv_roi_r1")

    spec_data = None
    spec_err = None
    try:
        spec_data = extract_grapevine_spectrum(cube, r0, r1, c0, c1)
    except Exception as exc:
        spec_err = str(exc)

    sp_col_l, sp_col_r = st.columns([1, 2])
    with sp_col_l:
        fig_loc, ax_loc = plt.subplots(figsize=(4.4, 4.4), dpi=130)
        ax_loc.imshow(rgb, origin="upper")
        if spec_mode.startswith("Single Pixel"):
            ax_loc.plot(c0, r0, marker="+", color="#00ffff", markersize=14, markeredgewidth=2)
            ax_loc.set_title(f"Selected Pixel (col={c0}, row={r0})", fontsize=9)
        else:
            rect = Rectangle((c0, r0), c1 - c0, r1 - r0, linewidth=2, edgecolor="#00ffff", facecolor="none")
            ax_loc.add_patch(rect)
            ax_loc.set_title(f"ROI cols [{c0}, {c1}), rows [{r0}, {r1})", fontsize=9)
        ax_loc.set_xticks([0, 255, 511])
        ax_loc.set_yticks([0, 255, 511])
        st.pyplot(fig_loc, width="stretch")
        plt.close(fig_loc)

    with sp_col_r:
        if spec_err:
            st.error(f"❌ {spec_err}")
        elif spec_data is not None:
            wls = spec_data["wavelengths"]
            unit = spec_data["wavelength_unit"]
            mean_sp = spec_data["mean_spectrum"]
            fig_sp, ax_sp = plt.subplots(figsize=(8.0, 4.4), dpi=130)
            ax_sp.axvspan(float(wls[0]), 406.0, color="#fef3c7", alpha=0.5, label="Low-SNR blue edge (<406 nm)")
            ax_sp.axvspan(985.0, float(wls[-1]), color="#fef3c7", alpha=0.5, label="Low-SNR NIR edge (>=985 nm)")
            if spec_data["mode"] == "single_pixel":
                class_id = int(inc_res.label_map[r0, c0])
                ax_sp.plot(wls, mean_sp, color="#15803d", linewidth=2.0, label=f"Pixel ({c0}, {r0}) Reflectance")
                ax_sp.set_title(
                    f"Single-Pixel Reflectance Spectrum — ({c0}, {r0}) [Class {class_id}]",
                    fontsize=10,
                    fontweight="bold",
                )
            else:
                ax_sp.fill_between(
                    wls,
                    spec_data["q25_spectrum"],
                    spec_data["q75_spectrum"],
                    color="#22c55e",
                    alpha=0.22,
                    label="IQR (25th–75th pct)",
                )
                ax_sp.plot(
                    wls,
                    mean_sp,
                    color="#15803d",
                    linewidth=2.0,
                    label=f"Region Mean ({spec_data['finite_pixel_count']:,} px)",
                )
                ax_sp.set_title(
                    f"Region Reflectance Spectrum — cols [{c0}, {c1}), rows [{r0}, {r1})",
                    fontsize=10,
                    fontweight="bold",
                )
            ax_sp.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0, label="Reflectance = 1.0 (unclipped)")
            ax_sp.set_xlabel(f"Wavelength ({unit})")
            ax_sp.set_ylabel("Calibrated Reflectance (dimensionless ratio)")
            ax_sp.grid(True, linestyle="--", alpha=0.35)
            ax_sp.legend(fontsize=8, loc="upper left")
            st.pyplot(fig_sp, width="stretch")
            plt.close(fig_sp)

    # -------------------------------------------------------------------------
    # E. Summary & Processing Provenance
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("E. Mask Summary, Comparison & Provenance")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(
        "Conservative Leaf (Task 7E)",
        f"{cons_res.stats['candidate_leaf_total_pct']:.2f}%",
        f"{cons_res.stats['candidate_leaf_total_pixels']:,} px",
    )
    s2.metric(
        "Inclusive Leaf (Task 7E-R2)",
        f"{inc_res.stats['inclusive_leaf_total_pct']:.2f}%",
        f"+{inc_res.stats['recovered_pixels']:,} recovered px",
    )
    s3.metric(
        "Internal Shadow Candidate (6)",
        f"{inc_res.stats['internal_shadow_candidate_pct']:.2f}%",
        f"{inc_res.stats['internal_shadow_candidate_pixels']:,} px",
    )
    s4.metric(
        "Calibration Puck (1)",
        f"{inc_res.stats['calibration_puck_pct']:.2f}%",
        f"{inc_res.stats['calibration_puck_pixels']:,} px",
    )

    st.markdown("**Mask Pixel Counts, Percentages & Conservative vs. Inclusive Differences:**")
    st.dataframe(analysis["mask_comparison_df"], width="stretch", hide_index=True)

    cfg_info = GrapevineRadiometricConfig()
    meta_rows = [
        {"Field": "Dataset DOI", "Value": GRAPEVINE_DATASET_DOI},
        {"Field": "Sample Directory / File", "Value": f"{entry.directory_name}/{entry.relative_directory}/{entry.dat_filename}"},
        {"Field": "Acquisition / Collection Date", "Value": f"{entry.acquisition_date} (collected {entry.collection_date})"},
        {"Field": "Cube Dimensions & Format", "Value": f"{cube.height} × {cube.width} × {cube.bands} | {cube.cube.dtype} | ENVI BIL"},
        {"Field": "Wavelength Grid", "Value": f"{cube.wavelengths[0]:.2f}–{cube.wavelengths[-1]:.2f} {cube.wavelength_unit} (actual 204 bands)"},
        {"Field": "Calibration & Illumination", "Value": f"{cfg_info.calibration_standard} | {cfg_info.illumination_setup}"},
        {"Field": "MD5 Verified (.dat / .hdr)", "Value": f"{entry.dat_md5} / {entry.hdr_md5}"},
        {"Field": "Leaf-Level Dualex (Chl / Flav / NBI)", "Value": f"{entry.dualex_chl:.2f} / {entry.dualex_flav:.2f} / {entry.dualex_nbi:.2f} (not pixel truth)"},
        {"Field": "Supported vs. Unsupported Indices", "Value": "Active: NDVI, NDRE, GNDVI, SAVI, PRI | Omitted: NDWI (1240 nm)"},
    ]
    with st.expander("📄 Dataset Metadata & Processing Provenance", expanded=True):
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# Main Application Flow
# -----------------------------------------------------------------------------
def main():
    render_header()
    render_scientific_notice()

    app_mode = st.radio(
        "Select Workflow Mode:",
        options=[
            "Grapevine Leaf Hyperspectral POC (DOI: 10.57745/WW7TY7)",
            "Generic Hyperspectral Cube & Archived Dataset Tools (Tasks 2–6)",
        ],
        index=0,
        horizontal=True,
        key="main_app_workflow_mode",
    )

    if app_mode.startswith("Grapevine"):
        render_grapevine_poc_dashboard()
        return

    # Step 1: Ingestion
    st.subheader("📥 1. Hyperspectral Image Ingestion (TASK 2)")

    input_mode = st.radio(
        "Choose Data Input Method:",
        options=[
            "Option A: Multiband TIFF / GeoTIFF File",
            "Option B: Multiple Individual Spectral Band Images",
            "Option C: Load Synthetic Hyperspectral Dataset (Quick Evaluation)",
            "Option D: Load Sample Dataset from `sample_data/`",
        ],
        index=2,
    )

    loaded_cube: Optional[HyperspectralCube] = None

    # Option A: Multiband TIFF
    if "Option A" in input_mode:
        st.markdown("#### Upload a Multiband TIFF / GeoTIFF Image")
        uploaded_file = st.file_uploader(
            "Choose a multiband TIFF/GeoTIFF file",
            type=["tif", "tiff", "geotiff"],
            key="multiband_uploader",
        )
        user_wls_input = st.text_input(
            "Optional: Override/Provide Wavelengths (comma-separated nm):",
            placeholder="e.g. 450, 500, 550, 600, 650, 705, 750, 800",
        )
        if uploaded_file is not None:
            filename = uploaded_file.name
            ext = Path(filename).suffix.lower()
            if ext in {".jpg", ".jpeg", ".png", ".bmp"}:
                st.error("Standard RGB images (JPG, PNG) cannot be ingested as hyperspectral data.")
            else:
                user_wls = None
                if user_wls_input.strip():
                    try:
                        user_wls = [float(x.strip()) for x in user_wls_input.split(",") if x.strip()]
                    except ValueError:
                        st.error("Invalid wavelength list format.")
                try:
                    with st.spinner("Reading multiband image..."):
                        loaded_cube = load_multiband_tiff(
                            uploaded_file.getvalue(),
                            user_wavelengths=user_wls,
                            source_name=filename,
                        )
                        st.success(f"Successfully loaded '{filename}'!")
                except Exception as e:
                    st.error(f"Failed to load image: {str(e)}")

    # Option B: Multiple Spectral Band Images
    elif "Option B" in input_mode:
        st.markdown("#### Upload Multiple Spectral Band Images")
        uploaded_files = st.file_uploader(
            "Choose individual band TIFF files",
            type=["tif", "tiff", "geotiff"],
            accept_multiple_files=True,
            key="multi_band_uploader",
        )
        if uploaded_files:
            st.write(f"📁 {len(uploaded_files)} file(s) uploaded.")
            preview_data = []
            needs_manual_wls = False
            for f in uploaded_files:
                parsed_wl = parse_wavelength_from_filename(f.name)
                preview_data.append({"Filename": f.name, "Detected Wavelength (nm)": parsed_wl})
                if parsed_wl is None:
                    needs_manual_wls = True
            st.dataframe(preview_data, use_container_width=True)

            user_wls_dict = {}
            if needs_manual_wls:
                st.warning("⚠️ Some filenames lack wavelengths. Specify comma-separated values:")
                manual_input = st.text_area("Specify Wavelengths:")
                if manual_input.strip():
                    try:
                        vals = [float(x.strip()) for x in manual_input.split(",") if x.strip()]
                        if len(vals) == len(uploaded_files):
                            for f, v in zip(uploaded_files, vals):
                                user_wls_dict[f.name] = v
                    except ValueError:
                        pass

            if st.button("Stack and Create Hyperspectral Cube", type="primary"):
                try:
                    loaded_cube = load_uploaded_band_files(uploaded_files, user_wavelengths=user_wls_dict or None)
                    st.success(f"Successfully assembled {loaded_cube.bands}-band Hyperspectral Cube!")
                except Exception as e:
                    st.error(f"Failed to assemble cube: {str(e)}")

    # Option C: Synthetic Demonstration Cube
    elif "Option C" in input_mode:
        st.markdown("#### Load Synthetic Hyperspectral Dataset")
        col_dim1, col_dim2 = st.columns(2)
        with col_dim1:
            h_val = st.selectbox("Spatial Height (pixels):", [32, 64, 128], index=1)
        with col_dim2:
            w_val = st.selectbox("Spatial Width (pixels):", [32, 64, 128], index=1)

        wl_options = [
            "9 Bands (450nm to 850nm VNIR drone baseline - NDWI/PRI unavailable)",
            "14 Bands (Full Diagnostic Suite - Includes 531/570nm for PRI & 1240nm for NDWI)",
            "12 Bands (430nm to 880nm multispectral UAV array)",
            "20 Bands (Narrowband 20nm spacing)",
        ]
        chosen_wl_set = st.selectbox("Spectral Band Configuration:", wl_options)

        if "9 Bands" in chosen_wl_set:
            custom_wls = [450.0, 500.0, 550.0, 600.0, 650.0, 705.0, 750.0, 800.0, 850.0]
        elif "14 Bands" in chosen_wl_set:
            custom_wls = [450.0, 490.0, 531.0, 550.0, 570.0, 610.0, 665.0, 705.0, 730.0, 760.0, 800.0, 850.0, 970.0, 1240.0]
        elif "12 Bands" in chosen_wl_set:
            custom_wls = [430.0, 480.0, 530.0, 560.0, 610.0, 660.0, 705.0, 730.0, 760.0, 790.0, 830.0, 880.0]
        else:
            custom_wls = list(np.linspace(450, 850, 20))

        # Checkbox to intentionally inject a test bad band (for testing bad-band detection)
        inject_bad = st.checkbox("Inject a synthetic bad band (all-NaN band at index 3) for diagnostic demonstration", value=False)

        if st.button("Generate & Inspect Synthetic Cube", type="primary"):
            synth_cube = create_synthetic_cube(
                height=h_val,
                width=w_val,
                wavelengths=custom_wls,
            )
            if inject_bad:
                synth_cube.cube[:, :, 3] = np.nan
            loaded_cube = synth_cube
            st.session_state["active_cube"] = loaded_cube
            # Clear previous preprocessing and feature results on new data load
            st.session_state.pop("processed_cube", None)
            st.session_state.pop("preprocessing_result", None)
            st.session_state.pop("feature_matrix", None)
            st.session_state.pop("feature_quality_report", None)
            st.session_state.pop("pca_result", None)

    # Option D: Pre-generated Sample Datasets
    else:
        st.markdown("#### Load Pre-generated Sample Dataset")
        sample_choice = st.selectbox(
            "Select sample data:",
            [
                "sample_data/multiband_drone_cube.tif (7 bands: 450–800 nm)",
                "sample_data/drone_bands/ (7 individual TIFF band files)",
            ],
        )
        if st.button("Load Selected Sample Data", type="primary"):
            from src.data.image_loader import load_band_folder
            if "multiband_drone_cube.tif" in sample_choice:
                loaded_cube = load_multiband_tiff("sample_data/multiband_drone_cube.tif")
            else:
                loaded_cube = load_band_folder("sample_data/drone_bands")
            st.session_state["active_cube"] = loaded_cube
            st.session_state.pop("processed_cube", None)
            st.session_state.pop("preprocessing_result", None)
            st.session_state.pop("feature_matrix", None)
            st.session_state.pop("feature_quality_report", None)
            st.session_state.pop("pca_result", None)

    # Maintain active cube in session state
    if loaded_cube is not None:
        st.session_state["active_cube"] = loaded_cube
    elif "active_cube" in st.session_state:
        loaded_cube = st.session_state["active_cube"]

    # -------------------------------------------------------------------------
    # Render Loaded Cube Inspection & Preprocessing Pipeline
    # -------------------------------------------------------------------------
    if loaded_cube is not None:
        st.markdown("---")
        render_cube_metrics(loaded_cube, title="Raw / Input Hyperspectral Data Cube Specifications")
        render_band_visualizations(loaded_cube, prefix="Raw")

        st.markdown("---")
        st.header("🔬 2. Data Inspection & Preprocessing (TASK 3)")

        inspection = inspect_cube(loaded_cube)
        quality = assess_cube_quality(loaded_cube, inspection=inspection)

        render_quality_diagnostics(loaded_cube, inspection, quality)

        proc_cube = st.session_state.get("processed_cube", None)
        render_spectral_plots(orig_cube=loaded_cube, proc_cube=proc_cube)

        st.markdown("---")
        render_preprocessing_controls(active_cube=loaded_cube)

        if "preprocessing_result" in st.session_state and proc_cube is not None:
            st.markdown("---")
            render_preprocessing_results(st.session_state["preprocessing_result"])
            render_band_visualizations(proc_cube, prefix="Processed Analysis-Ready")

        # -------------------------------------------------------------------------
        # Section 3: Vegetation Indices & Masking (TASK 4)
        # -------------------------------------------------------------------------
        st.markdown("---")
        analysis_cube = proc_cube if proc_cube is not None else loaded_cube
        if proc_cube is None:
            st.info("💡 **Workflow Notice**: Vegetation analysis is operating on the raw input cube. You can run Preprocessing in Section 2 above to optimize signal-to-noise ratio.")
        else:
            st.success("🔬 **Analysis-Ready Input**: Vegetation analysis is operating on the preprocessed hyperspectral cube.")
        render_vegetation_analysis(cube=analysis_cube, orig_cube=loaded_cube)

        # -------------------------------------------------------------------------
        # Section 4: Advanced Feature Engineering (TASK 5)
        # -------------------------------------------------------------------------
        if (
            "vegetation_mask_result" in st.session_state
            and "vegetation_spectra" in st.session_state
            and "vegetation_coords" in st.session_state
            and "all_index_results" in st.session_state
        ):
            st.markdown("---")
            render_feature_engineering(
                cube=analysis_cube,
                mask_result=st.session_state["vegetation_mask_result"],
                veg_spectra=st.session_state["vegetation_spectra"],
                veg_coords=st.session_state["vegetation_coords"],
                index_results=st.session_state["all_index_results"],
                preprocessing_result=st.session_state.get("preprocessing_result", None),
            )

    # -------------------------------------------------------------------------
    # Section 5: Agricultural Dataset Audit & Labels (TASK 6)
    # -------------------------------------------------------------------------
    st.markdown("---")
    render_dataset_and_labels()


if __name__ == "__main__":
    main()
