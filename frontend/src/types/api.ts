export type NavPageId =
  | "new_analysis"
  | "experimental"
  | "overview"
  | "analysis"
  | "vegetation"
  | "spectral"
  | "segmentation"
  | "field";

export type IndexScope = "inclusive_leaf" | "conservative_leaf" | "full_scene";

export interface DatasetAvailability {
  dataset_root: string;
  root_exists: boolean;
  total_expected: number;
  available_sample_ids: string[];
  missing_sample_ids: string[];
  all_present: boolean;
}

export interface HealthResponse {
  status: string;
  dataset_doi: string;
  dataset_availability: DatasetAvailability;
  active_cached_sample: string | null;
  supported_indices: string[];
  unsupported_indices: string[];
  scientific_policy: string;
}

export interface SampleListItem {
  sample_id: string;
  directory_name: string;
  variety: string;
  plot_location: string;
  condition: string;
  acquisition_date: string;
  collection_date: string;
  available_locally: boolean;
  dualex: {
    chl: number;
    flav: number;
    nbi: number;
  };
}

export interface SamplesListResponse {
  dataset_doi: string;
  paper_doi: string;
  sensor: string;
  cube_dimensions: {
    height: number;
    width: number;
    bands: number;
  };
  wavelength_range_nm: [number, number];
  calibration_standard: string;
  supported_indices: string[];
  unsupported_indices: string[];
  dataset_availability: DatasetAvailability;
  samples: SampleListItem[];
}

export interface SampleMetadataResponse {
  sample_id: string;
  directory_name: string;
  dat_filename: string;
  hdr_filename: string;
  variety: string;
  plot_location: string;
  condition: string;
  acquisition_date: string;
  collection_date: string;
  dimensions: {
    height: number;
    width: number;
    bands: number;
  };
  dtype: string;
  radiometric_status: string;
  wavelength_range_nm: [number, number];
  wavelength_unit: string;
  non_uniform_grid: boolean;
  md5_verified: {
    dat: string;
    hdr: string;
  };
  calibration: {
    standard: string;
    illumination: string;
    formula: string;
  };
  dualex_leaf_level: {
    chl: number;
    flav: number;
    nbi: number;
    disclaimer: string;
  };
}

export interface MaskLegendItem {
  id: number;
  key: string;
  label: string;
  color: string;
  description: string;
}

export interface SampleVisualizationsResponse {
  sample_id: string;
  dimensions: {
    height: number;
    width: number;
    bands: number;
  };
  bands_nm: {
    rgb: [number, number, number];
    cir: [number, number, number];
  };
  images: {
    rgb: string;
    cir: string;
    conservative_mask: string;
    inclusive_mask: string;
    comparison_overlay: string;
  };
  legend: MaskLegendItem[];
}

export interface IndexStatistics {
  valid_pixels: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  max: number | null;
}

export interface VegetationIndexItem {
  name: string;
  formula: string;
  status: string;
  selected_wavelengths: string;
  plain_explanation: string;
  heatmap_image: string | null;
  statistics: IndexStatistics | null;
}

export interface SampleIndicesResponse {
  sample_id: string;
  scope: IndexScope;
  tolerance_nm: number;
  savi_l: number;
  indices: VegetationIndexItem[];
  unavailable_indices: Array<{
    name: string;
    reason: string;
  }>;
  disclaimer: string;
}

export interface SegmentationSummary {
  total_pixels: number;
  conservative_leaf_total_pixels: number;
  conservative_leaf_total_pct: number;
  inclusive_leaf_total_pixels: number;
  inclusive_leaf_total_pct: number;
  recovered_extension_pixels: number;
  recovered_pct_of_conservative: number;
  recovered_interior_holes: number;
  recovered_exterior_margins: number;
  internal_shadow_pixels: number;
  internal_shadow_pct: number;
  specular_glare_pixels: number;
  glare_pct_within_leaf: number;
  uncertain_conservative_pixels: number;
  uncertain_inclusive_pixels: number;
  calibration_puck_pixels: number;
  background_pixels: number;
}

export interface SegmentationComparisonRow {
  "Class / Summary Group": string;
  "Conservative (px)": number;
  "Conservative (%)": number;
  "Inclusive (px)": number;
  "Inclusive (%)": number;
  "Delta (Inc - Cons px)": number;
  "Delta (% pts)": number;
}

export interface SampleSegmentationResponse {
  sample_id: string;
  summary: SegmentationSummary;
  comparison_rows: SegmentationComparisonRow[];
  explanations: {
    conservative_vs_inclusive: string;
    uncertain_vs_internal_shadow: string;
  };
}

export interface SpectrumRequestPayload {
  mode: "single_pixel" | "region";
  col?: number;
  row?: number;
  col_start?: number;
  col_end?: number;
  row_start?: number;
  row_end?: number;
}

export interface SpectrumResponse {
  sample_id: string;
  mode: "single_pixel" | "region";
  bounds: {
    row_start: number;
    row_end: number;
    col_start: number;
    col_end: number;
  };
  pixel_count: number;
  finite_pixel_count: number;
  wavelength_unit: string;
  wavelengths: number[];
  mean_spectrum: number[];
  std_spectrum: number[];
  q25_spectrum: number[];
  q75_spectrum: number[];
  max_reflectance: number;
  min_reflectance: number;
  has_gt_one: boolean;
  class_breakdown: Record<string, number>;
  edge_flags: {
    blue_edge_lt_nm: number;
    nir_edge_ge_nm: number;
  };
}

export interface UavFlightListItem {
  flight_id: string;
  display_name: string;
  dat_filename: string;
  hdr_filename: string;
  nav_txt_filename: string | null;
  dat_size_mb: number;
}

export interface UavFlightsListResponse {
  dataset_root: string;
  dataset_doi: string;
  repository_url: string;
  license: string;
  available: boolean;
  flights: UavFlightListItem[];
  gnss_ground_points: Array<{
    label: string;
    lon: number;
    lat: number;
    alt_m: number;
  }>;
}

export interface UavUtmBounds {
  west_easting_m: number;
  east_easting_m: number;
  north_northing_m: number;
  south_northing_m: number;
  width_m: number;
  height_m: number;
}

export interface UavFlightAnalysisResponse {
  flight_id: string;
  display_name: string;
  metadata: {
    dimensions: {
      height: number;
      width: number;
      bands: number;
    };
    dtype: string;
    interleave: string;
    radiometric_status: string;
    is_radiometric_reflectance: boolean;
    spectral_quantity_label: string;
    wavelength_range_nm: [number, number];
    wavelength_units_reported: string;
    sensor_description: string;
    acquisition_date: string | null;
    acquisition_start_time: string | null;
    valid_swath_pixels: number;
    total_raster_pixels: number;
    footprint_coverage_pct: number;
  };
  geospatial: {
    available: boolean;
    projection: string | null;
    utm_zone: number | null;
    hemisphere: string | null;
    datum: string | null;
    pixel_size_m: [number, number] | null;
    full_extent_utm: UavUtmBounds | null;
    navigation_track: {
      source_file: string;
      line_records: number;
      lat_min: number;
      lat_max: number;
      lon_min: number;
      lon_max: number;
      altitude_min_m: number;
      altitude_max_m: number;
      mean_heading_deg: number;
      coordinate_system: string;
    } | null;
    orthomosaic_note: string;
  };
  bands_nm: {
    rgb: [number, number, number];
    cir: [number, number, number];
  };
  images: {
    rgb: string;
    cir: string;
    canopy_condition: string | null;
  };
  canopy_condition_legend: MaskLegendItem[];
  indices: VegetationIndexItem[];
  unavailable_indices: Array<{
    name: string;
    reason: string;
  }>;
  disclaimer: string;
}

export interface UavRegionResponse {
  flight_id: string;
  bounds_pixels: {
    row_start: number;
    row_end: number;
    col_start: number;
    col_end: number;
  };
  utm_bounds: UavUtmBounds | null;
  total_pixels: number;
  valid_swath_pixels: number;
  wavelength_unit: string;
  wavelengths: number[];
  spectral_quantity: string;
  mean_spectrum: number[];
  std_spectrum: number[];
  q25_spectrum: number[];
  q75_spectrum: number[];
  regional_indices: Record<
    string,
    {
      mean: number;
      median: number;
      std: number;
      q25: number;
      q75: number;
    }
  >;
  condition_breakdown: Record<
    string,
    {
      label: string;
      pixels: number;
      pct_of_valid: number;
      color: string;
    }
  >;
}

export interface ExperimentalStatusResponse {
  pearl_millet_water_stress: {
    status: string;
    dataset_name: string;
    repository_url: string;
    sensor: string;
    classes_documented: string[];
    blocker_reason: string;
    scientific_policy: string;
  };
  potato_disease_dl: {
    available: boolean;
    model_artifact_path: string;
    dataset_root: string;
    metadata: {
      model_id: string;
      crop: string;
      dataset_title: string;
      dataset_doi: string;
      license: string;
      classes: string[];
      class_descriptions: Record<string, string>;
      wavelengths_nm: number[];
      feature_count: number;
      architecture: {
        primary_model: string;
        comparison_baseline: string;
        task_formulation: string;
      };
      split_protocol: {
        method: string;
        train_folds: string[];
        val_fold: string;
        test_fold: string;
        tile_counts: Record<string, number>;
        box_class_distribution: Record<string, Record<string, number>>;
        total_tiles: number;
        total_boxes: number;
      };
      evaluation: Record<
        string,
        {
          accuracy: number;
          balanced_accuracy: number;
          macro_f1: number;
          weighted_f1: number;
          confusion_matrix: number[][];
          per_class: Record<string, { precision: number; recall: number; f1_score: number; support: number }>;
          sample_count: number;
        }
      >;
      limitations: string[];
    } | null;
    heldout_test_tiles: Array<{
      fold: string;
      tile_id: string;
      box_counts: Record<string, number>;
    }>;
  };
}

export interface PotatoBoxPrediction {
  box_index: number;
  bbox_norm: [number, number, number, number];
  valid_pixels: number;
  true_class: string;
  predicted_class: string;
  correct: boolean;
  probabilities: Record<string, number>;
  median_20b_spectrum: number[];
}

export interface PotatoPredictResponse {
  fold: string;
  tile_id: string;
  model_used: string;
  wavelengths_nm: number[];
  tile_image: string;
  total_evaluated_boxes: number;
  tile_accuracy: number;
  boxes: PotatoBoxPrediction[];
  disclaimer: string;
}
