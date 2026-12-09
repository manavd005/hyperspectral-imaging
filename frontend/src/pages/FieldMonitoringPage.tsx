import React, { useEffect, useState } from "react";
import { Compass, Info, Loader2, MapPin } from "lucide-react";
import { apiClient } from "../api/client";
import { AnimatedMetricValue } from "../components/AnimatedMetricValue";
import { InteractiveImageSelector } from "../components/InteractiveImageSelector";
import { SamplePageSkeleton } from "../components/SkeletonLoaders";
import { SpectralChart } from "../components/SpectralChart";
import { useToast } from "../components/ToastProvider";
import { ZoomableImage } from "../components/ZoomableImage";
import type {
  SpectrumResponse,
  UavFlightAnalysisResponse,
  UavFlightsListResponse,
  UavRegionResponse,
} from "../types/api";

interface FieldMonitoringPageProps {
  uavCatalog: UavFlightsListResponse | null;
  selectedFlightId: string;
  analysis: UavFlightAnalysisResponse | null;
  loading: boolean;
  error: string | null;
}

export const FieldMonitoringPage: React.FC<FieldMonitoringPageProps> = ({
  uavCatalog,
  selectedFlightId,
  analysis,
  loading,
  error,
}) => {
  const { pushToast } = useToast();
  const [colStart, setColStart] = useState<number>(850);
  const [colEnd, setColEnd] = useState<number>(1350);
  const [rowStart, setRowStart] = useState<number>(950);
  const [rowEnd, setRowEnd] = useState<number>(1450);

  const [regionData, setRegionData] = useState<UavRegionResponse | null>(null);
  const [loadingRegion, setLoadingRegion] = useState<boolean>(false);
  const [regionError, setRegionError] = useState<string | null>(null);

  const fetchRegion = async (c0: number, c1: number, r0: number, r1: number) => {
    if (!selectedFlightId) return;
    setLoadingRegion(true);
    setRegionError(null);
    try {
      const res = await apiClient.extractUavRegion(selectedFlightId, {
        mode: "region",
        col_start: c0,
        col_end: c1,
        row_start: r0,
        row_end: r1,
      });
      setRegionData(res);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to extract UAV region statistics.";
      setRegionError(msg);
      pushToast("error", "UAV Region Extraction Failed", msg);
    } finally {
      setLoadingRegion(false);
    }
  };

  useEffect(() => {
    if (!analysis || !selectedFlightId) return;
    const w = analysis.metadata.dimensions.width;
    const h = analysis.metadata.dimensions.height;
    const defC0 = Math.floor(w * 0.36);
    const defC1 = Math.min(w, Math.floor(w * 0.56));
    const defR0 = Math.floor(h * 0.36);
    const defR1 = Math.min(h, Math.floor(h * 0.56));
    setColStart(defC0);
    setColEnd(defC1);
    setRowStart(defR0);
    setRowEnd(defR1);
    fetchRegion(defC0, defC1, defR0, defR1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis?.flight_id, selectedFlightId]);

  if (uavCatalog && !uavCatalog.available) {
    return (
      <div className="rounded-2xl bg-amber-50 border border-amber-200 p-7 text-[16px] text-amber-950 space-y-2.5">
        <div className="font-bold text-[20px]">No Local UAV Flight-Line Dataset Detected</div>
        <p className="text-[15.5px]">
          Place an ENVI flight-line dataset (matching <code>.hdr</code> + <code>.dat</code> + optional <code>.txt</code>) under{" "}
          <code>{uavCatalog.dataset_root}</code> to enable aerial field monitoring.
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-2xl border border-red-300 bg-red-50 p-7 text-[16px] text-red-950">
        <div className="font-bold text-[20px]">Unable to Load UAV Field Monitoring</div>
        <p className="mt-2 text-[15.5px]">{error}</p>
      </div>
    );
  }

  if (loading || !analysis) {
    return <SamplePageSkeleton />;
  }

  const m = analysis.metadata;
  const g = analysis.geospatial;

  const chartSpectrumPayload: SpectrumResponse | null = regionData
    ? {
        sample_id: regionData.flight_id,
        mode: "region",
        bounds: regionData.bounds_pixels,
        pixel_count: regionData.total_pixels,
        finite_pixel_count: regionData.valid_swath_pixels,
        wavelength_unit: regionData.wavelength_unit,
        wavelengths: regionData.wavelengths,
        mean_spectrum: regionData.mean_spectrum,
        std_spectrum: regionData.std_spectrum,
        q25_spectrum: regionData.q25_spectrum,
        q75_spectrum: regionData.q75_spectrum,
        max_reflectance: Math.max(...regionData.mean_spectrum),
        min_reflectance: Math.min(...regionData.mean_spectrum),
        has_gt_one: false,
        class_breakdown: {},
        edge_flags: { blue_edge_lt_nm: 406.0, nir_edge_ge_nm: 985.0 },
      }
    : null;

  return (
    <div className="space-y-9">
      {/* Header & Geospatial KPI Cards */}
      <section className="surface-card p-7 lg:p-8 space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-stone-200/80 pb-6">
          <div>
            <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-[#eef5f0] text-[#1b4332] text-[14px] font-semibold border border-[#cfe0d5] mb-3">
              <Compass className="w-4 h-4" /> UAVINE Korinthos Vineyard &bull; DOI:{" "}
              {uavCatalog?.dataset_doi ?? "10.5281/zenodo.24440224"}
            </div>
            <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
              Aerial Field Monitoring &mdash; {analysis.display_name}
            </h2>
            <p className="text-[16px] text-stone-600 mt-2 tabular-nums">
              {m.sensor_description} &bull; Acquired {m.acquisition_date ?? "2023-07-11"} &bull; {m.dimensions.height}&times;
              {m.dimensions.width} px &times; {m.dimensions.bands} bands ({m.wavelength_range_nm[0]}&ndash;
              {m.wavelength_range_nm[1]} nm)
            </p>
          </div>
          <span className="px-4 py-1.5 rounded-full bg-amber-50 text-amber-950 text-[14.5px] font-semibold border border-amber-200">
            {m.radiometric_status}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5 tabular-nums">
          <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[13.5px] font-semibold text-stone-500 uppercase tracking-wider">
              Ground Resolution (GSD)
            </div>
            <div className="mt-2 text-[30px] font-bold text-stone-950 leading-none">
              {g.pixel_size_m ? (
                <AnimatedMetricValue value={g.pixel_size_m[0] * 100} decimals={0} suffix=" cm / px" />
              ) : (
                "Unknown"
              )}
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {g.available ? `${g.projection} Zone ${g.utm_zone}${g.hemisphere} (${g.datum})` : "Unprojected"}
            </div>
          </div>

          <div className="kpi-card p-6 rounded-2xl bg-[#f1f6f2] border border-[#cfe0d5]">
            <div className="text-[13.5px] font-semibold text-[#1b4332] uppercase tracking-wider">
              Verified Swath Footprint
            </div>
            <div className="mt-2 text-[30px] font-bold text-[#1b4332] leading-none">
              <AnimatedMetricValue value={m.footprint_coverage_pct} decimals={1} suffix="%" />
            </div>
            <div className="mt-2 text-[14.5px] font-mono text-[#2d6a4f]">
              {m.valid_swath_pixels.toLocaleString()} valid px
            </div>
          </div>

          <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[13.5px] font-semibold text-stone-500 uppercase tracking-wider">Flight Extent (UTM)</div>
            <div className="mt-2 text-[30px] font-bold text-stone-950 leading-none">
              {g.full_extent_utm ? `${g.full_extent_utm.width_m} × ${g.full_extent_utm.height_m} m` : "N/A"}
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {g.navigation_track
                ? `Alt ${g.navigation_track.altitude_min_m}–${g.navigation_track.altitude_max_m} m • Hdg ${g.navigation_track.mean_heading_deg}°`
                : "Single georectified swath"}
            </div>
          </div>

          <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[13.5px] font-semibold text-stone-500 uppercase tracking-wider">Spectral Grid</div>
            <div className="mt-2 text-[30px] font-bold text-stone-950 leading-none">
              <AnimatedMetricValue value={m.dimensions.bands} suffix=" Bands" />
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {m.wavelength_range_nm[0]}&ndash;{m.wavelength_range_nm[1]} nm ({m.interleave})
            </div>
          </div>
        </div>

        <div className="rounded-xl bg-amber-50 border border-amber-200 px-5 py-4 text-[15px] text-amber-950 flex items-start gap-3">
          <Info className="w-5 h-5 shrink-0 mt-0.5 text-amber-700" />
          <div className="space-y-1 leading-relaxed">
            <div>{analysis.disclaimer}</div>
            <div className="text-[14px] text-amber-900">{g.orthomosaic_note}</div>
          </div>
        </div>
      </section>

      {/* Aerial RGB & CIR Imagery */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">1. Aerial True-Color RGB</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Vineyard rows and bare inter-row soil rendered from bands near{" "}
            {analysis.bands_nm.rgb.map((b) => b.toFixed(0)).join(" / ")} nm (dark margins are zero-padded swath borders).
          </p>
          <ZoomableImage
            src={analysis.images.rgb}
            alt="Aerial RGB vineyard flight line"
            title={`${analysis.display_name} — Aerial True-Color RGB`}
            subtitle={`Bands ${analysis.bands_nm.rgb.map((b) => b.toFixed(0)).join(" / ")} nm`}
          />
        </div>

        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">2. Color Infrared (CIR) False-Color</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Maps near-infrared ({analysis.bands_nm.cir[0].toFixed(0)} nm) to red so active canopy foliage stands out sharply against earth and paths.
          </p>
          <ZoomableImage
            src={analysis.images.cir}
            alt="Aerial CIR false-color vineyard flight line"
            title={`${analysis.display_name} — Color Infrared (CIR)`}
            subtitle={`Bands ${analysis.bands_nm.cir.map((b) => b.toFixed(0)).join(" / ")} nm`}
          />
        </div>
      </section>

      {/* Canopy Condition Tier Map & Legend */}
      {analysis.images.canopy_condition && (
        <section className="surface-card p-7 lg:p-8 grid grid-cols-1 lg:grid-cols-12 gap-7 items-start">
          <div className="lg:col-span-7">
            <h3 className="text-[24px] font-bold text-stone-950">3. Spatial Canopy Condition Map (Optical NDVI Tiers)</h3>
            <p className="text-[16px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
              Groups valid swath pixels by optical greenness strength to separate bare soil, sparse edges, moderate vine rows, and dense canopy foliage.
            </p>
            <ZoomableImage
              src={analysis.images.canopy_condition}
              alt="Spatial NDVI canopy condition map"
              title={`${analysis.display_name} — Spatial Canopy Condition Map`}
              subtitle="Optical NDVI tiers across verified swath footprint"
            />
          </div>

          <div className="lg:col-span-5 space-y-4">
            <h4 className="text-[20px] font-bold text-stone-950">Canopy Condition Legend</h4>
            <p className="text-[15px] text-stone-600 leading-relaxed">
              Thresholds reflect optical greenness contrast only; they do not confirm stress causes or disease presence.
            </p>
            <div className="space-y-3 pt-1">
              {analysis.canopy_condition_legend.map((item) => (
                <div key={item.id} className="flex items-start gap-3.5 p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <span
                    className="w-4.5 h-4.5 rounded shrink-0 mt-1 border border-black/20"
                    style={{ backgroundColor: item.color }}
                  />
                  <div>
                    <div className="text-[15.5px] font-bold text-stone-950">{item.label}</div>
                    <div className="text-[14px] text-stone-600 mt-0.5 leading-relaxed">{item.description}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Wavelength-Supported Vegetation Index Maps */}
      <section className="space-y-6">
        <div className="surface-card p-7 lg:p-8">
          <h3 className="text-[26px] font-bold text-stone-950 tracking-tight">4. Aerial Vegetation Index Heatmaps</h3>
          <p className="text-[16px] text-stone-600 mt-1.5 tabular-nums">
            Calculated across all {m.valid_swath_pixels.toLocaleString()} imaged swath pixels using exact Specim AFX-10 bands.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {analysis.indices
            .filter((idx) => idx.status === "Available")
            .map((item) => {
              const s = item.statistics;
              const fmt = (v: number | null | undefined) => (v === null || v === undefined ? "N/A" : v.toFixed(4));
              return (
                <article key={item.name} className="surface-card p-7 flex flex-col">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h4 className="text-[22px] font-bold text-stone-950">{item.name}</h4>
                      <div className="text-[14px] font-mono text-stone-500 mt-0.5">{item.selected_wavelengths}</div>
                    </div>
                    <span className="px-3.5 py-1 rounded-lg bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5] text-[13.5px] font-semibold">
                      Available
                    </span>
                  </div>
                  <p className="mt-3.5 text-[16px] text-stone-700 leading-relaxed">{item.plain_explanation}</p>
                  {item.heatmap_image && (
                    <div className="mt-5">
                      <ZoomableImage
                        src={item.heatmap_image}
                        alt={`${item.name} aerial heatmap`}
                        title={`${analysis.display_name} — ${item.name} Aerial Heatmap`}
                        subtitle={item.selected_wavelengths}
                        className="w-full h-auto block rounded-xl border border-stone-200 bg-white"
                      />
                    </div>
                  )}
                  <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-3.5 tabular-nums">
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] text-stone-500">Mean</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">{fmt(s?.mean)}</div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] text-stone-500">Median</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">{fmt(s?.median)}</div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] text-stone-500">Std Dev</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">{fmt(s?.std)}</div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] text-stone-500">Swath px</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">
                        {s ? s.valid_pixels.toLocaleString() : "0"}
                      </div>
                    </div>
                  </div>
                </article>
              );
            })}
        </div>

        {analysis.unavailable_indices.length > 0 && (
          <div className="surface-card p-7 space-y-2.5">
            <h4 className="text-[20px] font-bold text-stone-950">Intentionally Excluded Indices (Scientific Safeguards)</h4>
            {analysis.unavailable_indices.map((u) => (
              <p key={u.name} className="text-[16px] text-stone-700 leading-relaxed">
                <strong className="text-stone-950">{u.name}:</strong> {u.reason}
              </p>
            ))}
          </div>
        )}
      </section>

      {/* Interactive Field Region Explorer */}
      <section className="surface-card p-7 lg:p-8 space-y-6">
        <div>
          <h3 className="text-[26px] font-bold text-stone-950 tracking-tight">
            5. Interactive Field Region Selection &amp; Regional Statistics
          </h3>
          <p className="text-[16px] text-stone-600 mt-1.5">
            Drag a box inside the imaged flight strip to inspect its UTM coordinates, canopy tier breakdown, regional index means, and 224-band radiance signature.
          </p>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-7 items-start">
          <div className="xl:col-span-5 space-y-4">
            <InteractiveImageSelector
              rgbDataUrl={analysis.images.rgb}
              imageWidth={m.dimensions.width}
              imageHeight={m.dimensions.height}
              mode="region"
              pixelCol={Math.round((colStart + colEnd) / 2)}
              pixelRow={Math.round((rowStart + rowEnd) / 2)}
              roiCols={[colStart, colEnd]}
              roiRows={[rowStart, rowEnd]}
              onSelectPixel={() => {}}
              onSelectRegion={(c0, c1, r0, r1) => {
                setColStart(c0);
                setColEnd(c1);
                setRowStart(r0);
                setRowEnd(r1);
                fetchRegion(c0, c1, r0, r1);
              }}
            />

            <div className="grid grid-cols-2 gap-4 text-[15px] pt-2">
              <label className="block">
                <span className="text-stone-700 font-semibold">Col Start (0&ndash;{m.dimensions.width - 2})</span>
                <input
                  type="number"
                  value={colStart}
                  onChange={(e) => setColStart(Math.max(0, Math.min(colEnd - 1, Number(e.target.value))))}
                  className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                />
              </label>
              <label className="block">
                <span className="text-stone-700 font-semibold">Col End</span>
                <input
                  type="number"
                  value={colEnd}
                  onChange={(e) => setColEnd(Math.max(colStart + 1, Math.min(m.dimensions.width, Number(e.target.value))))}
                  className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                />
              </label>
              <label className="block">
                <span className="text-stone-700 font-semibold">Row Start (0&ndash;{m.dimensions.height - 2})</span>
                <input
                  type="number"
                  value={rowStart}
                  onChange={(e) => setRowStart(Math.max(0, Math.min(rowEnd - 1, Number(e.target.value))))}
                  className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                />
              </label>
              <label className="block">
                <span className="text-stone-700 font-semibold">Row End</span>
                <input
                  type="number"
                  value={rowEnd}
                  onChange={(e) => setRowEnd(Math.max(rowStart + 1, Math.min(m.dimensions.height, Number(e.target.value))))}
                  className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                />
              </label>
            </div>

            <button
              type="button"
              disabled={loadingRegion}
              onClick={() => fetchRegion(colStart, colEnd, rowStart, rowEnd)}
              className="w-full py-3.5 px-5 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] disabled:bg-[#2d6a4f]/65 text-white font-semibold text-[16px] shadow-xs transition-colors inline-flex items-center justify-center gap-2"
            >
              {loadingRegion && <Loader2 className="w-4 h-4 animate-spin" />}
              Compute Field Region Statistics
            </button>
          </div>

          <div className="xl:col-span-7 space-y-5">
            {regionError && (
              <div className="rounded-xl bg-red-50 border border-red-200 p-5 text-[15px] text-red-900">{regionError}</div>
            )}

            {loadingRegion && (
              <div className="inline-flex items-center gap-2 text-[15px] text-[#2d6a4f] font-semibold">
                <Loader2 className="w-4 h-4 animate-spin" /> Extracting regional spectra and UTM statistics...
              </div>
            )}

            {regionData && !regionError && (
              <>
                <div className="p-5 rounded-xl bg-[#fafaf8] border border-stone-200 space-y-2.5">
                  <div className="flex items-center justify-between flex-wrap gap-2">
                    <span className="inline-flex items-center gap-2 text-[18px] font-bold text-stone-950">
                      <MapPin className="w-5 h-5 text-[#2d6a4f]" /> Selected Vineyard Patch
                    </span>
                    <span className="font-mono text-[14.5px] text-stone-700 tabular-nums">
                      {regionData.valid_swath_pixels.toLocaleString()} valid px / {regionData.total_pixels.toLocaleString()} box px
                    </span>
                  </div>
                  {regionData.utm_bounds ? (
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-[14.5px] font-mono text-stone-800 pt-1 tabular-nums">
                      <div>
                        Easting: {regionData.utm_bounds.west_easting_m.toFixed(2)}&ndash;{regionData.utm_bounds.east_easting_m.toFixed(2)} m
                      </div>
                      <div>
                        Northing: {regionData.utm_bounds.south_northing_m.toFixed(2)}&ndash;{regionData.utm_bounds.north_northing_m.toFixed(2)} m
                      </div>
                      <div>
                        Area: <strong>{regionData.utm_bounds.width_m} &times; {regionData.utm_bounds.height_m} m</strong>
                      </div>
                    </div>
                  ) : (
                    <div className="text-[15px] text-stone-500">UTM map projection unavailable in header.</div>
                  )}
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5 tabular-nums">
                  {Object.entries(regionData.regional_indices).map(([name, st]) => (
                    <div key={name} className="kpi-card p-4.5 rounded-xl bg-[#eef5f0] border border-[#cfe0d5]">
                      <div className="text-[13.5px] font-semibold text-[#1b4332]">{name} (Mean)</div>
                      <div className="text-[22px] font-mono font-bold text-stone-950 mt-0.5">{st.mean.toFixed(4)}</div>
                      <div className="text-[13.5px] text-stone-600 mt-0.5">Med {st.median.toFixed(3)}</div>
                    </div>
                  ))}
                </div>

                <div>
                  <div className="text-[15.5px] font-bold text-stone-800 mb-3">Canopy Greenness Breakdown Inside ROI</div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                    {Object.entries(regionData.condition_breakdown).map(([k, item]) => (
                      <div
                        key={k}
                        className="flex items-center justify-between gap-2 px-4 py-3 rounded-xl bg-[#fafaf8] border border-stone-200 text-[15px]"
                      >
                        <span className="flex items-center gap-2.5 font-medium text-stone-800">
                          <span className="w-4 h-4 rounded-sm shrink-0" style={{ backgroundColor: item.color }} />
                          {item.label}
                        </span>
                        <span className="font-mono font-bold text-stone-950 tabular-nums">{item.pct_of_valid.toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>

                {chartSpectrumPayload && (
                  <SpectralChart
                    data={chartSpectrumPayload}
                    yAxisLabel="Scaled At-Sensor Radiance"
                    showReflectanceThreshold={false}
                    sensorBandDescription={`Specim AFX-10 ${regionData.wavelengths.length} calibrated bands`}
                  />
                )}
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
