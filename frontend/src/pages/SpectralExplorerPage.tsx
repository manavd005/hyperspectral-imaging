import React, { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { InteractiveImageSelector } from "../components/InteractiveImageSelector";
import { SamplePageSkeleton } from "../components/SkeletonLoaders";
import { SpectralChart } from "../components/SpectralChart";
import { useToast } from "../components/ToastProvider";
import { apiClient } from "../api/client";
import type { SampleVisualizationsResponse, SpectrumResponse } from "../types/api";

interface SpectralExplorerPageProps {
  sampleId: string;
  visualizations: SampleVisualizationsResponse | null;
  loadingVis: boolean;
  visError: string | null;
}

export const SpectralExplorerPage: React.FC<SpectralExplorerPageProps> = ({
  sampleId,
  visualizations,
  loadingVis,
  visError,
}) => {
  const { pushToast } = useToast();
  const [mode, setMode] = useState<"single_pixel" | "region">("single_pixel");
  const [pixelCol, setPixelCol] = useState<number>(256);
  const [pixelRow, setPixelRow] = useState<number>(256);
  const [colStart, setColStart] = useState<number>(210);
  const [colEnd, setColEnd] = useState<number>(260);
  const [rowStart, setRowStart] = useState<number>(210);
  const [rowEnd, setRowEnd] = useState<number>(260);

  const [spectrum, setSpectrum] = useState<SpectrumResponse | null>(null);
  const [loadingSpec, setLoadingSpec] = useState<boolean>(false);
  const [specError, setSpecError] = useState<string | null>(null);

  const imgW = visualizations?.dimensions.width ?? 512;
  const imgH = visualizations?.dimensions.height ?? 512;

  const fetchSpectrum = async (
    targetMode: "single_pixel" | "region",
    c: number,
    r: number,
    c0: number,
    c1: number,
    r0: number,
    r1: number,
  ) => {
    setLoadingSpec(true);
    setSpecError(null);
    try {
      const payload =
        targetMode === "single_pixel"
          ? { mode: "single_pixel" as const, col: c, row: r }
          : { mode: "region" as const, col_start: c0, col_end: c1, row_start: r0, row_end: r1 };
      const res = await apiClient.extractSpectrum(sampleId, payload);
      setSpectrum(res);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to extract reflectance curve.";
      setSpecError(msg);
      pushToast("error", "Spectral Extraction Failed", msg);
    } finally {
      setLoadingSpec(false);
    }
  };

  useEffect(() => {
    if (!visualizations) return;
    const safeCol = Math.min(visualizations.dimensions.width - 1, pixelCol);
    const safeRow = Math.min(visualizations.dimensions.height - 1, pixelRow);
    const safeC1 = Math.min(visualizations.dimensions.width, Math.max(colStart + 1, colEnd));
    const safeR1 = Math.min(visualizations.dimensions.height, Math.max(rowStart + 1, rowEnd));
    fetchSpectrum(mode, safeCol, safeRow, colStart, safeC1, rowStart, safeR1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sampleId, visualizations?.sample_id]);

  if (visError) {
    return (
      <div className="rounded-2xl border border-red-300 bg-red-50 p-7 text-[16px] text-red-950">
        <div className="font-bold text-[20px]">Unable to Load Spectral Explorer</div>
        <p className="mt-2 text-[15.5px]">{visError}</p>
      </div>
    );
  }

  if (loadingVis || !visualizations) {
    return <SamplePageSkeleton />;
  }

  return (
    <div className="space-y-9">
      {/* Header & Mode Selector */}
      <section className="surface-card p-7 lg:p-8 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
            Spectral Reflectance Explorer &mdash; {sampleId}
          </h2>
          <p className="text-[16px] text-stone-600 mt-2">
            Inspect raw unclipped reflectance across all 204 calibrated Specim IQ wavelength bands.
          </p>
        </div>

        <div className="flex items-center gap-2 bg-stone-100 p-1.5 rounded-2xl border border-stone-200">
          <button
            type="button"
            onClick={() => {
              setMode("single_pixel");
              fetchSpectrum("single_pixel", pixelCol, pixelRow, colStart, colEnd, rowStart, rowEnd);
            }}
            className={`px-4 py-2.5 rounded-xl text-[15px] font-semibold transition-all duration-150 ${
              mode === "single_pixel" ? "bg-[#2d6a4f] text-white shadow-xs" : "text-stone-700 hover:bg-white"
            }`}
          >
            Single Pixel
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("region");
              fetchSpectrum("region", pixelCol, pixelRow, colStart, colEnd, rowStart, rowEnd);
            }}
            className={`px-4 py-2.5 rounded-xl text-[15px] font-semibold transition-all duration-150 ${
              mode === "region" ? "bg-[#2d6a4f] text-white shadow-xs" : "text-stone-700 hover:bg-white"
            }`}
          >
            Rectangular ROI
          </button>
        </div>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-7 items-start">
        {/* Left: Interactive Coordinate Picker */}
        <section className="xl:col-span-5 surface-card p-7 space-y-5">
          <InteractiveImageSelector
            rgbDataUrl={visualizations.images.rgb}
            imageWidth={imgW}
            imageHeight={imgH}
            mode={mode}
            pixelCol={pixelCol}
            pixelRow={pixelRow}
            roiCols={[colStart, colEnd]}
            roiRows={[rowStart, rowEnd]}
            onSelectPixel={(c, r) => {
              setPixelCol(c);
              setPixelRow(r);
              fetchSpectrum("single_pixel", c, r, colStart, colEnd, rowStart, rowEnd);
            }}
            onSelectRegion={(c0, c1, r0, r1) => {
              setColStart(c0);
              setColEnd(c1);
              setRowStart(r0);
              setRowEnd(r1);
              fetchSpectrum("region", pixelCol, pixelRow, c0, c1, r0, r1);
            }}
          />

          <div className="pt-4 border-t border-stone-200/80 space-y-4 text-[15px]">
            {mode === "single_pixel" ? (
              <div className="grid grid-cols-2 gap-4">
                <label className="block">
                  <span className="text-stone-700 font-semibold">Column X (0&ndash;{imgW - 1})</span>
                  <input
                    type="number"
                    min={0}
                    max={imgW - 1}
                    value={pixelCol}
                    onChange={(e) => setPixelCol(Math.max(0, Math.min(imgW - 1, Number(e.target.value))))}
                    className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                  />
                </label>
                <label className="block">
                  <span className="text-stone-700 font-semibold">Row Y (0&ndash;{imgH - 1})</span>
                  <input
                    type="number"
                    min={0}
                    max={imgH - 1}
                    value={pixelRow}
                    onChange={(e) => setPixelRow(Math.max(0, Math.min(imgH - 1, Number(e.target.value))))}
                    className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                  />
                </label>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-4">
                <label className="block">
                  <span className="text-stone-700 font-semibold">Col Start</span>
                  <input
                    type="number"
                    min={0}
                    max={imgW - 2}
                    value={colStart}
                    onChange={(e) => setColStart(Math.max(0, Math.min(colEnd - 1, Number(e.target.value))))}
                    className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                  />
                </label>
                <label className="block">
                  <span className="text-stone-700 font-semibold">Col End</span>
                  <input
                    type="number"
                    min={1}
                    max={imgW}
                    value={colEnd}
                    onChange={(e) => setColEnd(Math.max(colStart + 1, Math.min(imgW, Number(e.target.value))))}
                    className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                  />
                </label>
                <label className="block">
                  <span className="text-stone-700 font-semibold">Row Start</span>
                  <input
                    type="number"
                    min={0}
                    max={imgH - 2}
                    value={rowStart}
                    onChange={(e) => setRowStart(Math.max(0, Math.min(rowEnd - 1, Number(e.target.value))))}
                    className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                  />
                </label>
                <label className="block">
                  <span className="text-stone-700 font-semibold">Row End</span>
                  <input
                    type="number"
                    min={1}
                    max={imgH}
                    value={rowEnd}
                    onChange={(e) => setRowEnd(Math.max(rowStart + 1, Math.min(imgH, Number(e.target.value))))}
                    className="mt-1.5 w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-3.5 py-2.5 font-mono text-[15px]"
                  />
                </label>
              </div>
            )}

            <button
              type="button"
              disabled={loadingSpec}
              onClick={() => fetchSpectrum(mode, pixelCol, pixelRow, colStart, colEnd, rowStart, rowEnd)}
              className="w-full py-3.5 px-5 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] disabled:bg-[#2d6a4f]/65 text-white font-semibold text-[16px] shadow-xs transition-colors inline-flex items-center justify-center gap-2"
            >
              {loadingSpec && <Loader2 className="w-4 h-4 animate-spin" />}
              Extract Reflectance Spectrum
            </button>
          </div>
        </section>

        {/* Right: Spectral Plot & Selected Pixel Metadata */}
        <section className="xl:col-span-7 space-y-6">
          <div className="surface-card p-7">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h3 className="text-[21px] font-bold text-stone-950">
                {mode === "single_pixel"
                  ? `Single-Pixel Spectrum (col=${pixelCol}, row=${pixelRow})`
                  : `Region Average Spectrum (cols ${colStart}–${colEnd}, rows ${rowStart}–${rowEnd})`}
              </h3>
              {loadingSpec && (
                <span className="inline-flex items-center gap-2 text-[14.5px] text-[#2d6a4f] font-semibold">
                  <Loader2 className="w-4 h-4 animate-spin" /> Updating curve...
                </span>
              )}
            </div>

            {specError ? (
              <div className="rounded-xl bg-red-50 border border-red-200 p-5 text-[15px] text-red-900">{specError}</div>
            ) : spectrum ? (
              <SpectralChart data={spectrum} />
            ) : (
              <div className="h-80 rounded-xl skeleton-shimmer" />
            )}
          </div>

          {spectrum && !specError && (
            <div className="surface-card p-7 space-y-6">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 tabular-nums">
                <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13.5px] font-medium text-stone-500">Finite Pixels</div>
                  <div className="font-mono text-[18px] font-bold text-stone-950 mt-1">
                    {spectrum.finite_pixel_count.toLocaleString()} / {spectrum.pixel_count.toLocaleString()}
                  </div>
                </div>
                <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13.5px] font-medium text-stone-500">Min Reflectance</div>
                  <div className="font-mono text-[18px] font-bold text-stone-950 mt-1">
                    {spectrum.min_reflectance.toFixed(4)}
                  </div>
                </div>
                <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13.5px] font-medium text-stone-500">Max Reflectance</div>
                  <div className="font-mono text-[18px] font-bold text-stone-950 mt-1">
                    {spectrum.max_reflectance.toFixed(4)}
                  </div>
                </div>
                <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13.5px] font-medium text-stone-500">Reflectance &gt; 1.0</div>
                  <div className="text-[18px] font-bold text-stone-950 mt-1">
                    {spectrum.has_gt_one ? "Yes (unclipped)" : "No"}
                  </div>
                </div>
              </div>

              <div>
                <div className="text-[15.5px] font-bold text-stone-800 mb-3">
                  Segmentation Class Composition in Selection
                </div>
                <div className="flex flex-wrap gap-2.5">
                  {Object.entries(spectrum.class_breakdown).map(([clsName, pxCount]) => (
                    <span
                      key={clsName}
                      className="px-4 py-2 rounded-xl bg-[#eef5f0] border border-[#cfe0d5] text-[14.5px] text-[#1b4332] font-semibold tabular-nums"
                    >
                      {clsName.replaceAll("_", " ")}: {pxCount.toLocaleString()} px
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
