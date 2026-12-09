import React from "react";
import { SamplePageSkeleton } from "../components/SkeletonLoaders";
import { ZoomableImage } from "../components/ZoomableImage";
import type { SampleMetadataResponse, SampleVisualizationsResponse } from "../types/api";

interface SampleAnalysisPageProps {
  metadata: SampleMetadataResponse | null;
  visualizations: SampleVisualizationsResponse | null;
  loading: boolean;
  error: string | null;
}

export const SampleAnalysisPage: React.FC<SampleAnalysisPageProps> = ({
  metadata,
  visualizations,
  loading,
  error,
}) => {
  if (error) {
    return (
      <div className="rounded-2xl border border-red-300 bg-red-50 p-7 text-[16px] text-red-950">
        <div className="font-bold text-[20px]">Unable to Load Sample Analysis</div>
        <p className="mt-2 text-[15.5px]">{error}</p>
      </div>
    );
  }

  if (loading || !metadata || !visualizations) {
    return <SamplePageSkeleton />;
  }

  const rgbBandSummary = visualizations.bands_nm.rgb.map((b) => b.toFixed(0)).join(" / ");
  const cirBandSummary = visualizations.bands_nm.cir.map((b) => b.toFixed(0)).join(" / ");

  return (
    <div className="space-y-9">
      {/* Sample Header & Metadata Strip */}
      <section className="surface-card p-7 lg:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-stone-200/80 pb-6">
          <div>
            <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
              Sample Analysis: {metadata.sample_id}
            </h2>
            <p className="text-[16px] text-stone-600 mt-2 tabular-nums">
              Acquired {metadata.acquisition_date} &bull; {metadata.dimensions.height}&times;{metadata.dimensions.width} px
              &times; {metadata.dimensions.bands} bands ({metadata.wavelength_range_nm[0].toFixed(2)}&ndash;
              {metadata.wavelength_range_nm[1].toFixed(2)} {metadata.wavelength_unit})
            </p>
          </div>
          <span className="px-4 py-1.5 rounded-full bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
            {metadata.radiometric_status} &bull; MD5 Authenticated
          </span>
        </div>

        <div className="mt-6 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
          <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[13.5px] font-semibold text-stone-500">Variety</div>
            <div className="mt-1.5 text-[18px] font-bold text-stone-950">{metadata.variety}</div>
          </div>
          <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[13.5px] font-semibold text-stone-500">Plot Location</div>
            <div className="mt-1.5 text-[18px] font-bold text-stone-950">{metadata.plot_location}</div>
          </div>
          <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[13.5px] font-semibold text-stone-500">Leaf Label</div>
            <div className="mt-1.5 text-[18px] font-bold text-stone-950">{metadata.condition}</div>
          </div>
          <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200 tabular-nums">
            <div className="text-[13.5px] font-semibold text-stone-500">Dualex Chlorophyll</div>
            <div className="mt-1.5 font-mono text-[19px] font-bold text-stone-950">
              {metadata.dualex_leaf_level.chl.toFixed(1)}
            </div>
          </div>
          <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200 tabular-nums">
            <div className="text-[13.5px] font-semibold text-stone-500">Dualex Flavonols</div>
            <div className="mt-1.5 font-mono text-[19px] font-bold text-stone-950">
              {metadata.dualex_leaf_level.flav.toFixed(2)}
            </div>
          </div>
          <div className="kpi-card p-4.5 rounded-2xl bg-[#fafaf8] border border-stone-200 tabular-nums">
            <div className="text-[13.5px] font-semibold text-stone-500">Dualex NBI</div>
            <div className="mt-1.5 font-mono text-[19px] font-bold text-stone-950">
              {metadata.dualex_leaf_level.nbi.toFixed(1)}
            </div>
          </div>
        </div>
      </section>

      {/* Primary Visuals: RGB & CIR side by side */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">1. True-Color RGB Composite</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Simulates human sight using calibrated bands near {rgbBandSummary} nm.
          </p>
          <ZoomableImage
            src={visualizations.images.rgb}
            alt={`${metadata.sample_id} RGB composite`}
            title={`${metadata.sample_id} — True-Color RGB Composite`}
            subtitle={`Calibrated bands near ${rgbBandSummary} nm`}
          />
        </div>

        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">2. Color Infrared (CIR) False-Color</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Maps near-infrared light to red ({cirBandSummary} nm), highlighting cell structure even across discoloured leaf tissue.
          </p>
          <ZoomableImage
            src={visualizations.images.cir}
            alt={`${metadata.sample_id} CIR composite`}
            title={`${metadata.sample_id} — Color Infrared (CIR)`}
            subtitle={`NIR/Red/Green bands near ${cirBandSummary} nm`}
          />
        </div>
      </section>

      {/* Segmentation Masks: Conservative vs Inclusive */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">3. Conservative Leaf Mask</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Strict baseline (Task 7E+R3) isolating confident green interior foliage while excluding uncertain boundaries and glare.
          </p>
          <ZoomableImage
            src={visualizations.images.conservative_mask}
            alt={`${metadata.sample_id} conservative leaf mask`}
            title={`${metadata.sample_id} — Conservative Leaf Mask (5 Classes)`}
            subtitle="High-precision green leaf core baseline"
          />
        </div>

        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">4. Inclusive Leaf Mask</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Recovers attached non-green or chlorotic leaf margins (cyan) and separates internal leaf fold shadows (purple).
          </p>
          <ZoomableImage
            src={visualizations.images.inclusive_mask}
            alt={`${metadata.sample_id} inclusive leaf mask`}
            title={`${metadata.sample_id} — Inclusive Leaf Mask (7 Classes)`}
            subtitle="Core + recovered margins + separated glare & internal shadows"
          />
        </div>
      </section>

      {/* Blended RGB Overlay + Legend Side-by-Side */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-6 surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">5. Blended RGB Overlay</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Overlays the 7-class inclusive map directly onto true-color RGB for boundary, glare, and shadow inspection.
          </p>
          <ZoomableImage
            src={visualizations.images.comparison_overlay}
            alt={`${metadata.sample_id} RGB overlay comparison`}
            title={`${metadata.sample_id} — Blended RGB Overlay`}
            subtitle="7-class inclusive mask overlaid onto calibrated RGB"
          />
        </div>

        <div className="lg:col-span-6 surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950 mb-5">Mask Color Legend</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {visualizations.legend.map((item) => (
              <div key={item.id} className="flex items-start gap-3.5 p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                <span
                  className="w-4.5 h-4.5 rounded shrink-0 mt-1 border border-black/20"
                  style={{ backgroundColor: item.color }}
                />
                <div>
                  <div className="text-[15.5px] font-bold text-stone-950">{item.label}</div>
                  <div className="text-[14px] text-stone-600 leading-relaxed mt-0.5">{item.description}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
