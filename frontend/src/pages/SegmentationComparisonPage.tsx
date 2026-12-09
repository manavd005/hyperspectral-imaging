import React from "react";
import { AnimatedMetricValue } from "../components/AnimatedMetricValue";
import { SamplePageSkeleton } from "../components/SkeletonLoaders";
import { ZoomableImage } from "../components/ZoomableImage";
import type { SampleSegmentationResponse, SampleVisualizationsResponse } from "../types/api";

interface SegmentationComparisonPageProps {
  segmentation: SampleSegmentationResponse | null;
  visualizations: SampleVisualizationsResponse | null;
  loading: boolean;
  error: string | null;
}

export const SegmentationComparisonPage: React.FC<SegmentationComparisonPageProps> = ({
  segmentation,
  visualizations,
  loading,
  error,
}) => {
  if (error) {
    return (
      <div className="rounded-2xl border border-red-300 bg-red-50 p-7 text-[16px] text-red-950">
        <div className="font-bold text-[20px]">Unable to Load Segmentation Comparison</div>
        <p className="mt-2 text-[15.5px]">{error}</p>
      </div>
    );
  }

  if (loading || !segmentation || !visualizations) {
    return <SamplePageSkeleton />;
  }

  const s = segmentation.summary;

  return (
    <div className="space-y-9">
      <section className="surface-card p-7 lg:p-8">
        <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
          Conservative vs. Inclusive Mask Comparison &mdash; {segmentation.sample_id}
        </h2>
        <p className="text-[16.5px] text-stone-700 mt-3 leading-relaxed max-w-4xl">
          {segmentation.explanations.conservative_vs_inclusive}
        </p>

        <div className="mt-7 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5 tabular-nums">
          <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[15px] font-semibold text-stone-600">Conservative Candidate Leaf</div>
            <div className="mt-2 text-[34px] font-bold text-stone-950 leading-none">
              <AnimatedMetricValue value={s.conservative_leaf_total_pct} decimals={2} suffix="%" />
            </div>
            <div className="mt-2 text-[14.5px] font-mono text-stone-500">
              {s.conservative_leaf_total_pixels.toLocaleString()} px
            </div>
          </div>

          <div className="kpi-card p-6 rounded-2xl bg-[#f1f6f2] border border-[#cfe0d5]">
            <div className="text-[15px] font-semibold text-[#1b4332]">Inclusive Candidate Leaf Total</div>
            <div className="mt-2 text-[34px] font-bold text-[#1b4332] leading-none">
              <AnimatedMetricValue value={s.inclusive_leaf_total_pct} decimals={2} suffix="%" />
            </div>
            <div className="mt-2 text-[14.5px] font-mono text-[#2d6a4f]">
              {s.inclusive_leaf_total_pixels.toLocaleString()} px
            </div>
          </div>

          <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[15px] font-semibold text-stone-600">Recovered Leaf Extension</div>
            <div className="mt-2 text-[34px] font-bold text-cyan-800 leading-none">
              <AnimatedMetricValue value={s.recovered_extension_pixels} prefix="+" suffix=" px" />
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {s.recovered_interior_holes.toLocaleString()} holes &bull; {s.recovered_exterior_margins.toLocaleString()} margins
            </div>
          </div>

          <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
            <div className="text-[15px] font-semibold text-stone-600">Specular Glare (Unclipped)</div>
            <div className="mt-2 text-[34px] font-bold text-pink-700 leading-none">
              <AnimatedMetricValue value={s.specular_glare_pixels} suffix=" px" />
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {s.glare_pct_within_leaf.toFixed(2)}% of leaf area
            </div>
          </div>
        </div>
      </section>

      {/* Side-by-Side Visual Comparison */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">Conservative Baseline (5 Classes)</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            High-precision green leaf core + glare + puck + background + uncertain pixels.
          </p>
          <ZoomableImage
            src={visualizations.images.conservative_mask}
            alt="Conservative segmentation mask"
            title={`${segmentation.sample_id} — Conservative Baseline (5 Classes)`}
            subtitle="Task 7E+R3 high-precision green leaf core"
          />
        </div>

        <div className="surface-card p-7">
          <h3 className="text-[21px] font-bold text-stone-950">Inclusive Extension (7 Classes)</h3>
          <p className="text-[15.5px] text-stone-600 mt-1.5 mb-5 leading-relaxed">
            Recovers non-green leaf tissue (cyan) and separates internal leaf shadows (purple) from uncertain margins (yellow).
          </p>
          <ZoomableImage
            src={visualizations.images.inclusive_mask}
            alt="Inclusive segmentation mask"
            title={`${segmentation.sample_id} — Inclusive Extension (7 Classes)`}
            subtitle="Separates attached non-green margins & internal shadows cleanly"
          />
        </div>
      </section>

      {/* Uncertain vs Internal Shadow Cards */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="surface-card border-amber-200 p-7">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <h3 className="text-[20px] font-bold text-amber-950">Uncertain / Boundary &amp; Cast Shadow</h3>
            <span className="font-mono text-[14px] font-semibold text-amber-950 bg-amber-50 px-3.5 py-1.5 rounded-xl border border-amber-200 tabular-nums">
              {s.uncertain_inclusive_pixels.toLocaleString()} px (Inc) vs{" "}
              {s.uncertain_conservative_pixels.toLocaleString()} px (Cons)
            </span>
          </div>
          <p className="mt-3.5 text-[16px] text-stone-700 leading-relaxed">
            Pixels along outer leaf borders, background tray gradients, or non-finite sensor edge coordinates. Kept safely
            excluded from candidate leaf averages rather than forced into foliage or tray background.
          </p>
        </div>

        <div className="surface-card border-purple-200 p-7">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <h3 className="text-[20px] font-bold text-purple-950">Internal-Shadow Candidate</h3>
            <span className="font-mono text-[14px] font-semibold text-purple-950 bg-purple-50 px-3.5 py-1.5 rounded-xl border border-purple-200 tabular-nums">
              {s.internal_shadow_pixels.toLocaleString()} px ({s.internal_shadow_pct.toFixed(2)}%)
            </span>
          </div>
          <p className="mt-3.5 text-[16px] text-stone-700 leading-relaxed">
            {segmentation.explanations.uncertain_vs_internal_shadow}
          </p>
        </div>
      </section>

      {/* Class-by-Class Table */}
      <section className="surface-card p-7 lg:p-8">
        <h3 className="text-[22px] font-bold text-stone-950 mb-5">Class-by-Class Pixel &amp; Coverage Breakdown</h3>
        <div className="overflow-x-auto border border-stone-200 rounded-2xl">
          <table className="w-full text-left border-collapse text-[15.5px] tabular-nums">
            <thead className="bg-stone-50 border-b border-stone-200 text-stone-700 font-semibold">
              <tr>
                <th className="py-4 px-5">Class / Summary Group</th>
                <th className="py-4 px-5 text-right">Conservative (px)</th>
                <th className="py-4 px-5 text-right">Conservative (%)</th>
                <th className="py-4 px-5 text-right">Inclusive (px)</th>
                <th className="py-4 px-5 text-right">Inclusive (%)</th>
                <th className="py-4 px-5 text-right">Delta (px)</th>
                <th className="py-4 px-5 text-right">Delta (% pts)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-100">
              {segmentation.comparison_rows.map((row) => {
                const deltaPx = row["Delta (Inc - Cons px)"];
                return (
                  <tr key={row["Class / Summary Group"]} className="hover:bg-stone-50 transition-colors">
                    <td className="py-3.5 px-5 font-semibold text-stone-900">{row["Class / Summary Group"]}</td>
                    <td className="py-3.5 px-5 text-right font-mono text-stone-800">
                      {row["Conservative (px)"].toLocaleString()}
                    </td>
                    <td className="py-3.5 px-5 text-right font-mono text-stone-800">
                      {row["Conservative (%)"].toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-5 text-right font-mono text-stone-800">
                      {row["Inclusive (px)"].toLocaleString()}
                    </td>
                    <td className="py-3.5 px-5 text-right font-mono text-stone-800">
                      {row["Inclusive (%)"].toFixed(2)}%
                    </td>
                    <td
                      className={`py-3.5 px-5 text-right font-mono font-bold ${
                        deltaPx > 0 ? "text-[#1b4332]" : deltaPx < 0 ? "text-amber-800" : "text-stone-500"
                      }`}
                    >
                      {deltaPx > 0 ? `+${deltaPx.toLocaleString()}` : deltaPx.toLocaleString()}
                    </td>
                    <td className="py-3.5 px-5 text-right font-mono text-stone-700">
                      {row["Delta (% pts)"] > 0 ? `+${row["Delta (% pts)"].toFixed(2)}` : row["Delta (% pts)"].toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
