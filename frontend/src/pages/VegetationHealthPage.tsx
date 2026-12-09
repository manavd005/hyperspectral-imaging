import React from "react";
import { Info } from "lucide-react";
import { IndicesPageSkeleton } from "../components/SkeletonLoaders";
import { ZoomableImage } from "../components/ZoomableImage";
import type { IndexScope, SampleIndicesResponse } from "../types/api";

interface VegetationHealthPageProps {
  indicesData: SampleIndicesResponse | null;
  scope: IndexScope;
  onChangeScope: (scope: IndexScope) => void;
  loading: boolean;
  error: string | null;
}

const SCOPE_OPTIONS: Array<{ value: IndexScope; label: string; help: string }> = [
  { value: "inclusive_leaf", label: "Inclusive Leaf (Recommended)", help: "Core green + attached margins" },
  { value: "conservative_leaf", label: "Conservative Leaf Only", help: "Strict green interior pixels" },
  { value: "full_scene", label: "Full 512×512 Scene", help: "Includes tray and reference puck" },
];

export const VegetationHealthPage: React.FC<VegetationHealthPageProps> = ({
  indicesData,
  scope,
  onChangeScope,
  loading,
  error,
}) => {
  if (error) {
    return (
      <div className="rounded-2xl border border-red-300 bg-red-50 p-7 text-[16px] text-red-950">
        <div className="font-bold text-[20px]">Unable to Load Vegetation Indices</div>
        <p className="mt-2 text-[15.5px]">{error}</p>
      </div>
    );
  }

  return (
    <div className="space-y-9">
      {/* Header & Scope Selector */}
      <section className="surface-card p-7 lg:p-8 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
              Vegetation Health Indicators {indicesData ? `— ${indicesData.sample_id}` : ""}
            </h2>
            <p className="text-[16px] text-stone-600 mt-2">
              Optical indices computed dynamically from the closest calibrated Specim IQ wavelength bands.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 bg-stone-100 p-1.5 rounded-2xl border border-stone-200">
            {SCOPE_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => onChangeScope(opt.value)}
                title={opt.help}
                className={`px-4 py-2.5 rounded-xl text-[15px] font-semibold transition-all duration-150 ${
                  scope === opt.value
                    ? "bg-[#2d6a4f] text-white shadow-xs"
                    : "text-stone-700 hover:bg-white hover:text-stone-950"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-xl bg-amber-50 border border-amber-200 px-5 py-4 text-[15px] text-amber-950 flex items-start gap-3">
          <Info className="w-5 h-5 shrink-0 mt-0.5 text-amber-700" />
          <span className="leading-relaxed">
            {indicesData?.disclaimer ??
              "Vegetation indices are optical spectral indicators of leaf reflectance patterns — they are not definitive disease diagnoses."}
          </span>
        </div>
      </section>

      {/* Heatmaps & Statistics */}
      {loading || !indicesData ? (
        <IndicesPageSkeleton />
      ) : (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {indicesData.indices.map((item) => {
              const s = item.statistics;
              const fmt = (v: number | null) => (v === null ? "N/A" : v.toFixed(4));
              return (
                <article key={item.name} className="surface-card p-7 flex flex-col">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h3 className="text-[22px] font-bold text-stone-950">{item.name}</h3>
                      <div className="text-[14px] font-mono text-stone-500 mt-0.5">{item.selected_wavelengths}</div>
                    </div>
                    <span className="px-3.5 py-1 rounded-lg bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5] text-[13.5px] font-semibold">
                      {item.status}
                    </span>
                  </div>

                  <p className="mt-3.5 text-[16px] text-stone-700 leading-relaxed">{item.plain_explanation}</p>

                  {item.heatmap_image && (
                    <div className="mt-5">
                      <ZoomableImage
                        src={item.heatmap_image}
                        alt={`${item.name} spatial heatmap`}
                        title={`${indicesData.sample_id} — ${item.name} Spatial Heatmap`}
                        subtitle={item.selected_wavelengths}
                        className="w-full h-auto block rounded-xl border border-stone-200 bg-white"
                      />
                    </div>
                  )}

                  <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-3.5 tabular-nums">
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] font-medium text-stone-500">Mean</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">{fmt(s?.mean ?? null)}</div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] font-medium text-stone-500">Median</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">{fmt(s?.median ?? null)}</div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] font-medium text-stone-500">Std Dev</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">{fmt(s?.std ?? null)}</div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                      <div className="text-[13.5px] font-medium text-stone-500">Valid px</div>
                      <div className="text-[17px] font-mono font-bold text-stone-950 mt-0.5">
                        {s ? s.valid_pixels.toLocaleString() : "0"}
                      </div>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>

          {indicesData.unavailable_indices.length > 0 && (
            <section className="surface-card p-7">
              <h3 className="text-[20px] font-bold text-stone-950">Intentionally Excluded Index</h3>
              <div className="mt-3 space-y-2.5">
                {indicesData.unavailable_indices.map((u) => (
                  <p key={u.name} className="text-[16px] text-stone-700 leading-relaxed">
                    <strong className="text-stone-950">{u.name}:</strong> {u.reason}
                  </p>
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
};
