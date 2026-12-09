import React from "react";
import { ArrowRight, CheckCircle2, Info, ShieldAlert } from "lucide-react";
import { AnimatedMetricValue } from "../components/AnimatedMetricValue";
import type { NavPageId, SamplesListResponse } from "../types/api";

interface OverviewPageProps {
  samplesCatalog: SamplesListResponse | null;
  selectedSampleId: string;
  onSelectSample: (id: string) => void;
  onNavigate: (page: NavPageId) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  samplesCatalog,
  selectedSampleId,
  onSelectSample,
  onNavigate,
}) => {
  const samples = samplesCatalog?.samples ?? [];
  const availableCount = samplesCatalog?.dataset_availability.available_sample_ids.length ?? 0;
  const totalExpected = samplesCatalog?.dataset_availability.total_expected ?? 8;

  return (
    <div className="space-y-9">
      {/* Executive Intro Card */}
      <section className="surface-card p-7 lg:p-9">
        <div className="max-w-4xl">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5] mb-5">
            Research Explorer &bull; Grapevine Leaf Hyperspectral POC
          </div>
          <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
            Explore How Grapevine Leaves Reflect Light Beyond Normal Sight
          </h2>
          <p className="mt-4 text-[17px] text-stone-700 leading-[1.65]">
            Standard cameras capture just three colors (red, green, blue). This hyperspectral imaging workspace inspects{" "}
            <strong className="text-stone-950">204 narrow wavelength bands</strong> spanning visible light into the
            near-infrared ({samplesCatalog?.wavelength_range_nm[0].toFixed(1) ?? "397.3"}&ndash;
            {samplesCatalog?.wavelength_range_nm[1].toFixed(1) ?? "1003.6"} nm) to separate genuine leaf tissue from
            background trays, examine leaf vegetation indicators, and inspect reflectance spectra pixel by pixel.
          </p>
        </div>

        {/* Prominent Animated KPI Grid */}
        <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          <div className="kpi-card rounded-2xl border border-[#cfe0d5] bg-[#f1f6f2] p-6">
            <div className="text-[15px] font-semibold text-[#1b4332]">Available Leaf Cubes</div>
            <div className="mt-2 text-[34px] font-bold text-[#1b4332] tabular-nums leading-none">
              <AnimatedMetricValue value={availableCount} /> / {totalExpected}
            </div>
            <div className="mt-2 text-[14.5px] text-[#2d6a4f]">MD5-authenticated Specim IQ cubes</div>
          </div>

          <div className="kpi-card rounded-2xl border border-stone-200 bg-[#fafaf8] p-6">
            <div className="text-[15px] font-semibold text-stone-700">Sensor &amp; Resolution</div>
            <div className="mt-2 text-[34px] font-bold text-stone-950 tabular-nums leading-none">
              <AnimatedMetricValue value={512} localeFormat={false} /> &times; 512
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {samplesCatalog?.sensor ?? "Specim IQ"} (204 spectral bands)
            </div>
          </div>

          <div className="kpi-card rounded-2xl border border-stone-200 bg-[#fafaf8] p-6">
            <div className="text-[15px] font-semibold text-stone-700">Radiometric Scale</div>
            <div className="mt-2 text-[32px] font-bold text-stone-950 leading-none">Reflectance</div>
            <div className="mt-2 text-[14.5px] text-stone-600">
              {samplesCatalog?.calibration_standard ?? "Spectralon SRS-40-010"}
            </div>
          </div>

          <div className="kpi-card rounded-2xl border border-stone-200 bg-[#fafaf8] p-6">
            <div className="text-[15px] font-semibold text-stone-700">Supported Indicators</div>
            <div className="mt-2 text-[34px] font-bold text-stone-950 tabular-nums leading-none">
              <AnimatedMetricValue value={5} suffix=" Indices" />
            </div>
            <div className="mt-2 text-[14.5px] text-stone-600">NDVI, NDRE, GNDVI, SAVI, PRI</div>
          </div>
        </div>
      </section>

      {/* Quick Explorer Links */}
      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5">
        {[
          {
            id: "analysis" as NavPageId,
            title: "Sample Analysis",
            desc: "Compare true-color RGB, infrared CIR views, and conservative vs. inclusive leaf masks.",
          },
          {
            id: "vegetation" as NavPageId,
            title: "Vegetation Health",
            desc: "Inspect spatial heatmaps and statistics for NDVI, NDRE, GNDVI, SAVI, and PRI.",
          },
          {
            id: "spectral" as NavPageId,
            title: "Spectral Explorer",
            desc: "Click any pixel or drag a region on the leaf to plot its full 204-band reflectance curve.",
          },
          {
            id: "field" as NavPageId,
            title: "UAV Field Monitoring",
            desc: "Explore aerial Korinthos vineyard strips, canopy vigor tiers, and UTM field patches.",
          },
        ].map((card) => (
          <button
            key={card.id}
            type="button"
            onClick={() => onNavigate(card.id)}
            className="group text-left surface-card-interactive p-6 lg:p-7 flex flex-col justify-between"
          >
            <div>
              <h3 className="text-[21px] font-bold text-stone-950 group-hover:text-[#1b4332] leading-snug">
                {card.title}
              </h3>
              <p className="mt-2.5 text-[15.5px] text-stone-600 leading-relaxed">{card.desc}</p>
            </div>
            <span className="mt-5 inline-flex items-center gap-2 text-[15.5px] font-semibold text-[#2d6a4f]">
              Open Explorer <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
            </span>
          </button>
        ))}
      </section>

      {/* Scientific Capabilities & Guardrails */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="surface-card border-[#cfe0d5] p-7 lg:p-8">
          <div className="flex items-center gap-3 text-[#1b4332] font-bold text-[21px]">
            <CheckCircle2 className="w-6 h-6 text-[#2d6a4f] shrink-0" />
            What This Platform Can Determine
          </div>
          <ul className="mt-4 space-y-3 text-[16px] text-stone-700 leading-relaxed list-disc pl-5">
            <li>Authentic calibrated reflectance profiles from 397.32 nm to 1003.58 nm across verified grapevine cubes.</li>
            <li>Clear separation of green leaf cores, red/chlorotic leaf margins, glare ridges, internal folds, and the Spectralon reference puck.</li>
            <li>Optical vegetation indicator patterns (NDVI, NDRE, GNDVI, SAVI, PRI) restricted cleanly to verified leaf regions.</li>
            <li>Interactive pixel-level and region-averaged spectral signatures preserved without clipping reflectance peaks above 1.0.</li>
          </ul>
        </div>

        <div className="surface-card border-amber-200 p-7 lg:p-8">
          <div className="flex items-center gap-3 text-amber-950 font-bold text-[21px]">
            <ShieldAlert className="w-6 h-6 text-amber-700 shrink-0" />
            What This Platform Cannot Determine
          </div>
          <ul className="mt-4 space-y-3 text-[16px] text-stone-700 leading-relaxed list-disc pl-5">
            <li>
              <strong>No automated disease diagnosis on the 8-cube POC:</strong> Spectral differences do not classify or confirm <em>Flavescence dor&eacute;e</em> vs. water stress without pixel lesion truth.
            </li>
            <li>
              <strong>Sample labels are whole-leaf notes, not pixel masks:</strong> A leaf tagged with a condition still contains healthy green tissue, veins, and shadows.
            </li>
            <li>
              <strong>Gao NDWI (1240 nm) is unavailable:</strong> The Specim IQ sensor stops at 1003.58 nm, so SWIR water indices are intentionally omitted.
            </li>
          </ul>
        </div>
      </section>

      {/* Validated 8-Sample Inventory Table */}
      <section className="surface-card p-7 lg:p-8">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
          <div>
            <h3 className="text-[26px] font-bold text-stone-950 tracking-tight">
              Approved Grapevine Leaf Cubes (2020-09-10)
            </h3>
            <p className="text-[15.5px] text-stone-600 mt-1.5">
              Click <strong>Analyze</strong> on any row to inspect composites, masks, and spectra. DOI:{" "}
              {samplesCatalog?.dataset_doi ?? "10.57745/WW7TY7"}.
            </p>
          </div>
          <span className="inline-flex items-center gap-2 text-[14.5px] text-stone-700 bg-stone-100 px-4 py-2 rounded-xl border border-stone-200">
            <Info className="w-4 h-4 text-[#2d6a4f]" /> Dualex columns show whole-leaf handheld meter readings
          </span>
        </div>

        <div className="overflow-x-auto border border-stone-200 rounded-2xl">
          <table className="w-full text-left border-collapse text-[15.5px] tabular-nums">
            <thead className="bg-stone-50 border-b border-stone-200 text-stone-700 font-semibold">
              <tr>
                <th className="py-4 px-5">Sample ID</th>
                <th className="py-4 px-5">Grape Variety</th>
                <th className="py-4 px-5">Vineyard Plot</th>
                <th className="py-4 px-5">Leaf-Level Label</th>
                <th className="py-4 px-5 text-right">Dualex Chl</th>
                <th className="py-4 px-5 text-right">Dualex NBI</th>
                <th className="py-4 px-5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-100">
              {samples.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-stone-500 text-[16px]">
                    Waiting for sample catalog from backend API...
                  </td>
                </tr>
              ) : (
                samples.map((s) => {
                  const isSelected = s.sample_id === selectedSampleId;
                  return (
                    <tr key={s.sample_id} className={isSelected ? "bg-[#eef5f0]/80" : "hover:bg-stone-50 transition-colors"}>
                      <td className="py-4 px-5 font-mono font-bold text-stone-950">{s.sample_id}</td>
                      <td className="py-4 px-5 text-stone-800">{s.variety}</td>
                      <td className="py-4 px-5 text-stone-800">{s.plot_location}</td>
                      <td className="py-4 px-5">
                        <span className="px-3 py-1 rounded-lg bg-stone-100 text-stone-800 border border-stone-200 text-[13.5px] font-semibold">
                          {s.condition}
                        </span>
                      </td>
                      <td className="py-4 px-5 text-right font-mono text-stone-800">{s.dualex.chl.toFixed(1)}</td>
                      <td className="py-4 px-5 text-right font-mono text-stone-800">{s.dualex.nbi.toFixed(1)}</td>
                      <td className="py-4 px-5 text-right">
                        <button
                          type="button"
                          onClick={() => {
                            onSelectSample(s.sample_id);
                            onNavigate("analysis");
                          }}
                          className="text-[15.5px] font-semibold text-[#2d6a4f] hover:text-[#1b4332] hover:underline"
                        >
                          Analyze &rarr;
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
