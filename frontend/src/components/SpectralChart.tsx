import React, { useMemo, useState } from "react";
import { Maximize2 } from "lucide-react";
import { FullscreenModal } from "./FullscreenModal";
import type { SpectrumResponse } from "../types/api";

interface SpectralChartProps {
  data: SpectrumResponse;
  yAxisLabel?: string;
  showReflectanceThreshold?: boolean;
  sensorBandDescription?: string;
  allowFullscreen?: boolean;
}

interface ChartCanvasProps {
  data: SpectrumResponse;
  yAxisLabel: string;
  showReflectanceThreshold: boolean;
  sensorBandDescription: string;
  isFullscreen?: boolean;
}

const ChartCanvas: React.FC<ChartCanvasProps> = ({
  data,
  yAxisLabel,
  showReflectanceThreshold,
  sensorBandDescription,
  isFullscreen = false,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = isFullscreen ? 1100 : 900;
  const height = isFullscreen ? 540 : 460;
  const pad = { top: 32, right: 34, bottom: 64, left: 86 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const { minWl, maxWl, yMin, yMax } = useMemo(() => {
    const wls = data.wavelengths;
    const minW = wls[0] ?? 397;
    const maxW = wls[wls.length - 1] ?? 1004;

    const allVals =
      data.mode === "region"
        ? [...data.q25_spectrum, ...data.q75_spectrum, ...data.mean_spectrum]
        : [...data.mean_spectrum];

    const finiteVals = allVals.filter((v) => Number.isFinite(v));
    const rawMin = finiteVals.length ? Math.min(...finiteVals, 0) : 0;
    const rawMax = finiteVals.length ? Math.max(...finiteVals, showReflectanceThreshold ? 0.6 : 1.0) : 1.0;

    if (!showReflectanceThreshold && rawMax > 5) {
      const span = Math.max(1, rawMax - rawMin);
      const top = Math.ceil((rawMax + span * 0.08) / 100) * 100;
      return { minWl: minW, maxWl: maxW, yMin: 0, yMax: Math.max(100, top) };
    }

    const top = Math.max(0.6, Math.ceil((rawMax + 0.06) * 10) / 10);
    const bot = Math.min(0, Math.floor(rawMin * 10) / 10);
    return { minWl: minW, maxWl: maxW, yMin: bot, yMax: top };
  }, [data, showReflectanceThreshold]);

  const xScale = (wl: number) => pad.left + ((wl - minWl) / Math.max(1e-6, maxWl - minWl)) * plotW;
  const yScale = (val: number) => pad.top + (1 - (val - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const meanPath = useMemo(() => {
    return data.wavelengths
      .map((wl, i) => {
        const y = data.mean_spectrum[i];
        return `${i === 0 ? "M" : "L"} ${xScale(wl).toFixed(2)} ${yScale(y).toFixed(2)}`;
      })
      .join(" ");
  }, [data, minWl, maxWl, yMin, yMax]);

  const iqrPath = useMemo(() => {
    if (data.mode !== "region" || data.finite_pixel_count <= 1) return "";
    const upper = data.wavelengths.map((wl, i) => `${xScale(wl).toFixed(2)},${yScale(data.q75_spectrum[i]).toFixed(2)}`);
    const lower = [...data.wavelengths]
      .reverse()
      .map((wl, revI) => {
        const origI = data.wavelengths.length - 1 - revI;
        return `${xScale(wl).toFixed(2)},${yScale(data.q25_spectrum[origI]).toFixed(2)}`;
      });
    return `M ${upper.join(" L ")} L ${lower.join(" L ")} Z`;
  }, [data, minWl, maxWl, yMin, yMax]);

  const xTicks = useMemo(() => {
    const base = [400, 500, 600, 700, 800, 900, 1000];
    return base.filter((t) => t >= minWl - 25 && t <= maxWl + 35);
  }, [minWl, maxWl]);

  const yTicks = useMemo(() => {
    if (yMax > 10) {
      const count = 5;
      return Array.from({ length: count + 1 }, (_, i) => Math.round(yMin + ((yMax - yMin) * i) / count));
    }
    const step = yMax > 1.2 ? 0.3 : 0.2;
    const ticks: number[] = [];
    for (let v = yMin; v <= yMax + 1e-6; v += step) {
      ticks.push(Number(v.toFixed(2)));
    }
    return ticks;
  }, [yMin, yMax]);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const targetWl = minWl + ((relX - pad.left) / plotW) * (maxWl - minWl);
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < data.wavelengths.length; i++) {
      const d = Math.abs(data.wavelengths[i] - targetWl);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    setHoverIdx(bestIdx);
  };

  const blueEdgeX = xScale(Math.max(minWl, data.edge_flags.blue_edge_lt_nm));
  const nirEdgeX = xScale(Math.min(maxWl, data.edge_flags.nir_edge_ge_nm));
  const redEdgeLowX = xScale(Math.max(minWl, 680));
  const redEdgeHighX = xScale(Math.min(maxWl, 750));

  const tooltipInfo = useMemo(() => {
    if (hoverIdx === null) return null;
    const wl = data.wavelengths[hoverIdx];
    const meanVal = data.mean_spectrum[hoverIdx];
    const cx = xScale(wl);
    const cy = yScale(meanVal);
    const boxW = data.mode === "region" ? 216 : 178;
    const boxH = data.mode === "region" ? 74 : 56;
    const placeLeft = cx + boxW + 18 > pad.left + plotW;
    const bx = placeLeft ? cx - boxW - 14 : cx + 14;
    const by = Math.max(pad.top + 8, Math.min(pad.top + plotH - boxH - 8, cy - boxH / 2));
    return { wl, meanVal, cx, cy, bx, by, boxW, boxH };
  }, [hoverIdx, data, plotW, plotH, pad.left, pad.top]);

  return (
    <div className="w-full">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto select-none rounded-xl border border-stone-200 bg-white shadow-2xs"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        <rect
          x={pad.left}
          y={pad.top}
          width={Math.max(0, blueEdgeX - pad.left)}
          height={plotH}
          fill="#fef3c7"
          opacity={0.5}
        />

        <rect
          x={redEdgeLowX}
          y={pad.top}
          width={Math.max(0, redEdgeHighX - redEdgeLowX)}
          height={plotH}
          fill="#d8f3dc"
          opacity={0.45}
        />

        <rect
          x={nirEdgeX}
          y={pad.top}
          width={Math.max(0, pad.left + plotW - nirEdgeX)}
          height={plotH}
          fill="#fef3c7"
          opacity={0.5}
        />

        {yTicks.map((tick) => {
          const py = yScale(tick);
          return (
            <g key={tick}>
              <line x1={pad.left} y1={py} x2={pad.left + plotW} y2={py} stroke="#e7e5e4" strokeWidth={1} />
              <text x={pad.left - 12} y={py + 5} textAnchor="end" className="fill-stone-700 text-[14px] font-medium">
                {yMax > 10 ? tick.toLocaleString() : tick.toFixed(1)}
              </text>
            </g>
          );
        })}

        {xTicks.map((tick) => {
          const px = xScale(tick);
          return (
            <g key={tick}>
              <line x1={px} y1={pad.top} x2={px} y2={pad.top + plotH} stroke="#f5f5f4" strokeWidth={1} />
              <text x={px} y={pad.top + plotH + 24} textAnchor="middle" className="fill-stone-700 text-[14px] font-medium">
                {tick}
              </text>
            </g>
          );
        })}

        {showReflectanceThreshold && yMax >= 1.0 && (
          <g>
            <line
              x1={pad.left}
              y1={yScale(1.0)}
              x2={pad.left + plotW}
              y2={yScale(1.0)}
              stroke="#db2777"
              strokeWidth={1.5}
              strokeDasharray="6 4"
            />
            <text
              x={pad.left + plotW - 10}
              y={yScale(1.0) - 9}
              textAnchor="end"
              className="fill-pink-700 text-[13.5px] font-semibold"
            >
              Reflectance = 1.0 (unclipped glare threshold)
            </text>
          </g>
        )}

        {iqrPath && <path d={iqrPath} fill="#2d6a4f" opacity={0.18} className="transition-opacity duration-200" />}

        <path
          d={meanPath}
          fill="none"
          stroke="#1b4332"
          strokeWidth={3}
          strokeLinejoin="round"
          className="transition-all duration-200"
        />
        {data.wavelengths.length <= 30 &&
          data.wavelengths.map((wl, i) => (
            <circle key={wl} cx={xScale(wl)} cy={yScale(data.mean_spectrum[i])} r={4} fill="#2d6a4f" />
          ))}

        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + plotH} stroke="#a8a29e" strokeWidth={1.5} />
        <line
          x1={pad.left}
          y1={pad.top + plotH}
          x2={pad.left + plotW}
          y2={pad.top + plotH}
          stroke="#a8a29e"
          strokeWidth={1.5}
        />

        <text
          x={pad.left + plotW / 2}
          y={height - 14}
          textAnchor="middle"
          className="fill-stone-900 text-[15.5px] font-semibold"
        >
          Wavelength ({data.wavelength_unit}) &mdash; {sensorBandDescription}
        </text>
        <text
          x={24}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 24 ${pad.top + plotH / 2})`}
          className="fill-stone-900 text-[15.5px] font-semibold"
        >
          {yAxisLabel}
        </text>

        {tooltipInfo && hoverIdx !== null && (
          <g className="pointer-events-none">
            <line
              x1={tooltipInfo.cx}
              y1={pad.top}
              x2={tooltipInfo.cx}
              y2={pad.top + plotH}
              stroke="#40916c"
              strokeWidth={1.5}
              strokeDasharray="4 3"
            />
            <circle cx={tooltipInfo.cx} cy={tooltipInfo.cy} r={6} fill="#1b4332" stroke="#ffffff" strokeWidth={2.5} />

            {/* Floating SVG Hover Tooltip Card */}
            <g transform={`translate(${tooltipInfo.bx}, ${tooltipInfo.by})`}>
              <rect
                x={0}
                y={0}
                width={tooltipInfo.boxW}
                height={tooltipInfo.boxH}
                rx={10}
                fill="#10281e"
                fillOpacity={0.94}
                stroke="#52b788"
                strokeOpacity={0.45}
                strokeWidth={1}
              />
              <text x={12} y={21} className="fill-emerald-200 text-[12.5px] font-semibold font-mono">
                Band #{hoverIdx + 1} &bull; {tooltipInfo.wl.toFixed(2)} nm
              </text>
              <text x={12} y={42} className="fill-white text-[14.5px] font-bold font-mono">
                Mean: {yMax > 10 ? tooltipInfo.meanVal.toFixed(1) : tooltipInfo.meanVal.toFixed(4)}
              </text>
              {data.mode === "region" && (
                <text x={12} y={62} className="fill-emerald-100/85 text-[12px] font-mono">
                  IQR:{" "}
                  {yMax > 10
                    ? `${data.q25_spectrum[hoverIdx].toFixed(0)}–${data.q75_spectrum[hoverIdx].toFixed(0)}`
                    : `${data.q25_spectrum[hoverIdx].toFixed(3)}–${data.q75_spectrum[hoverIdx].toFixed(3)}`}
                </text>
              )}
            </g>
          </g>
        )}
      </svg>

      {/* Readable Legend & Interactive Readout */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3.5 text-[14.5px] text-stone-700 px-1">
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-2 font-medium">
            <span className="h-3.5 w-3.5 rounded-full bg-[#1b4332]" />
            Mean Signal
          </span>
          {data.mode === "region" && (
            <span className="inline-flex items-center gap-2 font-medium">
              <span className="h-4 w-4 rounded-sm bg-[#2d6a4f]/25 border border-[#2d6a4f]" />
              IQR (25th–75th %)
            </span>
          )}
          <span className="inline-flex items-center gap-2">
            <span className="h-4 w-4 rounded-sm bg-[#d8f3dc] border border-[#95d5b2]" />
            Red-Edge (680–750 nm)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-4 w-4 rounded-sm bg-[#fef3c7] border border-amber-300" />
            Low-SNR Edges
          </span>
        </div>

        <div className="font-mono text-[14px] text-stone-900 bg-stone-100 px-4 py-2 rounded-xl border border-stone-200 tabular-nums">
          {hoverIdx !== null ? (
            <>
              Band #{hoverIdx + 1}: {data.wavelengths[hoverIdx].toFixed(2)} nm &bull; Value:{" "}
              <strong>
                {yMax > 10 ? data.mean_spectrum[hoverIdx].toFixed(1) : data.mean_spectrum[hoverIdx].toFixed(4)}
              </strong>
              {data.mode === "region" && (
                <>
                  {" "}
                  (IQR{" "}
                  {yMax > 10
                    ? `${data.q25_spectrum[hoverIdx].toFixed(0)}–${data.q75_spectrum[hoverIdx].toFixed(0)}`
                    : `${data.q25_spectrum[hoverIdx].toFixed(3)}–${data.q75_spectrum[hoverIdx].toFixed(3)}`}
                  )
                </>
              )}
            </>
          ) : (
            <>Hover across the chart to inspect any of the {data.wavelengths.length} spectral bands</>
          )}
        </div>
      </div>
    </div>
  );
};

export const SpectralChart: React.FC<SpectralChartProps> = ({
  data,
  yAxisLabel = "Calibrated Reflectance",
  showReflectanceThreshold = true,
  sensorBandDescription = "Specim IQ 204 non-uniform bands",
  allowFullscreen = true,
}) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="w-full space-y-2.5">
      {allowFullscreen && (
        <div className="flex items-center justify-end">
          <button
            type="button"
            onClick={() => setExpanded(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl border border-stone-200 bg-[#fafaf8] hover:bg-[#eef5f0] hover:border-[#cfe0d5] text-[#1b4332] text-[14px] font-semibold transition-colors"
          >
            <Maximize2 className="w-4 h-4" /> Expand Chart
          </button>
        </div>
      )}

      <ChartCanvas
        data={data}
        yAxisLabel={yAxisLabel}
        showReflectanceThreshold={showReflectanceThreshold}
        sensorBandDescription={sensorBandDescription}
      />

      <FullscreenModal
        isOpen={expanded}
        onClose={() => setExpanded(false)}
        title={`Spectral Signature — ${data.sample_id}`}
        subtitle={`${yAxisLabel} • ${sensorBandDescription}`}
      >
        <ChartCanvas
          data={data}
          yAxisLabel={yAxisLabel}
          showReflectanceThreshold={showReflectanceThreshold}
          sensorBandDescription={sensorBandDescription}
          isFullscreen
        />
      </FullscreenModal>
    </div>
  );
};
