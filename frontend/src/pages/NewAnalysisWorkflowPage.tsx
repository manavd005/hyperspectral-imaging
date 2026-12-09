import React, { useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Compass,
  Leaf,
  Loader2,
  Play,
  RotateCcw,
  ShieldAlert,
} from "lucide-react";
import { apiClient } from "../api/client";
import { InteractiveImageSelector } from "../components/InteractiveImageSelector";
import { SpectralChart } from "../components/SpectralChart";
import { useToast } from "../components/ToastProvider";
import { ZoomableImage } from "../components/ZoomableImage";
import type {
  IndexScope,
  SampleIndicesResponse,
  SampleMetadataResponse,
  SampleSegmentationResponse,
  SamplesListResponse,
  SampleVisualizationsResponse,
  SpectrumResponse,
  UavFlightAnalysisResponse,
  UavFlightsListResponse,
  UavRegionResponse,
} from "../types/api";

type DatasetTrack = "uav" | "grapevine";
type WorkflowStep = 1 | 2 | 3 | 4 | 5;

const UAV_SUPPORTED_INDEX_LIST = ["NDVI", "NDRE", "GNDVI", "PRI"] as const;
const GRAPEVINE_SUPPORTED_INDEX_LIST = ["NDVI", "NDRE", "GNDVI", "SAVI", "PRI"] as const;

interface UavConfig {
  rgb: boolean;
  cir: boolean;
  swathMask: boolean;
  indices: string[];
  roiEnabled: boolean;
  colStart: number;
  colEnd: number;
  rowStart: number;
  rowEnd: number;
}

interface GrapevineConfig {
  composites: boolean;
  segmentation: boolean;
  indices: string[];
  indexScope: IndexScope;
  spectrumEnabled: boolean;
  spectrumMode: "region" | "single_pixel";
  col: number;
  row: number;
  colStart: number;
  colEnd: number;
  rowStart: number;
  rowEnd: number;
}

interface ExecutedUavPayload {
  track: "uav";
  flightId: string;
  configSnapshot: UavConfig;
  toleranceNm: number;
  analysis: UavFlightAnalysisResponse;
  region: UavRegionResponse | null;
  ranAtIso: string;
  durationSec: number;
  fromCache: boolean;
}

interface ExecutedGrapevinePayload {
  track: "grapevine";
  sampleId: string;
  configSnapshot: GrapevineConfig;
  toleranceNm: number;
  saviL: number;
  metadata: SampleMetadataResponse;
  visualizations: SampleVisualizationsResponse | null;
  segmentation: SampleSegmentationResponse | null;
  indices: SampleIndicesResponse | null;
  spectrum: SpectrumResponse | null;
  ranAtIso: string;
  durationSec: number;
  fromCache: boolean;
}

type ExecutedResult = ExecutedUavPayload | ExecutedGrapevinePayload;

interface NewAnalysisWorkflowPageProps {
  samplesCatalog: SamplesListResponse | null;
  selectedSampleId: string;
  onSelectSample: (id: string) => void;
  uavCatalog: UavFlightsListResponse | null;
  selectedFlightId: string;
  onSelectFlight: (id: string) => void;
}

const STEPS: Array<{ step: WorkflowStep; title: string; subtitle: string }> = [
  { step: 1, title: "Select Dataset", subtitle: "UAV or Leaf POC" },
  { step: 2, title: "Configure", subtitle: "Supported ops" },
  { step: 3, title: "Run Analysis", subtitle: "Live processing" },
  { step: 4, title: "Explore Results", subtitle: "Maps & curves" },
  { step: 5, title: "Summary", subtitle: "Verified findings" },
];

export const NewAnalysisWorkflowPage: React.FC<NewAnalysisWorkflowPageProps> = ({
  samplesCatalog,
  selectedSampleId,
  onSelectSample,
  uavCatalog,
  selectedFlightId,
  onSelectFlight,
}) => {
  const { pushToast } = useToast();
  const [step, setStep] = useState<WorkflowStep>(1);
  const [datasetTrack, setDatasetTrack] = useState<DatasetTrack>("uav");
  const [toleranceNm, setToleranceNm] = useState<number>(20.0);
  const [saviL, setSaviL] = useState<number>(0.5);

  const [uavCfg, setUavCfg] = useState<UavConfig>({
    rgb: true,
    cir: true,
    swathMask: true,
    indices: ["NDVI", "NDRE", "GNDVI", "PRI"],
    roiEnabled: true,
    colStart: 920,
    colEnd: 1520,
    rowStart: 1000,
    rowEnd: 1600,
  });

  const [grapeCfg, setGrapeCfg] = useState<GrapevineConfig>({
    composites: true,
    segmentation: true,
    indices: ["NDVI", "NDRE", "GNDVI", "SAVI", "PRI"],
    indexScope: "inclusive_leaf",
    spectrumEnabled: true,
    spectrumMode: "region",
    col: 256,
    row: 256,
    colStart: 200,
    colEnd: 270,
    rowStart: 200,
    rowEnd: 270,
  });

  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [executedResult, setExecutedResult] = useState<ExecutedResult | null>(null);

  const uavBaseCacheRef = useRef<Map<string, UavFlightAnalysisResponse>>(new Map());
  const fullRunCacheRef = useRef<Map<string, ExecutedResult>>(new Map());

  const uavFlights = uavCatalog?.flights ?? [];
  const activeUavFlight = uavFlights.find((f) => f.flight_id === selectedFlightId) ?? uavFlights[0];
  const grapeSamples = samplesCatalog?.samples ?? [];
  const activeGrapeSample = grapeSamples.find((s) => s.sample_id === selectedSampleId);

  const selectedOpsCount = useMemo(() => {
    if (datasetTrack === "uav") {
      return (
        (uavCfg.rgb ? 1 : 0) +
        (uavCfg.cir ? 1 : 0) +
        (uavCfg.swathMask ? 1 : 0) +
        uavCfg.indices.length +
        (uavCfg.roiEnabled ? 1 : 0)
      );
    }
    return (
      (grapeCfg.composites ? 1 : 0) +
      (grapeCfg.segmentation ? 1 : 0) +
      grapeCfg.indices.length +
      (grapeCfg.spectrumEnabled ? 1 : 0)
    );
  }, [datasetTrack, uavCfg, grapeCfg]);

  const datasetReady =
    datasetTrack === "uav" ? Boolean(uavCatalog?.available && activeUavFlight) : Boolean(activeGrapeSample?.available_locally);

  const currentRunSignature = useMemo(() => {
    if (datasetTrack === "uav") {
      return JSON.stringify({ track: "uav", flight: activeUavFlight?.flight_id, tol: toleranceNm, cfg: uavCfg });
    }
    return JSON.stringify({ track: "grapevine", sample: selectedSampleId, tol: toleranceNm, saviL, cfg: grapeCfg });
  }, [datasetTrack, activeUavFlight, selectedSampleId, toleranceNm, saviL, uavCfg, grapeCfg]);

  const handleToggleIndex = (idxName: string) => {
    if (datasetTrack === "uav") {
      setUavCfg((prev) => ({
        ...prev,
        indices: prev.indices.includes(idxName)
          ? prev.indices.filter((x) => x !== idxName)
          : [...prev.indices, idxName],
      }));
    } else {
      setGrapeCfg((prev) => ({
        ...prev,
        indices: prev.indices.includes(idxName)
          ? prev.indices.filter((x) => x !== idxName)
          : [...prev.indices, idxName],
      }));
    }
  };

  const handleRunAnalysis = async (forceRefresh = false) => {
    setRunError(null);
    if (!datasetReady) {
      const msg = "Selected dataset is not available locally on disk.";
      setRunError(msg);
      pushToast("warning", "Dataset Unavailable", msg);
      return;
    }
    if (selectedOpsCount === 0) {
      const msg = "Please select at least one analysis operation before running.";
      setRunError(msg);
      pushToast("warning", "No Operations Selected", msg);
      return;
    }

    if (!forceRefresh) {
      const cached = fullRunCacheRef.current.get(currentRunSignature);
      if (cached) {
        setExecutedResult({ ...cached, fromCache: true });
        setStep(4);
        pushToast(
          "info",
          "Loaded Cached Workflow Results",
          cached.track === "uav"
            ? `${cached.analysis.display_name} retrieved cleanly from session cache.`
            : `Grapevine ${cached.sampleId} retrieved cleanly from session cache.`,
        );
        return;
      }
    }

    setIsRunning(true);
    const t0 = performance.now();

    try {
      if (datasetTrack === "uav") {
        const fid = activeUavFlight!.flight_id;
        const baseKey = `${fid}:${toleranceNm.toFixed(1)}`;
        let analysis = !forceRefresh ? uavBaseCacheRef.current.get(baseKey) : undefined;
        if (!analysis) {
          analysis = await apiClient.getUavFlightAnalysis(fid, toleranceNm);
          uavBaseCacheRef.current.set(baseKey, analysis);
        }

        let region: UavRegionResponse | null = null;
        if (uavCfg.roiEnabled) {
          region = await apiClient.extractUavRegion(fid, {
            mode: "region",
            col_start: uavCfg.colStart,
            col_end: uavCfg.colEnd,
            row_start: uavCfg.rowStart,
            row_end: uavCfg.rowEnd,
          });
        }

        const durationSec = Number(((performance.now() - t0) / 1000).toFixed(2));
        const payload: ExecutedUavPayload = {
          track: "uav",
          flightId: fid,
          configSnapshot: { ...uavCfg, indices: [...uavCfg.indices] },
          toleranceNm,
          analysis,
          region,
          ranAtIso: new Date().toLocaleTimeString(),
          durationSec,
          fromCache: false,
        };
        fullRunCacheRef.current.set(currentRunSignature, payload);
        setExecutedResult(payload);
        setStep(4);
        pushToast(
          "success",
          "UAV Analysis Complete",
          `${analysis.display_name} processed live in ${durationSec}s.`,
        );
      } else {
        const sid = selectedSampleId;
        const metaPromise = apiClient.getSampleMetadata(sid);
        const visPromise =
          grapeCfg.composites || grapeCfg.segmentation || grapeCfg.spectrumEnabled
            ? apiClient.getSampleVisualizations(sid, toleranceNm)
            : Promise.resolve(null);
        const segPromise = grapeCfg.segmentation
          ? apiClient.getSampleSegmentation(sid, toleranceNm)
          : Promise.resolve(null);
        const idxPromise =
          grapeCfg.indices.length > 0
            ? apiClient.getSampleIndices(sid, grapeCfg.indexScope, toleranceNm, saviL)
            : Promise.resolve(null);
        const specPromise = grapeCfg.spectrumEnabled
          ? apiClient.extractSpectrum(
              sid,
              grapeCfg.spectrumMode === "single_pixel"
                ? { mode: "single_pixel", col: grapeCfg.col, row: grapeCfg.row }
                : {
                    mode: "region",
                    col_start: grapeCfg.colStart,
                    col_end: grapeCfg.colEnd,
                    row_start: grapeCfg.rowStart,
                    row_end: grapeCfg.rowEnd,
                  },
            )
          : Promise.resolve(null);

        const [metadata, visualizations, segmentation, indices, spectrum] = await Promise.all([
          metaPromise,
          visPromise,
          segPromise,
          idxPromise,
          specPromise,
        ]);

        const durationSec = Number(((performance.now() - t0) / 1000).toFixed(2));
        const payload: ExecutedGrapevinePayload = {
          track: "grapevine",
          sampleId: sid,
          configSnapshot: { ...grapeCfg, indices: [...grapeCfg.indices] },
          toleranceNm,
          saviL,
          metadata,
          visualizations,
          segmentation,
          indices,
          spectrum,
          ranAtIso: new Date().toLocaleTimeString(),
          durationSec,
          fromCache: false,
        };
        fullRunCacheRef.current.set(currentRunSignature, payload);
        setExecutedResult(payload);
        setStep(4);
        pushToast("success", "Leaf Analysis Complete", `Grapevine ${sid} processed live in ${durationSec}s.`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Analysis failed while calling FastAPI backend.";
      setRunError(msg);
      pushToast("error", "Analysis Execution Failed", msg);
    } finally {
      setIsRunning(false);
    }
  };

  const handleUpdateUavRegionInResults = async (c0: number, c1: number, r0: number, r1: number) => {
    if (!executedResult || executedResult.track !== "uav") return;
    setUavCfg((prev) => ({ ...prev, colStart: c0, colEnd: c1, rowStart: r0, rowEnd: r1 }));
    setRunError(null);
    try {
      const reg = await apiClient.extractUavRegion(executedResult.flightId, {
        mode: "region",
        col_start: c0,
        col_end: c1,
        row_start: r0,
        row_end: r1,
      });
      setExecutedResult({
        ...executedResult,
        configSnapshot: { ...executedResult.configSnapshot, colStart: c0, colEnd: c1, rowStart: r0, rowEnd: r1 },
        region: reg,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Selected box fell outside the imaged flight swath.";
      setRunError(msg);
      pushToast("error", "UAV Region Update Failed", msg);
    }
  };

  const handleUpdateGrapeSpectrumInResults = async (
    mode: "single_pixel" | "region",
    c: number,
    r: number,
    c0: number,
    c1: number,
    r0: number,
    r1: number,
  ) => {
    if (!executedResult || executedResult.track !== "grapevine") return;
    setGrapeCfg((prev) => ({ ...prev, spectrumMode: mode, col: c, row: r, colStart: c0, colEnd: c1, rowStart: r0, rowEnd: r1 }));
    setRunError(null);
    try {
      const spec = await apiClient.extractSpectrum(
        executedResult.sampleId,
        mode === "single_pixel"
          ? { mode: "single_pixel", col: c, row: r }
          : { mode: "region", col_start: c0, col_end: c1, row_start: r0, row_end: r1 },
      );
      setExecutedResult({
        ...executedResult,
        configSnapshot: {
          ...executedResult.configSnapshot,
          spectrumMode: mode,
          col: c,
          row: r,
          colStart: c0,
          colEnd: c1,
          rowStart: r0,
          rowEnd: r1,
        },
        spectrum: spec,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to extract spectrum at selected location.";
      setRunError(msg);
      pushToast("error", "Spectrum Update Failed", msg);
    }
  };

  const canVisitStep = (target: WorkflowStep): boolean => {
    if (target <= 3) return true;
    return executedResult !== null;
  };

  return (
    <div className="space-y-9">
      {/* Workflow Header & 5-Step Connected Progress Bar */}
      <section className="surface-card p-7 lg:p-9 space-y-6">
        <div className="flex items-start justify-between flex-wrap gap-4">
          <div>
            <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
              Hyperspectral Analysis Workflow
            </h2>
            <p className="text-[17px] text-stone-600 mt-2 leading-relaxed">
              Follow five structured steps to inspect aerial vineyard strips or calibrated benchtop grapevine leaves.
            </p>
          </div>
          {executedResult && (
            <span className="px-4 py-2 rounded-full bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5] text-[14.5px] font-semibold tabular-nums">
              Last Run: {executedResult.track === "uav" ? "UAVINE Flight Line 11" : `Grapevine ${executedResult.sampleId}`} ({executedResult.durationSec}s)
            </span>
          )}
        </div>

        <ol className="grid grid-cols-1 sm:grid-cols-5 gap-3.5">
          {STEPS.map((item) => {
            const isCurrent = step === item.step;
            const isCompleted = item.step < step || (item.step >= 4 && executedResult !== null && step > item.step);
            const enabled = canVisitStep(item.step);
            return (
              <li key={item.step}>
                <button
                  type="button"
                  disabled={!enabled}
                  onClick={() => enabled && setStep(item.step)}
                  className={`w-full flex items-center gap-3.5 px-4 py-4 rounded-xl border text-left transition-all duration-150 ${
                    isCurrent
                      ? "bg-[#1b4332] text-white border-[#1b4332] shadow-sm"
                      : isCompleted
                        ? "bg-[#eef5f0] text-[#1b4332] border-[#cfe0d5] hover:bg-[#e1eee6]"
                        : enabled
                          ? "bg-[#fafaf8] text-stone-800 border-stone-200 hover:bg-stone-100"
                          : "bg-stone-50 text-stone-400 border-stone-200 cursor-not-allowed"
                  }`}
                >
                  <span
                    className={`w-9 h-9 rounded-full flex items-center justify-center text-[15px] font-bold shrink-0 ${
                      isCurrent
                        ? "bg-white text-[#1b4332]"
                        : isCompleted
                          ? "bg-[#2d6a4f] text-white"
                          : "bg-stone-200 text-stone-700"
                    }`}
                  >
                    {isCompleted ? <Check className="w-4.5 h-4.5" /> : item.step}
                  </span>
                  <div className="min-w-0">
                    <div className="text-[15.5px] font-bold leading-tight truncate">{item.title}</div>
                    <div
                      className={`text-[13.5px] mt-0.5 truncate ${
                        isCurrent ? "text-emerald-100/85" : isCompleted ? "text-[#2d6a4f]" : "text-stone-500"
                      }`}
                    >
                      {item.subtitle}
                    </div>
                  </div>
                </button>
              </li>
            );
          })}
        </ol>
      </section>

      {runError && (
        <div className="rounded-2xl border border-red-300 bg-red-50 p-6 text-[16px] text-red-950 flex items-start gap-3.5">
          <AlertCircle className="w-6 h-6 shrink-0 text-red-700 mt-0.5" />
          <div>
            <div className="font-bold text-[18px]">Workflow Error</div>
            <p className="mt-1 text-[15.5px]">{runError}</p>
          </div>
        </div>
      )}

      {/* ===================================================================== */}
      {/* STEP 1: SELECT DATASET */}
      {/* ===================================================================== */}
      {step === 1 && (
        <section className="space-y-7">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* UAVINE Option */}
            <div
              onClick={() => setDatasetTrack("uav")}
              className={`kpi-card cursor-pointer rounded-2xl border-2 p-7 lg:p-8 bg-white shadow-xs transition-all duration-150 ${
                datasetTrack === "uav"
                  ? "border-[#2d6a4f] ring-4 ring-[#2d6a4f]/10"
                  : "border-stone-200 hover:border-stone-300"
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-4">
                  <div className="h-13 w-13 rounded-2xl bg-[#eef5f0] border border-[#cfe0d5] flex items-center justify-center text-[#1b4332] shrink-0">
                    <Compass className="w-7 h-7" />
                  </div>
                  <div>
                    <h3 className="text-[22px] font-bold text-stone-950">UAVINE Flight Line 11 (Drone)</h3>
                    <p className="text-[15px] text-stone-600 mt-0.5">Korinthos Vineyard, Greece &bull; Day 2 (2023-07-11)</p>
                  </div>
                </div>
                <span
                  className={`px-3.5 py-1 rounded-full text-[13.5px] font-semibold shrink-0 ${
                    uavCatalog?.available ? "bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5]" : "bg-amber-100 text-amber-900"
                  }`}
                >
                  {uavCatalog?.available ? `${uavFlights.length} Flight Ready` : "Unavailable"}
                </span>
              </div>

              <p className="mt-5 text-[16px] text-stone-700 leading-relaxed">
                Georectified aerial pushbroom strip captured at 3 cm/px ground sampling distance using a Specim AFX-10 camera.
              </p>

              <div className="mt-6 grid grid-cols-2 gap-3.5 text-[15px]">
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Cube Dimensions</div>
                  <div className="font-mono font-bold text-stone-900 mt-1 tabular-nums">2594 &times; 2444 &times; 224</div>
                </div>
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Wavelength Span</div>
                  <div className="font-mono font-bold text-stone-900 mt-1 tabular-nums">397.67&ndash;1003.82 nm</div>
                </div>
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Radiometric Unit</div>
                  <div className="font-semibold text-stone-900 mt-1">Calibrated Radiance</div>
                </div>
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Spatial Reference</div>
                  <div className="font-semibold text-stone-900 mt-1">UTM 34N (0.03 m)</div>
                </div>
              </div>

              {uavFlights.length > 0 && (
                <div className="mt-6 pt-5 border-t border-stone-100" onClick={(e) => e.stopPropagation()}>
                  <label className="block text-[15px] font-semibold text-stone-700 mb-2">Flight Line File</label>
                  <select
                    value={selectedFlightId}
                    onChange={(e) => {
                      setDatasetTrack("uav");
                      onSelectFlight(e.target.value);
                    }}
                    className="w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-4 py-3 text-[15.5px] font-medium text-stone-900"
                  >
                    {uavFlights.map((f) => (
                      <option key={f.flight_id} value={f.flight_id}>
                        {f.display_name} ({f.dat_size_mb.toFixed(0)} MB)
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {/* Grapevine POC Option */}
            <div
              onClick={() => setDatasetTrack("grapevine")}
              className={`kpi-card cursor-pointer rounded-2xl border-2 p-7 lg:p-8 bg-white shadow-xs transition-all duration-150 ${
                datasetTrack === "grapevine"
                  ? "border-[#2d6a4f] ring-4 ring-[#2d6a4f]/10"
                  : "border-stone-200 hover:border-stone-300"
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-4">
                  <div className="h-13 w-13 rounded-2xl bg-[#eef5f0] border border-[#cfe0d5] flex items-center justify-center text-[#1b4332] shrink-0">
                    <Leaf className="w-7 h-7" />
                  </div>
                  <div>
                    <h3 className="text-[22px] font-bold text-stone-950">Grapevine Leaf POC (8 Cubes)</h3>
                    <p className="text-[15px] text-stone-600 mt-0.5">DOI: 10.57745/WW7TY7 &bull; Acquired 2020-09-10</p>
                  </div>
                </div>
                <span
                  className={`px-3.5 py-1 rounded-full text-[13.5px] font-semibold shrink-0 ${
                    samplesCatalog?.dataset_availability.all_present
                      ? "bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5]"
                      : "bg-amber-100 text-amber-900"
                  }`}
                >
                  {samplesCatalog?.dataset_availability.available_sample_ids.length ?? 0}/8 Ready
                </span>
              </div>

              <p className="mt-5 text-[16px] text-stone-700 leading-relaxed">
                Controlled halogen benchtop leaf cubes (Specim IQ) calibrated against Spectralon SRS-40-010 reflectance references.
              </p>

              <div className="mt-6 grid grid-cols-2 gap-3.5 text-[15px]">
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Cube Dimensions</div>
                  <div className="font-mono font-bold text-stone-900 mt-1 tabular-nums">512 &times; 512 &times; 204</div>
                </div>
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Wavelength Span</div>
                  <div className="font-mono font-bold text-stone-900 mt-1 tabular-nums">397.32&ndash;1003.58 nm</div>
                </div>
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Radiometric Unit</div>
                  <div className="font-semibold text-stone-900 mt-1">Surface Reflectance</div>
                </div>
                <div className="p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                  <div className="text-[13px] font-medium text-stone-500">Active Leaf Label</div>
                  <div className="font-semibold text-stone-900 mt-1">
                    {activeGrapeSample ? `${activeGrapeSample.variety} (${activeGrapeSample.condition})` : selectedSampleId}
                  </div>
                </div>
              </div>

              <div className="mt-6 pt-5 border-t border-stone-100" onClick={(e) => e.stopPropagation()}>
                <label htmlFor="wf-grape-select" className="block text-[15px] font-semibold text-stone-700 mb-2">
                  Select Sample Cube (1 of 8)
                </label>
                <select
                  id="wf-grape-select"
                  value={selectedSampleId}
                  onChange={(e) => {
                    setDatasetTrack("grapevine");
                    onSelectSample(e.target.value);
                  }}
                  className="w-full rounded-xl border border-stone-300 bg-[#fafaf8] px-4 py-3 text-[15.5px] font-medium text-stone-900"
                >
                  {grapeSamples.map((s) => (
                    <option key={s.sample_id} value={s.sample_id}>
                      {s.sample_id} — {s.variety} ({s.plot_location}) — {s.condition}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              disabled={!datasetReady}
              onClick={() => setStep(2)}
              className="inline-flex items-center gap-2.5 px-7 py-3.5 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] disabled:bg-stone-300 text-white font-semibold text-[16px] shadow-xs transition-colors"
            >
              Continue to Configure Analysis <ArrowRight className="w-5 h-5" />
            </button>
          </div>
        </section>
      )}

      {/* ===================================================================== */}
      {/* STEP 2: CONFIGURE ANALYSIS */}
      {/* ===================================================================== */}
      {step === 2 && (
        <section className="surface-card p-7 lg:p-8 space-y-7">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-stone-200 pb-6">
            <div>
              <h3 className="text-[28px] font-bold text-stone-950 tracking-tight">
                Configure Processing &mdash; {datasetTrack === "uav" ? "UAVINE Flight Line 11" : `Grapevine ${selectedSampleId}`}
              </h3>
              <p className="text-[16px] text-stone-600 mt-1.5">
                Only operations scientifically valid for this sensor’s wavelength grid and radiometry are shown.
              </p>
            </div>
            <span className="px-4 py-2 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[15px] font-semibold border border-[#cfe0d5] tabular-nums">
              {selectedOpsCount} operations selected
            </span>
          </div>

          {datasetTrack === "uav" ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-7">
              <div className="space-y-4">
                <h4 className="text-[20px] font-bold text-stone-950">Aerial Imagery &amp; Swath Masking</h4>
                {[
                  {
                    key: "rgb" as const,
                    title: "RGB Visualization",
                    desc: "True-color aerial composite from bands near 650 / 550 / 465 nm.",
                    checked: uavCfg.rgb,
                    toggle: () => setUavCfg((p) => ({ ...p, rgb: !p.rgb })),
                  },
                  {
                    key: "cir" as const,
                    title: "CIR False-Color Visualization",
                    desc: "Maps NIR (~800 nm) to red so vineyard rows stand out sharply.",
                    checked: uavCfg.cir,
                    toggle: () => setUavCfg((p) => ({ ...p, cir: !p.cir })),
                  },
                  {
                    key: "swathMask" as const,
                    title: "Valid Swath Masking & Canopy Condition Tiers",
                    desc: "Masks zero-padded borders and groups valid swath pixels into optical NDVI tiers.",
                    checked: uavCfg.swathMask,
                    toggle: () => setUavCfg((p) => ({ ...p, swathMask: !p.swathMask })),
                  },
                  {
                    key: "roiEnabled" as const,
                    title: "Optional Rectangular Region Selection",
                    desc: "Extracts UTM extent, regional index means, and 224-band radiance signature.",
                    checked: uavCfg.roiEnabled,
                    toggle: () => setUavCfg((p) => ({ ...p, roiEnabled: !p.roiEnabled })),
                  },
                ].map((opt) => (
                  <label
                    key={opt.key}
                    className={`flex items-start gap-4 p-4.5 rounded-xl border transition-colors ${
                      opt.checked ? "bg-[#f4f8f5] border-[#bfd7c7]" : "bg-[#fafaf8] border-stone-200"
                    }`}
                  >
                    <input type="checkbox" checked={opt.checked} onChange={opt.toggle} className="mt-1 h-5 w-5 accent-[#2d6a4f]" />
                    <div>
                      <div className="text-[16.5px] font-semibold text-stone-950">{opt.title}</div>
                      <div className="text-[14.5px] text-stone-600 mt-0.5 leading-relaxed">{opt.desc}</div>
                    </div>
                  </label>
                ))}

                {uavCfg.roiEnabled && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5 p-4.5 rounded-xl bg-stone-50 border border-stone-200 text-[15px]">
                    <label>
                      <span className="text-stone-700 font-semibold text-[13.5px]">Col Start</span>
                      <input
                        type="number"
                        value={uavCfg.colStart}
                        onChange={(e) => setUavCfg((p) => ({ ...p, colStart: Number(e.target.value) }))}
                        className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                      />
                    </label>
                    <label>
                      <span className="text-stone-700 font-semibold text-[13.5px]">Col End</span>
                      <input
                        type="number"
                        value={uavCfg.colEnd}
                        onChange={(e) => setUavCfg((p) => ({ ...p, colEnd: Number(e.target.value) }))}
                        className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                      />
                    </label>
                    <label>
                      <span className="text-stone-700 font-semibold text-[13.5px]">Row Start</span>
                      <input
                        type="number"
                        value={uavCfg.rowStart}
                        onChange={(e) => setUavCfg((p) => ({ ...p, rowStart: Number(e.target.value) }))}
                        className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                      />
                    </label>
                    <label>
                      <span className="text-stone-700 font-semibold text-[13.5px]">Row End</span>
                      <input
                        type="number"
                        value={uavCfg.rowEnd}
                        onChange={(e) => setUavCfg((p) => ({ ...p, rowEnd: Number(e.target.value) }))}
                        className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                      />
                    </label>
                  </div>
                )}
              </div>

              <div className="space-y-4">
                <h4 className="text-[20px] font-bold text-stone-950">Supported Radiance-Ratio Indices</h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  {UAV_SUPPORTED_INDEX_LIST.map((idx) => {
                    const checked = uavCfg.indices.includes(idx);
                    return (
                      <label
                        key={idx}
                        className={`flex items-center gap-3.5 p-4.5 rounded-xl border transition-colors ${
                          checked ? "bg-[#f4f8f5] border-[#bfd7c7]" : "bg-[#fafaf8] border-stone-200"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => handleToggleIndex(idx)}
                          className="h-5 w-5 accent-[#2d6a4f]"
                        />
                        <span className="text-[16.5px] font-bold text-stone-950">{idx}</span>
                      </label>
                    );
                  })}
                </div>

                <div className="rounded-xl bg-amber-50 border border-amber-200 p-5 text-[15px] text-amber-950 leading-relaxed">
                  <strong>Excluded Automatically for Radiance Cube:</strong>
                  <ul className="list-disc pl-5 mt-2 space-y-1.5">
                    <li>
                      <strong>SAVI:</strong> Requires [0, 1] surface reflectance scale; additive soil factor L is invalid on scaled radiance.
                    </li>
                    <li>
                      <strong>NDWI (1240 nm):</strong> Requires SWIR bands outside Specim AFX-10’s 1003.82 nm upper bound.
                    </li>
                  </ul>
                </div>

                <div className="p-5 rounded-xl bg-[#fafaf8] border border-stone-200 text-[15.5px]">
                  <div className="flex justify-between mb-2.5">
                    <label className="font-semibold text-stone-800">Wavelength Matching Tolerance</label>
                    <span className="font-mono font-bold text-stone-950 tabular-nums">{toleranceNm.toFixed(1)} nm</span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={30}
                    step={0.5}
                    value={toleranceNm}
                    onChange={(e) => setToleranceNm(Number(e.target.value))}
                    className="w-full accent-[#2d6a4f]"
                  />
                </div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-7">
              <div className="space-y-4">
                <h4 className="text-[20px] font-bold text-stone-950">Leaf Composites, Segmentation &amp; Spectra</h4>
                <label
                  className={`flex items-start gap-4 p-4.5 rounded-xl border ${
                    grapeCfg.composites ? "bg-[#f4f8f5] border-[#bfd7c7]" : "bg-[#fafaf8] border-stone-200"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={grapeCfg.composites}
                    onChange={(e) => setGrapeCfg((p) => ({ ...p, composites: e.target.checked }))}
                    className="mt-1 h-5 w-5 accent-[#2d6a4f]"
                  />
                  <div>
                    <div className="text-[16.5px] font-semibold text-stone-950">RGB &amp; CIR Visualizations</div>
                    <div className="text-[14.5px] text-stone-600 mt-0.5 leading-relaxed">
                      Calibrated true-color RGB and near-infrared CIR leaf views.
                    </div>
                  </div>
                </label>

                <label
                  className={`flex items-start gap-4 p-4.5 rounded-xl border ${
                    grapeCfg.segmentation ? "bg-[#f4f8f5] border-[#bfd7c7]" : "bg-[#fafaf8] border-stone-200"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={grapeCfg.segmentation}
                    onChange={(e) => setGrapeCfg((p) => ({ ...p, segmentation: e.target.checked }))}
                    className="mt-1 h-5 w-5 accent-[#2d6a4f]"
                  />
                  <div>
                    <div className="text-[16.5px] font-semibold text-stone-950">Conservative &amp; Inclusive Segmentation</div>
                    <div className="text-[14.5px] text-stone-600 mt-0.5 leading-relaxed">
                      5-class strict core vs. 7-class margin, glare &amp; shadow separation.
                    </div>
                  </div>
                </label>

                <label
                  className={`flex items-start gap-4 p-4.5 rounded-xl border ${
                    grapeCfg.spectrumEnabled ? "bg-[#f4f8f5] border-[#bfd7c7]" : "bg-[#fafaf8] border-stone-200"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={grapeCfg.spectrumEnabled}
                    onChange={(e) => setGrapeCfg((p) => ({ ...p, spectrumEnabled: e.target.checked }))}
                    className="mt-1 h-5 w-5 accent-[#2d6a4f]"
                  />
                  <div>
                    <div className="text-[16.5px] font-semibold text-stone-950">204-Band Spectral Extraction</div>
                    <div className="text-[14.5px] text-stone-600 mt-0.5 leading-relaxed">
                      Extracts unclipped Specim IQ reflectance curve for a pixel or ROI.
                    </div>
                  </div>
                </label>

                {grapeCfg.spectrumEnabled && (
                  <div className="p-4.5 rounded-xl bg-stone-50 border border-stone-200 space-y-3.5 text-[15px]">
                    <div className="flex gap-2.5">
                      <button
                        type="button"
                        onClick={() => setGrapeCfg((p) => ({ ...p, spectrumMode: "region" }))}
                        className={`px-4 py-2 rounded-xl font-semibold ${
                          grapeCfg.spectrumMode === "region" ? "bg-[#2d6a4f] text-white" : "bg-white border border-stone-300 text-stone-800"
                        }`}
                      >
                        Rectangular ROI
                      </button>
                      <button
                        type="button"
                        onClick={() => setGrapeCfg((p) => ({ ...p, spectrumMode: "single_pixel" }))}
                        className={`px-4 py-2 rounded-xl font-semibold ${
                          grapeCfg.spectrumMode === "single_pixel" ? "bg-[#2d6a4f] text-white" : "bg-white border border-stone-300 text-stone-800"
                        }`}
                      >
                        Single Pixel
                      </button>
                    </div>
                    {grapeCfg.spectrumMode === "single_pixel" ? (
                      <div className="grid grid-cols-2 gap-3.5">
                        <label>
                          <span className="text-[13.5px] font-semibold text-stone-700">Col X (0&ndash;511)</span>
                          <input
                            type="number"
                            value={grapeCfg.col}
                            onChange={(e) => setGrapeCfg((p) => ({ ...p, col: Number(e.target.value) }))}
                            className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                          />
                        </label>
                        <label>
                          <span className="text-[13.5px] font-semibold text-stone-700">Row Y (0&ndash;511)</span>
                          <input
                            type="number"
                            value={grapeCfg.row}
                            onChange={(e) => setGrapeCfg((p) => ({ ...p, row: Number(e.target.value) }))}
                            className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                          />
                        </label>
                      </div>
                    ) : (
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        <label>
                          <span className="text-[13.5px] font-semibold text-stone-700">Col Start</span>
                          <input
                            type="number"
                            value={grapeCfg.colStart}
                            onChange={(e) => setGrapeCfg((p) => ({ ...p, colStart: Number(e.target.value) }))}
                            className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                          />
                        </label>
                        <label>
                          <span className="text-[13.5px] font-semibold text-stone-700">Col End</span>
                          <input
                            type="number"
                            value={grapeCfg.colEnd}
                            onChange={(e) => setGrapeCfg((p) => ({ ...p, colEnd: Number(e.target.value) }))}
                            className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                          />
                        </label>
                        <label>
                          <span className="text-[13.5px] font-semibold text-stone-700">Row Start</span>
                          <input
                            type="number"
                            value={grapeCfg.rowStart}
                            onChange={(e) => setGrapeCfg((p) => ({ ...p, rowStart: Number(e.target.value) }))}
                            className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                          />
                        </label>
                        <label>
                          <span className="text-[13.5px] font-semibold text-stone-700">Row End</span>
                          <input
                            type="number"
                            value={grapeCfg.rowEnd}
                            onChange={(e) => setGrapeCfg((p) => ({ ...p, rowEnd: Number(e.target.value) }))}
                            className="mt-1.5 w-full rounded-xl border border-stone-300 bg-white px-3 py-2 font-mono text-[15px]"
                          />
                        </label>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="space-y-4">
                <h4 className="text-[20px] font-bold text-stone-950">Supported Reflectance Indices</h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  {GRAPEVINE_SUPPORTED_INDEX_LIST.map((idx) => {
                    const checked = grapeCfg.indices.includes(idx);
                    return (
                      <label
                        key={idx}
                        className={`flex items-center gap-3.5 p-4.5 rounded-xl border ${
                          checked ? "bg-[#f4f8f5] border-[#bfd7c7]" : "bg-[#fafaf8] border-stone-200"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => handleToggleIndex(idx)}
                          className="h-5 w-5 accent-[#2d6a4f]"
                        />
                        <span className="text-[16.5px] font-bold text-stone-950">{idx}</span>
                      </label>
                    );
                  })}
                </div>

                {grapeCfg.indices.length > 0 && (
                  <div className="p-5 rounded-xl bg-[#fafaf8] border border-stone-200 space-y-4 text-[15.5px]">
                    <div>
                      <label className="font-semibold text-stone-800 block mb-2">Statistics Region Scope</label>
                      <select
                        value={grapeCfg.indexScope}
                        onChange={(e) => setGrapeCfg((p) => ({ ...p, indexScope: e.target.value as IndexScope }))}
                        className="w-full rounded-xl border border-stone-300 bg-white px-4 py-3 text-[15.5px] font-medium"
                      >
                        <option value="inclusive_leaf">Inclusive Leaf (Core + Margins)</option>
                        <option value="conservative_leaf">Conservative Leaf Interior</option>
                        <option value="full_scene">Full 512&times;512 Scene</option>
                      </select>
                    </div>
                    {grapeCfg.indices.includes("SAVI") && (
                      <div>
                        <div className="flex justify-between mb-2">
                          <label className="font-semibold text-stone-800">SAVI Soil Factor (L)</label>
                          <span className="font-mono font-bold tabular-nums">{saviL.toFixed(2)}</span>
                        </div>
                        <input
                          type="range"
                          min={0.1}
                          max={1.0}
                          step={0.05}
                          value={saviL}
                          onChange={(e) => setSaviL(Number(e.target.value))}
                          className="w-full accent-[#2d6a4f]"
                        />
                      </div>
                    )}
                  </div>
                )}

                <div className="rounded-xl bg-amber-50 border border-amber-200 p-5 text-[15px] text-amber-950 leading-relaxed">
                  <strong>Excluded Automatically:</strong> Gao <strong>NDWI (1240 nm)</strong> requires SWIR wavelengths outside Specim IQ’s 1003.58 nm upper bound.
                </div>
              </div>
            </div>
          )}

          <div className="flex items-center justify-between pt-5 border-t border-stone-200">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl border border-stone-300 bg-white hover:bg-stone-50 text-stone-800 font-semibold text-[16px]"
            >
              <ArrowLeft className="w-4.5 h-4.5" /> Back
            </button>
            <button
              type="button"
              disabled={selectedOpsCount === 0}
              onClick={() => setStep(3)}
              className="inline-flex items-center gap-2 px-7 py-3.5 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] disabled:bg-stone-300 text-white font-semibold text-[16px]"
            >
              Review &amp; Run ({selectedOpsCount}) <ArrowRight className="w-4.5 h-4.5" />
            </button>
          </div>
        </section>
      )}

      {/* ===================================================================== */}
      {/* STEP 3: RUN ANALYSIS */}
      {/* ===================================================================== */}
      {step === 3 && (
        <section className="surface-card p-7 lg:p-8 space-y-7">
          <div>
            <h3 className="text-[28px] font-bold text-stone-950 tracking-tight">Execute Verified Pipeline</h3>
            <p className="text-[16px] text-stone-600 mt-1.5">
              Clicking <strong>Run Analysis</strong> sends only the selected operations to the FastAPI backend over verified hyperspectral files.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-[16px]">
            <div className="p-6 rounded-2xl bg-[#fafaf8] border border-stone-200 space-y-2">
              <div className="text-[13px] font-semibold uppercase tracking-wider text-stone-500">Target Dataset</div>
              <div className="font-bold text-stone-950 text-[20px]">
                {datasetTrack === "uav"
                  ? `UAVINE — ${activeUavFlight?.display_name ?? selectedFlightId}`
                  : `Grapevine POC — ${selectedSampleId} (${activeGrapeSample?.variety}, ${activeGrapeSample?.condition})`}
              </div>
              <div className="text-[15px] text-stone-600">
                {datasetTrack === "uav"
                  ? "Memory-mapped 2594×2444×224 BIL radiance cube (UTM Zone 34N)"
                  : "MD5-authenticated 512×512×204 Specim IQ reflectance cube"}
              </div>
            </div>

            <div className="p-6 rounded-2xl bg-[#fafaf8] border border-stone-200 space-y-3">
              <div className="text-[13px] font-semibold uppercase tracking-wider text-stone-500">Queued Operations</div>
              <div className="flex flex-wrap gap-2.5">
                {datasetTrack === "uav" ? (
                  <>
                    {uavCfg.rgb && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        RGB
                      </span>
                    )}
                    {uavCfg.cir && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        CIR
                      </span>
                    )}
                    {uavCfg.swathMask && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        Swath Mask &amp; Tiers
                      </span>
                    )}
                    {uavCfg.indices.map((i) => (
                      <span
                        key={i}
                        className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]"
                      >
                        {i}
                      </span>
                    ))}
                    {uavCfg.roiEnabled && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        Region ROI ({uavCfg.colStart}..{uavCfg.colEnd}, {uavCfg.rowStart}..{uavCfg.rowEnd})
                      </span>
                    )}
                  </>
                ) : (
                  <>
                    {grapeCfg.composites && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        RGB &amp; CIR
                      </span>
                    )}
                    {grapeCfg.segmentation && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        Conservative &amp; Inclusive Masks
                      </span>
                    )}
                    {grapeCfg.indices.map((i) => (
                      <span
                        key={i}
                        className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]"
                      >
                        {i}
                      </span>
                    ))}
                    {grapeCfg.spectrumEnabled && (
                      <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
                        Spectrum ({grapeCfg.spectrumMode})
                      </span>
                    )}
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4 pt-5 border-t border-stone-200">
            <button
              type="button"
              disabled={isRunning}
              onClick={() => setStep(2)}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl border border-stone-300 bg-white hover:bg-stone-50 text-stone-800 font-semibold text-[16px]"
            >
              <ArrowLeft className="w-4.5 h-4.5" /> Edit Configuration
            </button>

            <div className="flex items-center gap-3.5">
              {fullRunCacheRef.current.has(currentRunSignature) && (
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() => handleRunAnalysis(true)}
                  className="inline-flex items-center gap-2 px-5 py-3.5 rounded-xl border border-stone-300 bg-white hover:bg-stone-50 text-stone-800 text-[16px] font-semibold"
                >
                  <RotateCcw className="w-4.5 h-4.5" /> Force Re-run
                </button>
              )}
              <button
                type="button"
                disabled={isRunning}
                onClick={() => handleRunAnalysis(false)}
                className="inline-flex items-center gap-2.5 px-7 py-3.5 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] disabled:bg-[#2d6a4f]/65 text-white font-semibold text-[16.5px] shadow-sm transition-colors"
              >
                {isRunning ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" /> Processing Cube on Backend...
                  </>
                ) : (
                  <>
                    <Play className="w-5 h-5" /> Run Analysis
                  </>
                )}
              </button>
            </div>
          </div>
        </section>
      )}

      {/* ===================================================================== */}
      {/* STEP 4: EXPLORE RESULTS */}
      {/* ===================================================================== */}
      {step === 4 && executedResult && (
        <section className="space-y-8">
          <div className="surface-card p-7 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h3 className="text-[28px] font-bold text-stone-950 tracking-tight">
                Results &mdash;{" "}
                {executedResult.track === "uav" ? executedResult.analysis.display_name : `Grapevine ${executedResult.sampleId}`}
              </h3>
              <p className="text-[15.5px] text-stone-600 mt-1.5">
                Showing strictly the products requested in Step 2 &bull;{" "}
                {executedResult.fromCache ? "Returned from workflow cache" : `Computed live in ${executedResult.durationSec}s`}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setStep(5)}
              className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] text-white font-semibold text-[16px]"
            >
              Assessment Summary <ArrowRight className="w-4.5 h-4.5" />
            </button>
          </div>

          {executedResult.track === "uav" ? (
            <>
              {(executedResult.configSnapshot.rgb ||
                executedResult.configSnapshot.cir ||
                executedResult.configSnapshot.swathMask) && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {executedResult.configSnapshot.rgb && (
                    <div className="surface-card p-7">
                      <h4 className="text-[20px] font-bold text-stone-950">Aerial True-Color RGB</h4>
                      <p className="text-[15px] text-stone-600 mt-1 mb-4">
                        Bands {executedResult.analysis.bands_nm.rgb.map((b) => b.toFixed(0)).join(" / ")} nm
                      </p>
                      <ZoomableImage
                        src={executedResult.analysis.images.rgb}
                        alt="UAV RGB"
                        title={`${executedResult.analysis.display_name} — Aerial RGB`}
                      />
                    </div>
                  )}
                  {executedResult.configSnapshot.cir && (
                    <div className="surface-card p-7">
                      <h4 className="text-[20px] font-bold text-stone-950">Color Infrared (CIR) False-Color</h4>
                      <p className="text-[15px] text-stone-600 mt-1 mb-4">
                        Bands {executedResult.analysis.bands_nm.cir.map((b) => b.toFixed(0)).join(" / ")} nm
                      </p>
                      <ZoomableImage
                        src={executedResult.analysis.images.cir}
                        alt="UAV CIR"
                        title={`${executedResult.analysis.display_name} — Aerial CIR`}
                      />
                    </div>
                  )}
                  {executedResult.configSnapshot.swathMask && executedResult.analysis.images.canopy_condition && (
                    <div className="lg:col-span-2 surface-card p-7 grid grid-cols-1 lg:grid-cols-12 gap-7 items-start">
                      <div className="lg:col-span-7">
                        <h4 className="text-[21px] font-bold text-stone-950">Valid Swath Masking &amp; Canopy Condition Tiers</h4>
                        <p className="text-[15.5px] text-stone-600 mt-1 mb-4 tabular-nums">
                          {executedResult.analysis.metadata.valid_swath_pixels.toLocaleString()} valid swath px (
                          {executedResult.analysis.metadata.footprint_coverage_pct.toFixed(1)}% of bounding raster)
                        </p>
                        <ZoomableImage
                          src={executedResult.analysis.images.canopy_condition}
                          alt="UAV canopy tiers"
                          title={`${executedResult.analysis.display_name} — Canopy Condition Tiers`}
                        />
                      </div>
                      <div className="lg:col-span-5 space-y-3">
                        <h5 className="text-[19px] font-bold text-stone-950">Canopy Tier Legend</h5>
                        {executedResult.analysis.canopy_condition_legend.map((item) => (
                          <div key={item.id} className="flex items-start gap-3.5 p-4 rounded-xl bg-[#fafaf8] border border-stone-200">
                            <span className="w-4.5 h-4.5 rounded shrink-0 mt-1 border border-black/15" style={{ backgroundColor: item.color }} />
                            <div>
                              <div className="text-[15px] font-bold text-stone-900">{item.label}</div>
                              <div className="text-[14px] text-stone-600 mt-0.5 leading-relaxed">{item.description}</div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {executedResult.configSnapshot.indices.length > 0 && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {executedResult.analysis.indices
                    .filter((item) => executedResult.configSnapshot.indices.includes(item.name) && item.status === "Available")
                    .map((item) => (
                      <div key={item.name} className="surface-card p-7">
                        <div className="flex justify-between items-start gap-2">
                          <div>
                            <h4 className="text-[21px] font-bold text-stone-950">{item.name}</h4>
                            <div className="text-[14px] font-mono text-stone-500 mt-0.5">{item.selected_wavelengths}</div>
                          </div>
                          <span className="px-3.5 py-1 rounded-lg bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5] text-[13.5px] font-semibold">
                            Available
                          </span>
                        </div>
                        <p className="mt-3 text-[15.5px] text-stone-700 leading-relaxed">{item.plain_explanation}</p>
                        {item.heatmap_image && (
                          <div className="mt-4">
                            <ZoomableImage
                              src={item.heatmap_image}
                              alt={`${item.name} map`}
                              title={`${executedResult.analysis.display_name} — ${item.name} Map`}
                              className="w-full rounded-xl border border-stone-200 bg-white block"
                            />
                          </div>
                        )}
                        {item.statistics && (
                          <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-3 text-[14.5px] tabular-nums">
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Mean</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.mean?.toFixed(4)}</div>
                            </div>
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Median</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.median?.toFixed(4)}</div>
                            </div>
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Std Dev</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.std?.toFixed(4)}</div>
                            </div>
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Swath px</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.valid_pixels.toLocaleString()}</div>
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                </div>
              )}

              {executedResult.configSnapshot.roiEnabled && executedResult.region && (
                <div className="surface-card p-7 grid grid-cols-1 xl:grid-cols-12 gap-7 items-start">
                  <div className="xl:col-span-5">
                    <h4 className="text-[20px] font-bold text-stone-950 mb-4">Selected Vineyard Field Region</h4>
                    <InteractiveImageSelector
                      rgbDataUrl={executedResult.analysis.images.rgb}
                      imageWidth={executedResult.analysis.metadata.dimensions.width}
                      imageHeight={executedResult.analysis.metadata.dimensions.height}
                      mode="region"
                      pixelCol={Math.round((uavCfg.colStart + uavCfg.colEnd) / 2)}
                      pixelRow={Math.round((uavCfg.rowStart + uavCfg.rowEnd) / 2)}
                      roiCols={[uavCfg.colStart, uavCfg.colEnd]}
                      roiRows={[uavCfg.rowStart, uavCfg.rowEnd]}
                      onSelectPixel={() => {}}
                      onSelectRegion={handleUpdateUavRegionInResults}
                    />
                  </div>
                  <div className="xl:col-span-7 space-y-5">
                    {executedResult.region.utm_bounds && (
                      <div className="p-4.5 rounded-xl bg-[#fafaf8] border border-stone-200 text-[15px] font-mono text-stone-800 tabular-nums">
                        UTM 34N: E {executedResult.region.utm_bounds.west_easting_m.toFixed(2)}&ndash;
                        {executedResult.region.utm_bounds.east_easting_m.toFixed(2)} m &bull; N{" "}
                        {executedResult.region.utm_bounds.south_northing_m.toFixed(2)}&ndash;
                        {executedResult.region.utm_bounds.north_northing_m.toFixed(2)} m (
                        <strong>{executedResult.region.utm_bounds.width_m} &times; {executedResult.region.utm_bounds.height_m} m</strong>)
                      </div>
                    )}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5">
                      {Object.entries(executedResult.region.regional_indices)
                        .filter(([k]) => executedResult.configSnapshot.indices.length === 0 || executedResult.configSnapshot.indices.includes(k))
                        .map(([k, st]) => (
                          <div key={k} className="kpi-card p-4 rounded-xl bg-[#eef5f0] border border-[#cfe0d5]">
                            <div className="text-[13.5px] font-semibold text-[#1b4332]">{k} Mean</div>
                            <div className="text-[20px] font-mono font-bold text-stone-950 tabular-nums mt-0.5">{st.mean.toFixed(4)}</div>
                          </div>
                        ))}
                    </div>
                    <SpectralChart
                      data={{
                        sample_id: executedResult.region.flight_id,
                        mode: "region",
                        bounds: executedResult.region.bounds_pixels,
                        pixel_count: executedResult.region.total_pixels,
                        finite_pixel_count: executedResult.region.valid_swath_pixels,
                        wavelength_unit: executedResult.region.wavelength_unit,
                        wavelengths: executedResult.region.wavelengths,
                        mean_spectrum: executedResult.region.mean_spectrum,
                        std_spectrum: executedResult.region.std_spectrum,
                        q25_spectrum: executedResult.region.q25_spectrum,
                        q75_spectrum: executedResult.region.q75_spectrum,
                        max_reflectance: Math.max(...executedResult.region.mean_spectrum),
                        min_reflectance: Math.min(...executedResult.region.mean_spectrum),
                        has_gt_one: false,
                        class_breakdown: {},
                        edge_flags: { blue_edge_lt_nm: 406.0, nir_edge_ge_nm: 985.0 },
                      }}
                      yAxisLabel="Scaled At-Sensor Radiance"
                      showReflectanceThreshold={false}
                      sensorBandDescription="Specim AFX-10 224 calibrated bands"
                    />
                  </div>
                </div>
              )}
            </>
          ) : (
            <>
              {executedResult.configSnapshot.composites && executedResult.visualizations && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="surface-card p-7">
                    <h4 className="text-[20px] font-bold text-stone-950 mb-4">True-Color RGB Composite</h4>
                    <ZoomableImage
                      src={executedResult.visualizations.images.rgb}
                      alt="Leaf RGB"
                      title={`Grapevine ${executedResult.sampleId} — RGB`}
                    />
                  </div>
                  <div className="surface-card p-7">
                    <h4 className="text-[20px] font-bold text-stone-950 mb-4">Color Infrared (CIR) Composite</h4>
                    <ZoomableImage
                      src={executedResult.visualizations.images.cir}
                      alt="Leaf CIR"
                      title={`Grapevine ${executedResult.sampleId} — CIR`}
                    />
                  </div>
                </div>
              )}

              {executedResult.configSnapshot.segmentation && executedResult.segmentation && executedResult.visualizations && (
                <div className="surface-card p-7 space-y-6">
                  <h4 className="text-[21px] font-bold text-stone-950">Conservative vs. Inclusive Leaf Segmentation</h4>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
                    <ZoomableImage
                      src={executedResult.visualizations.images.conservative_mask}
                      alt="Conservative mask"
                      title={`${executedResult.sampleId} — Conservative Mask`}
                    />
                    <ZoomableImage
                      src={executedResult.visualizations.images.inclusive_mask}
                      alt="Inclusive mask"
                      title={`${executedResult.sampleId} — Inclusive Mask`}
                    />
                    <ZoomableImage
                      src={executedResult.visualizations.images.comparison_overlay}
                      alt="Overlay mask"
                      title={`${executedResult.sampleId} — Overlay Comparison`}
                    />
                  </div>
                  <div className="overflow-x-auto border border-stone-200 rounded-2xl">
                    <table className="w-full text-left border-collapse text-[15.5px] tabular-nums">
                      <thead className="bg-stone-50 border-b border-stone-200 text-stone-700 font-semibold">
                        <tr>
                          <th className="py-4 px-5">Class</th>
                          <th className="py-4 px-5 text-right">Conservative</th>
                          <th className="py-4 px-5 text-right">Inclusive</th>
                          <th className="py-4 px-5 text-right">Delta (px)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-stone-100">
                        {executedResult.segmentation.comparison_rows.map((r) => (
                          <tr key={r["Class / Summary Group"]} className="hover:bg-stone-50 transition-colors">
                            <td className="py-3.5 px-5 font-semibold text-stone-900">{r["Class / Summary Group"]}</td>
                            <td className="py-3.5 px-5 text-right font-mono">{r["Conservative (%)"].toFixed(2)}%</td>
                            <td className="py-3.5 px-5 text-right font-mono">{r["Inclusive (%)"].toFixed(2)}%</td>
                            <td className="py-3.5 px-5 text-right font-mono font-bold">{r["Delta (Inc - Cons px)"].toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {executedResult.configSnapshot.indices.length > 0 && executedResult.indices && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {executedResult.indices.indices
                    .filter((item) => executedResult.configSnapshot.indices.includes(item.name))
                    .map((item) => (
                      <div key={item.name} className="surface-card p-7">
                        <h4 className="text-[21px] font-bold text-stone-950">{item.name}</h4>
                        <p className="text-[14px] font-mono text-stone-500 mt-0.5">{item.selected_wavelengths}</p>
                        {item.heatmap_image && (
                          <div className="mt-4">
                            <ZoomableImage
                              src={item.heatmap_image}
                              alt={`${item.name} heatmap`}
                              title={`${executedResult.sampleId} — ${item.name} Heatmap`}
                              className="w-full rounded-xl border border-stone-200 bg-white block"
                            />
                          </div>
                        )}
                        {item.statistics && (
                          <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-3 text-[14.5px] tabular-nums">
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Mean</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.mean?.toFixed(4)}</div>
                            </div>
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Median</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.median?.toFixed(4)}</div>
                            </div>
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Std Dev</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.std?.toFixed(4)}</div>
                            </div>
                            <div className="p-3.5 rounded-xl bg-[#fafaf8] border border-stone-200">
                              <div className="text-[13px] text-stone-500">Valid px</div>
                              <div className="font-mono font-bold text-[16px] text-stone-900 mt-0.5">{item.statistics.valid_pixels.toLocaleString()}</div>
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                </div>
              )}

              {executedResult.configSnapshot.spectrumEnabled && executedResult.spectrum && executedResult.visualizations && (
                <div className="surface-card p-7 grid grid-cols-1 xl:grid-cols-12 gap-7 items-start">
                  <div className="xl:col-span-5">
                    <h4 className="text-[20px] font-bold text-stone-950 mb-4">Leaf Spectral Extraction Selector</h4>
                    <InteractiveImageSelector
                      rgbDataUrl={executedResult.visualizations.images.rgb}
                      imageWidth={512}
                      imageHeight={512}
                      mode={grapeCfg.spectrumMode}
                      pixelCol={grapeCfg.col}
                      pixelRow={grapeCfg.row}
                      roiCols={[grapeCfg.colStart, grapeCfg.colEnd]}
                      roiRows={[grapeCfg.rowStart, grapeCfg.rowEnd]}
                      onSelectPixel={(c, r) =>
                        handleUpdateGrapeSpectrumInResults("single_pixel", c, r, grapeCfg.colStart, grapeCfg.colEnd, grapeCfg.rowStart, grapeCfg.rowEnd)
                      }
                      onSelectRegion={(c0, c1, r0, r1) =>
                        handleUpdateGrapeSpectrumInResults("region", grapeCfg.col, grapeCfg.row, c0, c1, r0, r1)
                      }
                    />
                  </div>
                  <div className="xl:col-span-7">
                    <SpectralChart data={executedResult.spectrum} />
                  </div>
                </div>
              )}
            </>
          )}

          <div className="flex justify-between pt-2">
            <button
              type="button"
              onClick={() => setStep(2)}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl border border-stone-300 bg-white hover:bg-stone-50 text-stone-800 text-[16px] font-semibold"
            >
              <ArrowLeft className="w-4.5 h-4.5" /> Modify Configuration
            </button>
            <button
              type="button"
              onClick={() => setStep(5)}
              className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] text-white text-[16px] font-semibold"
            >
              Assessment Summary <ArrowRight className="w-4.5 h-4.5" />
            </button>
          </div>
        </section>
      )}

      {/* ===================================================================== */}
      {/* STEP 5: ASSESSMENT SUMMARY */}
      {/* ===================================================================== */}
      {step === 5 && executedResult && (
        <section className="surface-card p-7 lg:p-8 space-y-7">
          <div className="flex items-center gap-3 text-[#1b4332]">
            <CheckCircle2 className="w-8 h-8 text-[#2d6a4f]" />
            <h3 className="text-[28px] font-bold text-stone-950 tracking-tight">Assessment Summary</h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-[16px]">
            <div className="p-6 rounded-2xl bg-[#fafaf8] border border-stone-200 space-y-2.5">
              <div className="text-[13px] font-semibold uppercase tracking-wider text-stone-500">1. Dataset Used</div>
              {executedResult.track === "uav" ? (
                <>
                  <div className="text-[20px] font-bold text-stone-950">{executedResult.analysis.display_name}</div>
                  <p className="text-stone-700 leading-relaxed">
                    UAVINE Zenodo (`10.5281/zenodo.24440224`) &bull; {executedResult.analysis.metadata.dimensions.height}&times;
                    {executedResult.analysis.metadata.dimensions.width}&times;{executedResult.analysis.metadata.dimensions.bands} bands
                    ({executedResult.analysis.metadata.wavelength_range_nm[0]}&ndash;{executedResult.analysis.metadata.wavelength_range_nm[1]} nm),{" "}
                    {executedResult.analysis.metadata.radiometric_status}.
                  </p>
                </>
              ) : (
                <>
                  <div className="text-[20px] font-bold text-stone-950">
                    Grapevine {executedResult.sampleId} ({executedResult.metadata.variety}, {executedResult.metadata.plot_location})
                  </div>
                  <p className="text-stone-700 leading-relaxed">
                    Specim IQ Benchtop POC (`10.57745/WW7TY7`) &bull; 512&times;512&times;204 bands (
                    {executedResult.metadata.wavelength_range_nm[0].toFixed(2)}&ndash;{executedResult.metadata.wavelength_range_nm[1].toFixed(2)} nm),{" "}
                    {executedResult.metadata.radiometric_status}. Whole-leaf label: {executedResult.metadata.condition}.
                  </p>
                </>
              )}
            </div>

            <div className="p-6 rounded-2xl bg-[#fafaf8] border border-stone-200 space-y-2.5">
              <div className="text-[13px] font-semibold uppercase tracking-wider text-stone-500">2. Processing Operations Performed</div>
              {executedResult.track === "uav" ? (
                <ul className="list-disc pl-5 text-stone-700 space-y-2 leading-relaxed">
                  {executedResult.configSnapshot.rgb && <li>True-color RGB composite stretched over valid swath pixels</li>}
                  {executedResult.configSnapshot.cir && <li>False-color CIR vegetation composite</li>}
                  {executedResult.configSnapshot.swathMask && <li>Valid swath footprint masking &amp; NDVI optical density tiering</li>}
                  {executedResult.configSnapshot.indices.length > 0 && (
                    <li>Radiance-ratio indices: {executedResult.configSnapshot.indices.join(", ")} (SAVI &amp; NDWI excluded)</li>
                  )}
                  {executedResult.configSnapshot.roiEnabled && <li>Rectangular field ROI statistics &amp; 224-band radiance curve</li>}
                </ul>
              ) : (
                <ul className="list-disc pl-5 text-stone-700 space-y-2 leading-relaxed">
                  {executedResult.configSnapshot.composites && <li>RGB and CIR calibrated leaf composites</li>}
                  {executedResult.configSnapshot.segmentation && <li>Conservative (5-class) &amp; inclusive (7-class) leaf segmentation</li>}
                  {executedResult.configSnapshot.indices.length > 0 && (
                    <li>
                      Indices ({executedResult.configSnapshot.indexScope.replace("_", " ")}):{" "}
                      {executedResult.configSnapshot.indices.join(", ")} (NDWI excluded)
                    </li>
                  )}
                  {executedResult.configSnapshot.spectrumEnabled && (
                    <li>204-band Specim IQ {executedResult.configSnapshot.spectrumMode.replace("_", " ")} reflectance extraction</li>
                  )}
                </ul>
              )}
            </div>
          </div>

          <div className="p-6 rounded-2xl bg-[#eef5f0] border border-[#cfe0d5] space-y-3 text-[16px]">
            <div className="text-[13px] font-semibold uppercase tracking-wider text-[#1b4332]">3. Actual Observed Results</div>
            {executedResult.track === "uav" ? (
              <ul className="list-disc pl-5 text-stone-800 space-y-2 leading-relaxed tabular-nums">
                <li>
                  Valid imaged swath covers{" "}
                  <strong>{executedResult.analysis.metadata.valid_swath_pixels.toLocaleString()} px</strong> (
                  {executedResult.analysis.metadata.footprint_coverage_pct.toFixed(1)}% of raster) at 3 cm/px in UTM Zone 34N.
                </li>
                {executedResult.analysis.indices
                  .filter((i) => executedResult.configSnapshot.indices.includes(i.name) && i.statistics)
                  .map((i) => (
                    <li key={i.name}>
                      <strong>{i.name}:</strong> full-swath mean {i.statistics?.mean?.toFixed(4)} (median {i.statistics?.median?.toFixed(4)}).
                    </li>
                  ))}
                {executedResult.region && (
                  <li>
                    Selected field patch ({executedResult.region.valid_swath_pixels.toLocaleString()} valid px
                    {executedResult.region.utm_bounds
                      ? `, ${executedResult.region.utm_bounds.width_m} × ${executedResult.region.utm_bounds.height_m} m`
                      : ""}
                    ):{" "}
                    {Object.entries(executedResult.region.regional_indices)
                      .map(([k, v]) => `${k} mean ${v.mean.toFixed(4)}`)
                      .join(" • ")}
                  </li>
                )}
              </ul>
            ) : (
              <ul className="list-disc pl-5 text-stone-800 space-y-2 leading-relaxed tabular-nums">
                {executedResult.segmentation && (
                  <li>
                    Leaf segmentation: conservative core{" "}
                    <strong>{executedResult.segmentation.summary.conservative_leaf_total_pct.toFixed(2)}%</strong> vs. inclusive total{" "}
                    <strong>{executedResult.segmentation.summary.inclusive_leaf_total_pct.toFixed(2)}%</strong> (+
                    {executedResult.segmentation.summary.recovered_extension_pixels.toLocaleString()} recovered margin/hole pixels).
                  </li>
                )}
                {executedResult.indices &&
                  executedResult.indices.indices
                    .filter((i) => executedResult.configSnapshot.indices.includes(i.name) && i.statistics)
                    .map((i) => (
                      <li key={i.name}>
                        <strong>{i.name} ({executedResult.configSnapshot.indexScope.replace("_", " ")}):</strong> mean{" "}
                        {i.statistics?.mean?.toFixed(4)} (median {i.statistics?.median?.toFixed(4)}).
                      </li>
                    ))}
                {executedResult.spectrum && (
                  <li>
                    Extracted spectrum ({executedResult.spectrum.finite_pixel_count.toLocaleString()} finite pixels): reflectance range{" "}
                    {executedResult.spectrum.min_reflectance.toFixed(4)} to {executedResult.spectrum.max_reflectance.toFixed(4)}
                    {executedResult.spectrum.has_gt_one ? " (contains unclipped >1.0 glare signal)." : "."}
                  </li>
                )}
              </ul>
            )}
          </div>

          <div className="p-6 rounded-2xl bg-amber-50 border border-amber-200 space-y-2.5 text-[16px] text-amber-950">
            <div className="flex items-center gap-2.5 font-bold text-[18px]">
              <ShieldAlert className="w-5.5 h-5.5 text-amber-700" />
              4. Important Scientific Limitations
            </div>
            <ul className="list-disc pl-5 space-y-2 leading-relaxed">
              <li>
                <strong>No automated disease diagnosis or stress classification:</strong> Optical indices and greenness tiers measure foliar reflectance/radiance patterns only and cannot distinguish pathogen infection from water or nutrient variation.
              </li>
              {executedResult.track === "uav" ? (
                <li>
                  <strong>Single flight strip &amp; radiance scale:</strong> Covers one georectified swath (not a stitched 7 km² mosaic) in calibrated at-sensor radiance, so SAVI and SWIR NDWI (1240 nm) are excluded.
                </li>
              ) : (
                <li>
                  <strong>8-sample proof-of-concept limit:</strong> Whole-leaf sample labels and Dualex readings do not represent pixel-level lesion masks; SWIR NDWI (1240 nm) is unavailable on Specim IQ.
                </li>
              )}
            </ul>
          </div>

          <div className="flex flex-wrap justify-between gap-3 pt-4 border-t border-stone-200">
            <button
              type="button"
              onClick={() => setStep(4)}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl border border-stone-300 bg-white hover:bg-stone-50 text-stone-800 text-[16px] font-semibold"
            >
              <ArrowLeft className="w-4.5 h-4.5" /> Back to Results
            </button>
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] text-white text-[16px] font-semibold"
            >
              Start Another Analysis <ArrowRight className="w-4.5 h-4.5" />
            </button>
          </div>
        </section>
      )}
    </div>
  );
};
