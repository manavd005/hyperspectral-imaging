import React, { useEffect, useState } from "react";
import { CheckCircle2, Cpu, Droplets, Info, Loader2, Play, ShieldAlert } from "lucide-react";
import { apiClient } from "../api/client";
import { AnimatedMetricValue } from "../components/AnimatedMetricValue";
import { MLPageSkeleton } from "../components/SkeletonLoaders";
import { SpectralChart } from "../components/SpectralChart";
import { useToast } from "../components/ToastProvider";
import { ZoomableImage } from "../components/ZoomableImage";
import type { ExperimentalStatusResponse, PotatoPredictResponse } from "../types/api";

export const ExperimentalModelsPage: React.FC = () => {
  const { pushToast } = useToast();
  const [statusData, setStatusData] = useState<ExperimentalStatusResponse | null>(null);
  const [loadingStatus, setLoadingStatus] = useState<boolean>(true);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [selectedTileId, setSelectedTileId] = useState<string>("");
  const [modelChoice, setModelChoice] = useState<"primary_mlp" | "baseline_rf">("primary_mlp");
  const [prediction, setPrediction] = useState<PotatoPredictResponse | null>(null);
  const [selectedBoxIdx, setSelectedBoxIdx] = useState<number>(0);
  const [predicting, setPredicting] = useState<boolean>(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoadingStatus(true);
    apiClient
      .getExperimentalStatus()
      .then((res) => {
        if (!active) return;
        setStatusData(res);
        setStatusError(null);
        if (res.potato_disease_dl.heldout_test_tiles.length > 0) {
          setSelectedTileId(res.potato_disease_dl.heldout_test_tiles[0].tile_id);
        }
      })
      .catch((err) => {
        if (!active) return;
        const msg = err instanceof Error ? err.message : "Failed to load ML model registry.";
        setStatusError(msg);
        pushToast("error", "Model Registry Load Failed", msg);
      })
      .finally(() => {
        if (active) setLoadingStatus(false);
      });
    return () => {
      active = false;
    };
  }, [pushToast]);

  const handleRunInference = async (tid = selectedTileId, choice = modelChoice) => {
    if (!tid) return;
    setPredicting(true);
    setPredictError(null);
    try {
      const res = await apiClient.predictPotatoTile({ tile_id: tid, fold: "4", model_choice: choice });
      setPrediction(res);
      const firstDiseasedIdx = res.boxes.findIndex((b) => b.true_class !== "HLT" || b.predicted_class !== "HLT");
      setSelectedBoxIdx(firstDiseasedIdx >= 0 ? firstDiseasedIdx : 0);
      pushToast(
        "success",
        `Inference Complete — Fold 4 Tile ${res.tile_id}`,
        `${res.model_used}: ${(res.tile_accuracy * 100).toFixed(1)}% across ${res.total_evaluated_boxes} bounding boxes.`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Inference failed on selected tile.";
      setPredictError(msg);
      pushToast("error", "Potato Inference Failed", msg);
    } finally {
      setPredicting(false);
    }
  };

  if (loadingStatus) {
    return <MLPageSkeleton />;
  }

  if (statusError || !statusData) {
    return (
      <div className="rounded-2xl border border-red-300 bg-red-50 p-7 text-[16px] text-red-950">
        <div className="font-bold text-[20px]">Unable to Load Machine Learning &amp; Disease Detection</div>
        <p className="mt-2 text-[15.5px]">{statusError}</p>
      </div>
    );
  }

  const millet = statusData.pearl_millet_water_stress;
  const potato = statusData.potato_disease_dl;
  const meta = potato.metadata;
  const mlpEval = meta?.evaluation.primary_mlp_test_fold4;
  const rfEval = meta?.evaluation.baseline_rf_test_fold4;
  const activeBox = prediction?.boxes[selectedBoxIdx];

  const comparisonMetrics =
    mlpEval && rfEval
      ? [
          { label: "Overall Accuracy", mlp: mlpEval.accuracy, rf: rfEval.accuracy },
          { label: "Balanced Accuracy", mlp: mlpEval.balanced_accuracy, rf: rfEval.balanced_accuracy },
          { label: "Macro F1-Score", mlp: mlpEval.macro_f1, rf: rfEval.macro_f1 },
          { label: "Weighted F1-Score", mlp: mlpEval.weighted_f1, rf: rfEval.weighted_f1 },
        ]
      : [];

  return (
    <div className="space-y-9">
      {/* Executive Page Header */}
      <section className="surface-card p-7 lg:p-9 space-y-3.5">
        <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-[#eef5f0] text-[#1b4332] text-[14.5px] font-semibold border border-[#cfe0d5]">
          <Cpu className="w-4 h-4 text-[#2d6a4f]" /> Supervised Hyperspectral Classification &amp; Inference
        </div>
        <h2 className="text-[34px] sm:text-[38px] font-bold text-stone-950 tracking-tight leading-[1.15]">
          Machine Learning &amp; Disease Detection
        </h2>
        <p className="text-[17px] text-stone-700 leading-[1.65] max-w-4xl">
          Trained hyperspectral machine-learning models for crop-disease classification, with quantitative evaluation
          and inference capabilities.
        </p>
        <p className="text-[15.5px] text-stone-600 leading-relaxed max-w-4xl">
          These supervised models are trained and evaluated strictly on their own reference datasets and remain
          completely separate from the exploratory UAVINE vineyard and Grapevine spectral-index screening workflows.
        </p>
      </section>

      {/* ================================================================= */}
      {/* PRIMARY FOCUS: POTATO DISEASE CLASSIFICATION                      */}
      {/* ================================================================= */}
      <section className="surface-card p-7 lg:p-8 space-y-7">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-stone-200/80 pb-6">
          <div>
            <h3 className="text-[28px] font-bold text-stone-950 tracking-tight leading-[1.2]">
              Potato Disease Classification
            </h3>
            <p className="text-[15.5px] text-stone-600 mt-1.5">
              Wageningen UAV Potato Disease Dataset &bull; DOI: {meta?.dataset_doi ?? "10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3"} &bull;{" "}
              {meta?.license ?? "CC BY-NC 4.0"} &bull; 20 spectral bands (420&ndash;970 nm)
            </p>
          </div>
          <span
            className={`inline-flex items-center gap-2 px-4 py-1.5 rounded-full text-[14.5px] font-semibold ${
              potato.available
                ? "bg-[#eef5f0] text-[#1b4332] border border-[#cfe0d5]"
                : "bg-amber-100 text-amber-900"
            }`}
          >
            {potato.available ? (
              <>
                <CheckCircle2 className="w-4 h-4" /> Trained &amp; Evaluated on Held-Out Fold 4
              </>
            ) : (
              "Artifact Pending"
            )}
          </span>
        </div>

        {!meta || !mlpEval ? (
          <div className="p-6 rounded-xl bg-stone-50 border border-stone-200 text-[16px] text-stone-700">
            Trained potato disease artifact not found at <code>{potato.model_artifact_path}</code>.
          </div>
        ) : (
          <>
            {/* Headline Benchmark Metric Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5 tabular-nums">
              <div className="kpi-card p-6 rounded-2xl bg-[#f1f6f2] border border-[#cfe0d5]">
                <div className="text-[13.5px] font-semibold uppercase tracking-wider text-[#1b4332]">
                  Deep MLP (Held-Out Fold 4)
                </div>
                <div className="mt-2 text-[36px] font-bold text-[#1b4332] font-mono leading-none">
                  <AnimatedMetricValue value={mlpEval.accuracy * 100} decimals={2} suffix="%" />
                </div>
                <div className="mt-2.5 text-[14.5px] text-[#2d6a4f] font-medium">
                  Balanced Acc: {(mlpEval.balanced_accuracy * 100).toFixed(2)}% &bull; Macro F1: {mlpEval.macro_f1.toFixed(4)}
                </div>
              </div>

              <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
                <div className="text-[13.5px] font-semibold uppercase tracking-wider text-stone-600">
                  Balanced Random Forest
                </div>
                <div className="mt-2 text-[36px] font-bold text-stone-950 font-mono leading-none">
                  {rfEval ? (
                    <AnimatedMetricValue value={rfEval.accuracy * 100} decimals={2} suffix="%" />
                  ) : (
                    "N/A"
                  )}
                </div>
                <div className="mt-2.5 text-[14.5px] text-stone-600">
                  {rfEval
                    ? `Balanced Acc: ${(rfEval.balanced_accuracy * 100).toFixed(2)}% • Macro F1: ${rfEval.macro_f1.toFixed(4)}`
                    : "Baseline comparison"}
                </div>
              </div>

              <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
                <div className="text-[13.5px] font-semibold uppercase tracking-wider text-stone-600">
                  Held-Out Test Dataset
                </div>
                <div className="mt-2 text-[34px] font-bold text-stone-950 font-mono leading-none">
                  <AnimatedMetricValue value={mlpEval.sample_count} suffix=" Boxes" />
                </div>
                <div className="mt-2.5 text-[14.5px] text-stone-600">
                  Fold 4 unseen plots ({meta.split_protocol.tile_counts.test_tiles} tiles; total subset {meta.split_protocol.total_tiles.toLocaleString()} tiles)
                </div>
              </div>

              <div className="kpi-card p-6 rounded-2xl bg-[#fafaf8] border border-stone-200">
                <div className="text-[13.5px] font-semibold uppercase tracking-wider text-stone-600">
                  Classes &amp; Formulation
                </div>
                <div className="mt-2 text-[24px] font-bold text-stone-950 font-mono leading-none">
                  HLT &bull; BLD &bull; PVY
                </div>
                <div className="mt-2.5 text-[14.5px] text-stone-600">
                  Pre-localized plant bounding boxes (marker &amp; uncertain masks excluded)
                </div>
              </div>
            </div>

            {/* Methodology Scope Note */}
            <div className="rounded-xl bg-[#fafaf8] border border-stone-200 px-5 py-4 text-[15.5px] text-stone-700 flex items-start gap-3">
              <Info className="w-5 h-5 shrink-0 mt-0.5 text-[#2d6a4f]" />
              <span className="leading-relaxed">
                <strong>Model Formulation:</strong> Classification operates on <strong>labelled, pre-localized plant bounding boxes</strong>{" "}
                from official annotations (<code>126</code> spatial-spectral features per box across masked <code>120&times;120&times;20</code> cubes;
                Deep MLP <code>256&ndash;128&ndash;64</code> vs. Balanced Random Forest). It is not an end-to-end YOLO box proposal detector.
              </span>
            </div>

            {/* Side-by-Side Deep MLP vs RF Comparison Bars */}
            {comparisonMetrics.length > 0 && (
              <div className="p-6 lg:p-7 rounded-2xl bg-[#fafaf8] border border-stone-200 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h4 className="text-[21px] font-bold text-stone-950">
                      Deep MLP vs. Balanced Random Forest Benchmark (Held-Out Fold 4)
                    </h4>
                    <p className="text-[15.5px] text-stone-600 mt-1">
                      Class-balanced training lifts Deep MLP balanced accuracy (+
                      {((mlpEval.balanced_accuracy - (rfEval?.balanced_accuracy ?? 0)) * 100).toFixed(2)} pts) and
                      disease-class recall on unseen field plots.
                    </p>
                  </div>
                  <div className="flex items-center gap-5 text-[15px] font-medium">
                    <span className="inline-flex items-center gap-2">
                      <span className="w-4 h-4 rounded-sm bg-[#2d6a4f]" /> Deep MLP
                    </span>
                    <span className="inline-flex items-center gap-2">
                      <span className="w-4 h-4 rounded-sm bg-stone-400" /> Balanced Random Forest
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5 pt-1">
                  {comparisonMetrics.map((m) => (
                    <div key={m.label} className="bg-white p-5 rounded-xl border border-stone-200 space-y-3">
                      <div className="text-[15.5px] font-bold text-stone-900">{m.label}</div>
                      <div className="space-y-1.5">
                        <div className="flex justify-between text-[13.5px] font-mono text-[#1b4332] tabular-nums">
                          <span>Deep MLP</span>
                          <strong>{(m.mlp * 100).toFixed(2)}%</strong>
                        </div>
                        <div className="h-3 w-full rounded-full bg-stone-100 overflow-hidden">
                          <div
                            className="h-full bg-[#2d6a4f] rounded-full transition-all duration-500"
                            style={{ width: `${Math.min(100, m.mlp * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="space-y-1.5">
                        <div className="flex justify-between text-[13.5px] font-mono text-stone-600 tabular-nums">
                          <span>Random Forest</span>
                          <strong>{(m.rf * 100).toFixed(2)}%</strong>
                        </div>
                        <div className="h-3 w-full rounded-full bg-stone-100 overflow-hidden">
                          <div
                            className="h-full bg-stone-400 rounded-full transition-all duration-500"
                            style={{ width: `${Math.min(100, m.rf * 100)}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Class-Wise Metrics & Color-Scaled 3x3 Confusion Matrix */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
              <div className="xl:col-span-7 space-y-3.5">
                <h4 className="text-[21px] font-bold text-stone-950">
                  Class-Wise Performance (Primary Deep MLP &mdash; Held-Out Fold 4)
                </h4>
                <div className="overflow-x-auto border border-stone-200 rounded-2xl bg-white">
                  <table className="w-full text-left border-collapse text-[15.5px]">
                    <thead className="bg-stone-50 text-stone-700 font-semibold border-b border-stone-200">
                      <tr>
                        <th className="py-4 px-4.5">Class</th>
                        <th className="py-4 px-4 text-right">Precision</th>
                        <th className="py-4 px-4 text-right">Recall</th>
                        <th className="py-4 px-4 text-right">F1-Score</th>
                        <th className="py-4 px-4.5 text-right">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-stone-100 tabular-nums">
                      {meta.classes.map((cls) => {
                        const row = mlpEval.per_class[cls];
                        return (
                          <tr key={cls} className="hover:bg-stone-50/70 transition-colors">
                            <td className="py-4 px-4.5">
                              <span className="font-mono font-bold text-stone-950">{cls}</span>{" "}
                              <span className="text-[14.5px] text-stone-600">({meta.class_descriptions[cls]})</span>
                            </td>
                            <td className="py-4 px-4 text-right font-mono text-stone-800">{row.precision.toFixed(4)}</td>
                            <td className="py-4 px-4 text-right font-mono text-stone-800">{row.recall.toFixed(4)}</td>
                            <td className="py-4 px-4 text-right">
                              <div className="inline-flex items-center gap-2.5">
                                <div className="w-20 h-2.5 rounded-full bg-stone-100 overflow-hidden hidden sm:block">
                                  <div
                                    className="h-full bg-[#2d6a4f] rounded-full"
                                    style={{ width: `${Math.min(100, row.f1_score * 100)}%` }}
                                  />
                                </div>
                                <span className="font-mono font-bold text-[#1b4332]">{row.f1_score.toFixed(4)}</span>
                              </div>
                            </td>
                            <td className="py-4 px-4.5 text-right font-mono text-stone-700">
                              {row.support.toLocaleString()}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="xl:col-span-5 space-y-3.5">
                <h4 className="text-[21px] font-bold text-stone-950">Held-Out Confusion Matrix</h4>
                <div className="overflow-x-auto border border-stone-200 rounded-2xl bg-[#fafaf8] p-5">
                  <table className="w-full text-center border-collapse text-[15px] tabular-nums">
                    <thead>
                      <tr className="text-stone-600 border-b border-stone-200">
                        <th className="py-3 pr-3 text-left font-semibold">Actual \ Pred</th>
                        {meta.classes.map((c) => (
                          <th key={c} className="py-3 px-2 font-mono font-bold text-stone-900">
                            {c}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-stone-200">
                      {mlpEval.confusion_matrix.map((rowVals, ri) => {
                        const rowSum = rowVals.reduce((acc, v) => acc + v, 0);
                        return (
                          <tr key={meta.classes[ri]}>
                            <th className="py-4 pr-3 text-left font-mono font-bold text-stone-900">{meta.classes[ri]}</th>
                            {rowVals.map((cnt, ci) => {
                              const pct = rowSum > 0 ? ((cnt / rowSum) * 100).toFixed(1) : "0.0";
                              return (
                                <td
                                  key={ci}
                                  className={`py-3.5 px-2.5 rounded-sm ${
                                    ri === ci
                                      ? "bg-[#d8f3dc] text-[#112a1f]"
                                      : cnt > 0
                                        ? "bg-amber-50/70 text-amber-950"
                                        : "text-stone-400"
                                  }`}
                                >
                                  <div className="font-mono font-bold text-[17px]">{cnt.toLocaleString()}</div>
                                  <div className="text-[13px] opacity-85">{pct}%</div>
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <p className="text-[14px] text-stone-500 leading-relaxed">
                  Counts and row-normalized recall percentages on unresampled Fold 4 plots preserving natural field prevalence.
                </p>
              </div>
            </div>

            {/* Interactive Held-Out Inference Demo */}
            <div className="pt-7 border-t border-stone-200 space-y-6">
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <h4 className="text-[22px] font-bold text-stone-950">Interactive Held-Out Tile Inference (Fold 4)</h4>
                  <p className="text-[15.5px] text-stone-600 mt-1">
                    Run live inference on any unseen Fold 4 potato tile using the saved model artifact and inspect per-box spectra.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <select
                    aria-label="Select held-out Fold 4 tile"
                    value={selectedTileId}
                    onChange={(e) => setSelectedTileId(e.target.value)}
                    className="rounded-xl border border-stone-300 bg-[#fafaf8] px-4 py-2.5 text-[15.5px] font-medium text-stone-900"
                  >
                    {potato.heldout_test_tiles.map((t) => (
                      <option key={t.tile_id} value={t.tile_id}>
                        Fold 4 / Tile {t.tile_id} (HLT:{t.box_counts.HLT}, BLD:{t.box_counts.BLD}, PVY:{t.box_counts.PVY})
                      </option>
                    ))}
                  </select>

                  <select
                    aria-label="Select classification model"
                    value={modelChoice}
                    onChange={(e) => setModelChoice(e.target.value as "primary_mlp" | "baseline_rf")}
                    className="rounded-xl border border-stone-300 bg-[#fafaf8] px-4 py-2.5 text-[15.5px] font-medium text-stone-900"
                  >
                    <option value="primary_mlp">Primary Deep MLP</option>
                    <option value="baseline_rf">Balanced Random Forest</option>
                  </select>

                  <button
                    type="button"
                    disabled={predicting || !selectedTileId}
                    onClick={() => handleRunInference()}
                    className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-[#2d6a4f] hover:bg-[#1b4332] disabled:bg-stone-300 text-white text-[16px] font-semibold shadow-xs transition-colors"
                  >
                    {predicting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                    Run Inference
                  </button>
                </div>
              </div>

              {predictError && (
                <div className="rounded-xl bg-red-50 border border-red-200 p-5 text-[15px] text-red-900">{predictError}</div>
              )}

              {prediction && (
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-7 items-start">
                  <div className="xl:col-span-5 space-y-3.5">
                    <ZoomableImage
                      src={prediction.tile_image}
                      alt={`Fold 4 Tile ${prediction.tile_id} detections`}
                      title={`Fold 4 Tile ${prediction.tile_id} — ${prediction.model_used}`}
                      subtitle={`Evaluated ${prediction.total_evaluated_boxes} pre-localized plant bounding boxes`}
                      maxWidthClass="max-w-[500px] mx-auto"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[15px] text-stone-700 px-1">
                      <span>
                        Model: <strong>{prediction.model_used}</strong>
                      </span>
                      <span className="font-mono tabular-nums">
                        Tile Box Acc: <strong>{(prediction.tile_accuracy * 100).toFixed(1)}%</strong> ({prediction.total_evaluated_boxes} boxes)
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-4 text-[14px] font-medium text-stone-700 px-1">
                      <span className="inline-flex items-center gap-1.5">
                        <span className="w-3.5 h-3.5 rounded-xs bg-[#22c55e]" /> HLT (Healthy)
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="w-3.5 h-3.5 rounded-xs bg-[#f59e0b]" /> BLD (Blackleg)
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="w-3.5 h-3.5 rounded-xs bg-[#ef4444]" /> PVY (Virus Y)
                      </span>
                    </div>
                  </div>

                  <div className="xl:col-span-7 space-y-6">
                    <div className="overflow-x-auto max-h-80 border border-stone-200 rounded-2xl bg-white">
                      <table className="w-full text-left border-collapse text-[15px] tabular-nums">
                        <thead className="bg-stone-50 text-stone-700 font-semibold sticky top-0 border-b border-stone-200">
                          <tr>
                            <th className="py-3.5 px-4">Box</th>
                            <th className="py-3.5 px-4">Truth</th>
                            <th className="py-3.5 px-4">Predicted</th>
                            <th className="py-3.5 px-4 text-right">P(HLT)</th>
                            <th className="py-3.5 px-4 text-right">P(BLD)</th>
                            <th className="py-3.5 px-4 text-right">P(PVY)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-stone-100">
                          {prediction.boxes.map((b, bi) => (
                            <tr
                              key={b.box_index}
                              onClick={() => setSelectedBoxIdx(bi)}
                              className={`cursor-pointer transition-colors ${
                                bi === selectedBoxIdx ? "bg-[#eef5f0]" : "hover:bg-stone-50"
                              }`}
                            >
                              <td className="py-3 px-4 font-mono font-semibold">#{b.box_index}</td>
                              <td className="py-3 px-4 font-mono font-semibold text-stone-800">{b.true_class}</td>
                              <td
                                className={`py-3 px-4 font-mono font-bold ${
                                  b.correct ? "text-[#1b4332]" : "text-amber-800"
                                }`}
                              >
                                {b.predicted_class}
                              </td>
                              <td className="py-3 px-4 text-right font-mono">{(b.probabilities.HLT * 100).toFixed(1)}%</td>
                              <td className="py-3 px-4 text-right font-mono">{(b.probabilities.BLD * 100).toFixed(1)}%</td>
                              <td className="py-3 px-4 text-right font-mono">{(b.probabilities.PVY * 100).toFixed(1)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {activeBox && (
                      <div className="space-y-3">
                        <div className="text-[16px] font-semibold text-stone-800">
                          Selected Plant Box #{activeBox.box_index} &mdash; 20-Band Spectrum (Truth:{" "}
                          <span className="font-mono">{activeBox.true_class}</span>, Predicted:{" "}
                          <span className="font-mono">{activeBox.predicted_class}</span>)
                        </div>
                        <SpectralChart
                          data={{
                            sample_id: `Tile_${prediction.tile_id}_Box_${activeBox.box_index}`,
                            mode: "single_pixel",
                            bounds: { row_start: 0, row_end: 1, col_start: 0, col_end: 1 },
                            pixel_count: activeBox.valid_pixels,
                            finite_pixel_count: activeBox.valid_pixels,
                            wavelength_unit: "nm",
                            wavelengths: prediction.wavelengths_nm,
                            mean_spectrum: activeBox.median_20b_spectrum,
                            std_spectrum: activeBox.median_20b_spectrum.map(() => 0),
                            q25_spectrum: activeBox.median_20b_spectrum,
                            q75_spectrum: activeBox.median_20b_spectrum,
                            max_reflectance: Math.max(...activeBox.median_20b_spectrum),
                            min_reflectance: Math.min(...activeBox.median_20b_spectrum),
                            has_gt_one: false,
                            class_breakdown: {},
                            edge_flags: { blue_edge_lt_nm: 425.0, nir_edge_ge_nm: 965.0 },
                          }}
                          yAxisLabel="Normalized 20-Band Intensity"
                          showReflectanceThreshold={false}
                          sensorBandDescription="Wageningen 20 spectral bands (420–970 nm)"
                        />
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </section>

      {/* ================================================================= */}
      {/* COMPACT METHODOLOGY & WATER-STRESS COVERAGE SECTION               */}
      {/* ================================================================= */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="surface-card p-7 space-y-3.5">
          <div className="flex items-center gap-3 text-stone-950">
            <Droplets className="w-6 h-6 text-[#2d6a4f] shrink-0" />
            <h3 className="text-[21px] font-bold">Crop Water-Stress Assessment</h3>
          </div>
          <p className="text-[16px] text-stone-700 leading-relaxed">
            Current crop water-stress analysis is supported through hyperspectral vegetation indices and spectral
            screening. A separately trained supervised water-stress classifier is not yet available because access to the
            selected labelled Pearl Millet reference dataset requires institutional approval.
          </p>
          <div className="pt-1 text-[14.5px] text-stone-600 leading-relaxed">
            <strong>Reference Provenance:</strong> {millet.dataset_name} ({millet.sensor}) &bull; Classes documented:{" "}
            {millet.classes_documented.join(", ")} &bull;{" "}
            <a href={millet.repository_url} target="_blank" rel="noreferrer" className="text-[#2d6a4f] font-semibold underline">
              Repository
            </a>
          </div>
        </div>

        <div className="surface-card p-7 space-y-3.5">
          <div className="flex items-center gap-3 text-stone-950 font-bold text-[21px]">
            <ShieldAlert className="w-6 h-6 text-amber-700 shrink-0" /> Scientific Scope &amp; Limitations
          </div>
          <ul className="list-disc pl-5 space-y-2 text-[15.5px] text-stone-700 leading-relaxed">
            {meta ? (
              meta.limitations.map((lim, idx) => <li key={idx}>{lim}</li>)
            ) : (
              <li>Supervised predictions apply strictly to held-out benchmark domains and are not field diagnoses.</li>
            )}
          </ul>
        </div>
      </section>
    </div>
  );
};
