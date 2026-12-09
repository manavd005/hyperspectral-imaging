import React, { useEffect, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Command,
  Compass,
  Cpu,
  Eye,
  Layers,
  LayoutDashboard,
  LineChart,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  PlayCircle,
  Search,
  SlidersHorizontal,
  X,
} from "lucide-react";
import type { NavPageId, SampleListItem, SamplesListResponse, UavFlightsListResponse } from "../types/api";

interface LayoutProps {
  activePage: NavPageId;
  onNavigate: (page: NavPageId) => void;
  samplesCatalog: SamplesListResponse | null;
  selectedSampleId: string;
  onSelectSample: (sampleId: string) => void;
  uavCatalog: UavFlightsListResponse | null;
  selectedFlightId: string;
  onSelectFlight: (flightId: string) => void;
  toleranceNm: number;
  onChangeToleranceNm: (val: number) => void;
  saviL: number;
  onChangeSaviL: (val: number) => void;
  onOpenCommandPalette: () => void;
  children: React.ReactNode;
}

const EXPLORER_NAV_ITEMS: Array<{
  id: NavPageId;
  label: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "overview", label: "Overview", subtitle: "Platform & scope", icon: LayoutDashboard },
  { id: "analysis", label: "Sample Analysis", subtitle: "RGB, CIR & masks", icon: Eye },
  { id: "vegetation", label: "Vegetation Health", subtitle: "5 spectral indices", icon: Activity },
  { id: "spectral", label: "Spectral Explorer", subtitle: "204-band curves", icon: LineChart },
  { id: "segmentation", label: "Segmentation Comparison", subtitle: "Masks & deltas", icon: Layers },
  { id: "field", label: "Field Monitoring", subtitle: "UAV aerial swath", icon: Compass },
];

export const Layout: React.FC<LayoutProps> = ({
  activePage,
  onNavigate,
  samplesCatalog,
  selectedSampleId,
  onSelectSample,
  uavCatalog,
  selectedFlightId,
  onSelectFlight,
  toleranceNm,
  onChangeToleranceNm,
  saviL,
  onChangeSaviL,
  onOpenCommandPalette,
  children,
}) => {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("hypercrop_sidebar_collapsed") === "true";
    } catch {
      return false;
    }
  });
  const [isMac, setIsMac] = useState(true);

  useEffect(() => {
    setIsMac(/Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent));
  }, []);

  const toggleSidebarCollapse = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("hypercrop_sidebar_collapsed", String(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  const samples: SampleListItem[] = samplesCatalog?.samples ?? [];
  const activeSample = samples.find((s) => s.sample_id === selectedSampleId);
  const availCount = samplesCatalog?.dataset_availability.available_sample_ids.length ?? 0;
  const totalCount = samplesCatalog?.dataset_availability.total_expected ?? 8;
  const uavFlights = uavCatalog?.flights ?? [];

  const isWorkflowActive = activePage === "new_analysis";
  const isExperimentalActive = activePage === "experimental";

  const handleNavClick = (page: NavPageId) => {
    onNavigate(page);
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#f7f6f2] text-stone-900">
      {/* Mobile Top Drawer Bar */}
      <div className="lg:hidden bg-[#10281e] text-white px-5 py-4 flex items-center justify-between border-b border-[#1f4636]">
        <div className="flex items-center gap-3.5">
          <div className="h-10 w-10 rounded-xl bg-[#2d6a4f] border border-[#74c69d]/45 flex items-center justify-center font-bold text-base tracking-tight shadow-xs">
            HC
          </div>
          <div>
            <div className="text-[18px] font-bold leading-tight">HyperCrop</div>
            <div className="text-[13px] text-emerald-200/85">Health Intelligence</div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOpenCommandPalette}
            aria-label="Open command palette"
            className="p-2.5 rounded-xl bg-[#1a3e2e] hover:bg-[#23523d] text-emerald-50"
          >
            <Search className="w-5 h-5" />
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen((v) => !v)}
            aria-label="Toggle navigation menu"
            className="p-2.5 rounded-xl bg-[#1a3e2e] hover:bg-[#23523d] text-emerald-50"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Deep Forest Sidebar Navigation */}
      <aside
        className={`${
          mobileMenuOpen ? "flex" : "hidden"
        } lg:flex w-full ${
          sidebarCollapsed ? "lg:w-[92px]" : "lg:w-[336px]"
        } shrink-0 bg-[#10281e] text-stone-100 flex-col justify-between border-b lg:border-b-0 lg:border-r border-[#1f4636] transition-[width] duration-200 ease-out`}
      >
        <div>
          {/* Desktop Brand Header & Collapse Control */}
          <div
            className={`hidden lg:flex flex-col border-b border-[#1f4636] ${
              sidebarCollapsed ? "px-4 py-5 items-center gap-3" : "px-6 py-6"
            }`}
          >
            <div className={`flex items-center ${sidebarCollapsed ? "justify-center" : "justify-between"} w-full gap-3`}>
              <div className="flex items-center gap-3.5 min-w-0">
                <div className="h-12 w-12 rounded-xl bg-gradient-to-br from-[#2d6a4f] to-[#1b4332] border border-[#74c69d]/45 flex items-center justify-center text-white font-bold text-lg shadow-sm shrink-0">
                  HC
                </div>
                {!sidebarCollapsed && (
                  <div className="min-w-0">
                    <h1 className="text-[20px] font-bold tracking-tight text-white leading-tight truncate">
                      HyperCrop
                    </h1>
                    <p className="text-[14px] text-emerald-200/90 leading-tight mt-0.5 font-medium truncate">
                      Health Intelligence
                    </p>
                  </div>
                )}
              </div>

              {!sidebarCollapsed && (
                <button
                  type="button"
                  onClick={toggleSidebarCollapse}
                  title="Collapse navigation sidebar"
                  aria-label="Collapse navigation sidebar"
                  className="p-2 rounded-xl text-emerald-200/80 hover:text-white hover:bg-[#1a3e2e] transition-colors shrink-0"
                >
                  <PanelLeftClose className="w-5 h-5" />
                </button>
              )}
            </div>

            {sidebarCollapsed ? (
              <button
                type="button"
                onClick={toggleSidebarCollapse}
                title="Expand navigation sidebar"
                aria-label="Expand navigation sidebar"
                className="p-2.5 rounded-xl text-emerald-200 hover:text-white bg-[#17392b] hover:bg-[#214f3c] transition-colors"
              >
                <PanelLeftOpen className="w-5 h-5" />
              </button>
            ) : (
              <p className="mt-4 text-[14.5px] text-emerald-100/80 leading-relaxed">
                Scientific hyperspectral crop analysis across benchtop leaves, UAV flight lines, and trained ML models.
              </p>
            )}
          </div>

          {/* Primary Workspaces */}
          <div className={`${sidebarCollapsed ? "px-3 pt-5 pb-3" : "px-4 pt-6 pb-3"} space-y-2.5`}>
            {!sidebarCollapsed && (
              <div className="px-3 text-[13.5px] font-semibold uppercase tracking-[0.07em] text-emerald-300/85">
                Primary Workspaces
              </div>
            )}

            <button
              type="button"
              title={sidebarCollapsed ? "New Analysis — 5-step guided workspace" : undefined}
              onClick={() => handleNavClick("new_analysis")}
              className={`relative w-full flex items-center ${
                sidebarCollapsed ? "justify-center px-3 py-3.5" : "gap-3.5 px-4 py-3.5"
              } rounded-xl text-left transition-all duration-150 ${
                isWorkflowActive
                  ? "bg-[#2d6a4f] text-white shadow-sm ring-1 ring-[#74c69d]/50"
                  : "text-emerald-50 bg-[#163628] hover:bg-[#1f4b38]"
              }`}
            >
              {isWorkflowActive && (
                <span className="absolute left-0 top-2.5 bottom-2.5 w-1 rounded-r-full bg-[#95d5b2]" />
              )}
              <PlayCircle
                className={`w-6 h-6 shrink-0 transition-transform ${
                  isWorkflowActive ? "text-emerald-100 scale-105" : "text-emerald-300"
                }`}
              />
              {!sidebarCollapsed && (
                <div className="min-w-0">
                  <div className="text-[16.5px] font-semibold leading-snug">New Analysis</div>
                  <div className="text-[14px] text-emerald-100/80 leading-snug mt-0.5">5-step guided workspace</div>
                </div>
              )}
            </button>

            <button
              type="button"
              title={sidebarCollapsed ? "Machine Learning & Disease Detection" : undefined}
              onClick={() => handleNavClick("experimental")}
              className={`relative w-full flex items-center ${
                sidebarCollapsed ? "justify-center px-3 py-3.5" : "gap-3.5 px-4 py-3.5"
              } rounded-xl text-left transition-all duration-150 ${
                isExperimentalActive
                  ? "bg-[#2d6a4f] text-white shadow-sm ring-1 ring-[#74c69d]/50"
                  : "text-emerald-50 bg-[#163628] hover:bg-[#1f4b38]"
              }`}
            >
              {isExperimentalActive && (
                <span className="absolute left-0 top-2.5 bottom-2.5 w-1 rounded-r-full bg-[#95d5b2]" />
              )}
              <Cpu
                className={`w-6 h-6 shrink-0 transition-transform ${
                  isExperimentalActive ? "text-emerald-100 scale-105" : "text-emerald-300"
                }`}
              />
              {!sidebarCollapsed && (
                <div className="min-w-0">
                  <div className="text-[16.5px] font-semibold leading-snug">Machine Learning &amp; Disease Detection</div>
                  <div className="text-[14px] text-emerald-100/80 leading-snug mt-0.5">Trained models &amp; inference</div>
                </div>
              )}
            </button>
          </div>

          {/* Research Explorer Section */}
          <nav className={`${sidebarCollapsed ? "px-3 py-4" : "px-4 py-5"} space-y-2 border-t border-[#1f4636] mt-3`}>
            {!sidebarCollapsed && (
              <div className="px-3 pb-1.5 text-[13.5px] font-semibold uppercase tracking-[0.07em] text-emerald-300/85">
                Research Explorer
              </div>
            )}
            {EXPLORER_NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  title={sidebarCollapsed ? `${item.label} — ${item.subtitle}` : undefined}
                  onClick={() => handleNavClick(item.id)}
                  className={`relative w-full flex items-center ${
                    sidebarCollapsed ? "justify-center px-3 py-3" : "gap-3.5 px-4 py-3"
                  } rounded-xl text-left transition-all duration-150 ${
                    isActive
                      ? "bg-[#2d6a4f] text-white shadow-xs ring-1 ring-[#74c69d]/45"
                      : "text-emerald-100/90 hover:bg-[#193b2d] hover:text-white"
                  }`}
                >
                  {isActive && <span className="absolute left-0 top-2.5 bottom-2.5 w-1 rounded-r-full bg-[#95d5b2]" />}
                  <Icon
                    className={`w-[22px] h-[22px] shrink-0 transition-transform ${
                      isActive ? "text-emerald-100 scale-105" : "text-emerald-300/85"
                    }`}
                  />
                  {!sidebarCollapsed && (
                    <div className="min-w-0">
                      <div className="text-[16px] font-semibold leading-snug">{item.label}</div>
                      <div className="text-[13.5px] text-emerald-200/75 leading-snug mt-0.5">{item.subtitle}</div>
                    </div>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Optional Advanced Parameters (Research Explorer when expanded) */}
          {!isWorkflowActive && !isExperimentalActive && !sidebarCollapsed && (
            <div className="px-4 pt-3 pb-5 border-t border-[#1f4636]">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="w-full flex items-center justify-between px-3 py-3 text-[15px] font-semibold text-emerald-100/90 hover:text-white rounded-xl hover:bg-[#193b2d] transition-colors"
              >
                <span className="inline-flex items-center gap-2.5">
                  <SlidersHorizontal className="w-5 h-5 text-emerald-300" />
                  Advanced Parameters
                </span>
                {showAdvanced ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
              </button>

              {showAdvanced && (
                <div className="mt-2.5 px-4 py-4 rounded-xl bg-[#0b1d16] border border-[#1f4636] space-y-4 text-[14.5px]">
                  <div>
                    <div className="flex justify-between text-emerald-100 mb-1.5">
                      <label htmlFor="tol-slider">Band tolerance (nm)</label>
                      <span className="font-mono font-semibold tabular-nums">{toleranceNm.toFixed(1)}</span>
                    </div>
                    <input
                      id="tol-slider"
                      type="range"
                      min={5}
                      max={30}
                      step={0.5}
                      value={toleranceNm}
                      onChange={(e) => onChangeToleranceNm(Number(e.target.value))}
                      className="w-full accent-[#52b788]"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-emerald-100 mb-1.5">
                      <label htmlFor="savi-slider">SAVI soil factor (L)</label>
                      <span className="font-mono font-semibold tabular-nums">{saviL.toFixed(2)}</span>
                    </div>
                    <input
                      id="savi-slider"
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={saviL}
                      onChange={(e) => onChangeSaviL(Number(e.target.value))}
                      className="w-full accent-[#52b788]"
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Bottom Dataset Status Footer */}
        <div
          className={`${
            sidebarCollapsed ? "p-3 items-center text-center" : "p-5"
          } border-t border-[#1f4636] text-[14px] text-emerald-100/90 space-y-3 flex flex-col`}
        >
          {sidebarCollapsed ? (
            <>
              <div
                title={`Leaf Cubes: ${availCount}/${totalCount} Ready`}
                className="px-2 py-1 rounded-lg bg-emerald-500/20 text-emerald-200 border border-emerald-400/35 text-[12px] font-bold tabular-nums"
              >
                {availCount}/{totalCount}
              </div>
              <div
                title={`UAV Flight Strips: ${uavFlights.length} Ready`}
                className="px-2 py-1 rounded-lg bg-emerald-500/20 text-emerald-200 border border-emerald-400/35 text-[12px] font-bold tabular-nums"
              >
                UAV {uavFlights.length}
              </div>
            </>
          ) : (
            <>
              <div className="flex items-center justify-between">
                <span className="font-medium text-[14.5px]">Leaf Cubes</span>
                <span
                  className={`px-3 py-0.5 rounded-full text-[13px] font-semibold tabular-nums ${
                    availCount === totalCount
                      ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/35"
                      : "bg-amber-500/20 text-amber-200 border border-amber-400/35"
                  }`}
                >
                  {availCount}/{totalCount} Ready
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="font-medium text-[14.5px]">UAV Flight Strips</span>
                <span
                  className={`px-3 py-0.5 rounded-full text-[13px] font-semibold tabular-nums ${
                    uavFlights.length > 0
                      ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/35"
                      : "bg-amber-500/20 text-amber-200 border border-amber-400/35"
                  }`}
                >
                  {uavFlights.length} Ready
                </span>
              </div>
              <p className="text-[13px] text-emerald-200/75 leading-relaxed pt-1">
                Scientific crop research platform. Exploratory indices remain non-diagnostic.
              </p>
            </>
          )}
        </div>
      </aside>

      {/* Main Content Workspace */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Refined Sticky Context Bar */}
        <header className="bg-white/95 backdrop-blur-xs border-b border-stone-200/90 px-6 lg:px-10 py-4 flex flex-wrap items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex flex-wrap items-center gap-3.5 min-w-0 flex-1">
            {isExperimentalActive ? (
              <div className="flex items-center gap-3.5 flex-wrap">
                <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14px] font-semibold border border-[#cfe0d5]">
                  Machine Learning &amp; Disease Detection
                </span>
                <span className="text-[15.5px] font-medium text-stone-700">
                  Trained on Wageningen UAV Potato dataset (separate from UAVINE &amp; Grapevine screening)
                </span>
              </div>
            ) : isWorkflowActive ? (
              <div className="flex items-center gap-3.5 flex-wrap">
                <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] text-[14px] font-semibold border border-[#cfe0d5]">
                  Guided Workflow
                </span>
                <span className="text-[15.5px] font-medium text-stone-700">
                  5-step verifiable execution over local UAVINE &amp; Grapevine cubes
                </span>
              </div>
            ) : activePage === "field" ? (
              <>
                <div className="flex items-center gap-3 flex-wrap">
                  <label htmlFor="uav-flight-select" className="text-[13px] font-semibold uppercase tracking-wider text-stone-500">
                    UAV Flight Strip
                  </label>
                  <select
                    id="uav-flight-select"
                    value={selectedFlightId}
                    onChange={(e) => onSelectFlight(e.target.value)}
                    className="rounded-xl border border-stone-300 bg-[#fafaf8] px-4 py-2 text-[15.5px] font-medium text-stone-900 focus:ring-2 focus:ring-[#2d6a4f]"
                  >
                    {uavFlights.length === 0 ? (
                      <option value="">No local UAV flight lines found</option>
                    ) : (
                      uavFlights.map((f) => (
                        <option key={f.flight_id} value={f.flight_id}>
                          {f.display_name} ({f.dat_size_mb.toFixed(0)} MB)
                        </option>
                      ))
                    )}
                  </select>
                </div>
                <div className="hidden xl:flex flex-wrap items-center gap-2.5 text-[14.5px]">
                  <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] font-medium border border-[#cfe0d5]">
                    UAVINE Korinthos (3 cm GSD)
                  </span>
                  <span className="px-3.5 py-1.5 rounded-xl bg-stone-100 text-stone-800 border border-stone-200">
                    Specim AFX-10
                  </span>
                </div>
              </>
            ) : (
              <>
                <div className="flex items-center gap-3 flex-wrap">
                  <label htmlFor="global-sample-select" className="text-[13px] font-semibold uppercase tracking-wider text-stone-500">
                    Grapevine Sample
                  </label>
                  <select
                    id="global-sample-select"
                    value={selectedSampleId}
                    onChange={(e) => onSelectSample(e.target.value)}
                    className="rounded-xl border border-stone-300 bg-[#fafaf8] px-4 py-2 text-[15.5px] font-medium text-stone-900 focus:ring-2 focus:ring-[#2d6a4f]"
                  >
                    {samples.length === 0 ? (
                      <option value={selectedSampleId}>{selectedSampleId}</option>
                    ) : (
                      samples.map((s) => (
                        <option key={s.sample_id} value={s.sample_id}>
                          {s.sample_id} — {s.variety} ({s.plot_location}) — {s.condition}
                          {s.available_locally ? "" : " [Missing locally]"}
                        </option>
                      ))
                    )}
                  </select>
                </div>

                {activeSample && (
                  <div className="hidden xl:flex flex-wrap items-center gap-2.5 text-[14.5px]">
                    <span className="px-3.5 py-1.5 rounded-xl bg-[#eef5f0] text-[#1b4332] font-medium border border-[#cfe0d5]">
                      Variety: {activeSample.variety}
                    </span>
                    <span className="px-3.5 py-1.5 rounded-xl bg-stone-100 text-stone-800 border border-stone-200">
                      Plot: {activeSample.plot_location}
                    </span>
                    <span className="px-3.5 py-1.5 rounded-xl bg-stone-100 text-stone-800 border border-stone-200">
                      Label: {activeSample.condition}
                    </span>
                  </div>
                )}
              </>
            )}
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={onOpenCommandPalette}
              className="hidden sm:inline-flex items-center gap-2.5 px-3.5 py-2 rounded-xl border border-stone-300 bg-[#fafaf8] hover:bg-[#eef5f0] hover:border-[#cfe0d5] text-stone-700 hover:text-[#1b4332] text-[14.5px] font-medium transition-colors"
              title="Open Quick Navigation Palette"
            >
              <Search className="w-4 h-4 text-[#2d6a4f]" />
              <span>Quick Jump</span>
              <kbd className="inline-flex items-center gap-0.5 px-2 py-0.5 rounded-md bg-white border border-stone-300 font-mono text-[12.5px] text-stone-600">
                {isMac ? <Command className="w-3 h-3" /> : "Ctrl+"}K
              </kbd>
            </button>

            {isExperimentalActive ? (
              <button
                type="button"
                onClick={() => onNavigate("new_analysis")}
                className="text-[15px] font-semibold text-[#2d6a4f] hover:text-[#1b4332] hover:underline"
              >
                &larr; Open New Analysis
              </button>
            ) : isWorkflowActive ? (
              <button
                type="button"
                onClick={() => onNavigate("overview")}
                className="text-[15px] font-semibold text-[#2d6a4f] hover:text-[#1b4332] hover:underline"
              >
                Open Research Explorer &rarr;
              </button>
            ) : null}
          </div>
        </header>

        <main
          key={activePage}
          className="flex-1 px-6 py-8 lg:px-10 lg:py-10 max-w-[1480px] w-full mx-auto animate-page-enter"
        >
          {children}
        </main>
      </div>
    </div>
  );
};
