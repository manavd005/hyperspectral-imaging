import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Compass,
  CornerDownLeft,
  Cpu,
  Eye,
  Layers,
  LayoutDashboard,
  Leaf,
  LineChart,
  PlayCircle,
  Search,
  X,
} from "lucide-react";
import type { NavPageId, SampleListItem, UavFlightListItem } from "../types/api";

interface CommandItem {
  id: string;
  category: string;
  title: string;
  subtitle: string;
  keywords: string;
  icon: React.ComponentType<{ className?: string }>;
  action: () => void;
}

interface CommandPaletteProps {
  isOpen: boolean;
  onClose: () => void;
  activePage: NavPageId;
  onNavigate: (page: NavPageId) => void;
  samples: SampleListItem[];
  onSelectSample: (sampleId: string) => void;
  uavFlights: UavFlightListItem[];
  onSelectFlight: (flightId: string) => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  isOpen,
  onClose,
  activePage,
  onNavigate,
  samples,
  onSelectSample,
  uavFlights,
  onSelectFlight,
}) => {
  const [query, setQuery] = useState("");
  const [highlightIdx, setHighlightIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const items: CommandItem[] = useMemo(() => {
    const pages: CommandItem[] = [
      {
        id: "page-new-analysis",
        category: "Primary Workspaces",
        title: "New Analysis",
        subtitle: "5-step guided hyperspectral execution pipeline",
        keywords: "workflow wizard guided steps uav grapevine",
        icon: PlayCircle,
        action: () => onNavigate("new_analysis"),
      },
      {
        id: "page-ml-disease",
        category: "Primary Workspaces",
        title: "Machine Learning & Disease Detection",
        subtitle: "Potato Deep MLP & Random Forest models, Fold 4 inference, crop water-stress note",
        keywords: "ml ai deep mlp random forest potato disease detection fold 4 hlt bld pvy water stress",
        icon: Cpu,
        action: () => onNavigate("experimental"),
      },
      {
        id: "page-overview",
        category: "Research Explorer",
        title: "Overview",
        subtitle: "Platform scope, Grapevine dataset inventory, Dualex table",
        keywords: "home overview dashboard dataset summary",
        icon: LayoutDashboard,
        action: () => onNavigate("overview"),
      },
      {
        id: "page-analysis",
        category: "Research Explorer",
        title: "Sample Analysis",
        subtitle: "RGB, CIR false-color, conservative & inclusive leaf masks",
        keywords: "rgb cir mask composite sample overlay",
        icon: Eye,
        action: () => onNavigate("analysis"),
      },
      {
        id: "page-vegetation",
        category: "Research Explorer",
        title: "Vegetation Health",
        subtitle: "Spatial heatmaps & statistics for NDVI, NDRE, GNDVI, SAVI, PRI",
        keywords: "ndvi ndre gndvi savi pri indices vegetation health heatmaps",
        icon: Activity,
        action: () => onNavigate("vegetation"),
      },
      {
        id: "page-spectral",
        category: "Research Explorer",
        title: "Spectral Explorer",
        subtitle: "Interactive 204-band leaf reflectance curve viewer & ROI selector",
        keywords: "spectrum curve 204 bands roi pixel wavelength",
        icon: LineChart,
        action: () => onNavigate("spectral"),
      },
      {
        id: "page-segmentation",
        category: "Research Explorer",
        title: "Segmentation Comparison",
        subtitle: "Conservative (5-class) vs. Inclusive (7-class) area deltas",
        keywords: "segmentation comparison masks shadows glare margins",
        icon: Layers,
        action: () => onNavigate("segmentation"),
      },
      {
        id: "page-field",
        category: "Research Explorer",
        title: "Field Monitoring",
        subtitle: "Aerial UAVINE Korinthos flight swath & UTM canopy tiers",
        keywords: "uav drone field monitoring uavine aerial utm flight strip",
        icon: Compass,
        action: () => onNavigate("field"),
      },
    ];

    const sampleCommands: CommandItem[] = samples.map((s) => ({
      id: `sample-${s.sample_id}`,
      category: "Grapevine Samples (Inspect in Sample Analysis)",
      title: `${s.sample_id} — ${s.variety}`,
      subtitle: `${s.plot_location} • ${s.condition} • Dualex Chl ${s.dualex.chl.toFixed(1)}`,
      keywords: `grapevine leaf sample ${s.sample_id} ${s.variety} ${s.plot_location} ${s.condition}`,
      icon: Leaf,
      action: () => {
        onSelectSample(s.sample_id);
        if (activePage === "new_analysis" || activePage === "experimental" || activePage === "field") {
          onNavigate("analysis");
        }
      },
    }));

    const flightCommands: CommandItem[] = uavFlights.map((f) => ({
      id: `uav-${f.flight_id}`,
      category: "UAV Aerial Swaths",
      title: f.display_name,
      subtitle: `Inspect aerial flight line (${f.dat_size_mb.toFixed(0)} MB) in Field Monitoring`,
      keywords: `uav drone flight line ${f.display_name} ${f.flight_id} aerial`,
      icon: Compass,
      action: () => {
        onSelectFlight(f.flight_id);
        onNavigate("field");
      },
    }));

    return [...pages, ...sampleCommands, ...flightCommands];
  }, [activePage, onNavigate, onSelectFlight, onSelectSample, samples, uavFlights]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.title.toLowerCase().includes(q) ||
        item.subtitle.toLowerCase().includes(q) ||
        item.keywords.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q),
    );
  }, [items, query]);

  useEffect(() => {
    if (isOpen) {
      setQuery("");
      setHighlightIdx(0);
      const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
      return () => window.clearTimeout(timer);
    }
  }, [isOpen]);

  useEffect(() => {
    setHighlightIdx(0);
  }, [query]);

  if (!isOpen) return null;

  const executeItem = (item: CommandItem | undefined) => {
    if (!item) return;
    item.action();
    onClose();
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setHighlightIdx((idx) => (filtered.length > 0 ? (idx + 1) % filtered.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlightIdx((idx) => (filtered.length > 0 ? (idx - 1 + filtered.length) % filtered.length : 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      executeItem(filtered[highlightIdx]);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[10vh] bg-stone-950/60 backdrop-blur-[2px] px-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Global Command Palette"
    >
      <div
        className="animate-modal-enter w-full max-w-2xl rounded-2xl bg-white border border-stone-200 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        <div className="flex items-center gap-3 px-5 py-4 border-b border-stone-200 bg-[#fafaf8]">
          <Search className="w-5 h-5 text-[#2d6a4f] shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to workspace, Research Explorer tab, sample cube, or ML view..."
            className="w-full bg-transparent text-[16px] sm:text-[17px] text-stone-950 placeholder:text-stone-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="p-1.5 rounded-lg text-stone-500 hover:bg-stone-200/70 hover:text-stone-900"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="max-h-[56vh] overflow-y-auto p-3 space-y-1.5">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-[15px] text-stone-500">
              No matching pages or datasets found for &ldquo;{query}&rdquo;.
            </div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              const isHighlighted = idx === highlightIdx;
              const prevCat = idx > 0 ? filtered[idx - 1].category : null;
              return (
                <React.Fragment key={item.id}>
                  {item.category !== prevCat && (
                    <div className="px-3 pt-2.5 pb-1 text-[12px] font-semibold uppercase tracking-wider text-stone-500">
                      {item.category}
                    </div>
                  )}
                  <button
                    type="button"
                    onMouseEnter={() => setHighlightIdx(idx)}
                    onClick={() => executeItem(item)}
                    className={`w-full flex items-center justify-between gap-3 px-3.5 py-3 rounded-xl text-left transition-colors ${
                      isHighlighted ? "bg-[#eef5f0] text-[#112a1f]" : "text-stone-800 hover:bg-stone-50"
                    }`}
                  >
                    <div className="flex items-center gap-3.5 min-w-0">
                      <div
                        className={`w-9 h-9 rounded-lg flex items-center justify-center shrink-0 ${
                          isHighlighted ? "bg-[#2d6a4f] text-white" : "bg-stone-100 text-stone-600"
                        }`}
                      >
                        <Icon className="w-5 h-5" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-[15.5px] font-semibold leading-snug truncate">{item.title}</div>
                        <div className="text-[13.5px] text-stone-500 leading-snug truncate">{item.subtitle}</div>
                      </div>
                    </div>
                    {isHighlighted && (
                      <span className="inline-flex items-center gap-1 text-[12.5px] font-medium text-[#2d6a4f] shrink-0">
                        Open <CornerDownLeft className="w-3.5 h-3.5" />
                      </span>
                    )}
                  </button>
                </React.Fragment>
              );
            })
          )}
        </div>

        <div className="px-5 py-3 bg-[#fafaf8] border-t border-stone-200 flex flex-wrap items-center justify-between gap-2 text-[13px] text-stone-500">
          <div className="flex items-center gap-4">
            <span>
              <kbd className="px-1.5 py-0.5 rounded bg-white border border-stone-300 font-mono text-[12px] text-stone-700">
                ↑↓
              </kbd>{" "}
              Navigate
            </span>
            <span>
              <kbd className="px-1.5 py-0.5 rounded bg-white border border-stone-300 font-mono text-[12px] text-stone-700">
                Enter
              </kbd>{" "}
              Select
            </span>
            <span>
              <kbd className="px-1.5 py-0.5 rounded bg-white border border-stone-300 font-mono text-[12px] text-stone-700">
                Esc
              </kbd>{" "}
              Dismiss
            </span>
          </div>
          <span>HyperCrop Quick Navigator</span>
        </div>
      </div>
    </div>
  );
};
