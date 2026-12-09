import React, { useRef, useState } from "react";
import { Maximize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { FullscreenModal } from "./FullscreenModal";

interface InteractiveImageSelectorProps {
  rgbDataUrl: string;
  imageWidth: number;
  imageHeight: number;
  mode: "single_pixel" | "region";
  pixelCol: number;
  pixelRow: number;
  roiCols: [number, number];
  roiRows: [number, number];
  onSelectPixel: (col: number, row: number) => void;
  onSelectRegion: (colStart: number, colEnd: number, rowStart: number, rowEnd: number) => void;
}

export const InteractiveImageSelector: React.FC<InteractiveImageSelectorProps> = ({
  rgbDataUrl,
  imageWidth,
  imageHeight,
  mode,
  pixelCol,
  pixelRow,
  roiCols,
  roiRows,
  onSelectPixel,
  onSelectRegion,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{ col: number; row: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ col: number; row: number } | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [zoom, setZoom] = useState(1);

  const clientToImageCoords = (clientX: number, clientY: number) => {
    const el = containerRef.current;
    if (!el) return { col: 0, row: 0 };
    const rect = el.getBoundingClientRect();
    const normX = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const normY = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    return {
      col: Math.min(imageWidth - 1, Math.max(0, Math.floor(normX * imageWidth))),
      row: Math.min(imageHeight - 1, Math.max(0, Math.floor(normY * imageHeight))),
    };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    const coords = clientToImageCoords(e.clientX, e.clientY);
    if (mode === "single_pixel") {
      onSelectPixel(coords.col, coords.row);
    } else {
      setDragStart(coords);
      setDragCurrent(coords);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (mode === "region" && dragStart) {
      setDragCurrent(clientToImageCoords(e.clientX, e.clientY));
    }
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLDivElement>) => {
    if (mode === "region" && dragStart) {
      const end = clientToImageCoords(e.clientX, e.clientY);
      const c0 = Math.min(dragStart.col, end.col);
      const c1 = Math.max(dragStart.col, end.col) + 1;
      const r0 = Math.min(dragStart.row, end.row);
      const r1 = Math.max(dragStart.row, end.row) + 1;

      if (c1 - c0 < 4 || r1 - r0 < 4) {
        const half = Math.max(15, Math.round(imageWidth * 0.04));
        const rc0 = Math.max(0, end.col - half);
        const rc1 = Math.min(imageWidth, rc0 + half * 2);
        const rr0 = Math.max(0, end.row - half);
        const rr1 = Math.min(imageHeight, rr0 + half * 2);
        onSelectRegion(rc0, rc1, rr0, rr1);
      } else {
        onSelectRegion(c0, Math.min(imageWidth, c1), r0, Math.min(imageHeight, r1));
      }
      setDragStart(null);
      setDragCurrent(null);
    }
  };

  const activeRoi =
    mode === "region" && dragStart && dragCurrent
      ? {
          c0: Math.min(dragStart.col, dragCurrent.col),
          c1: Math.max(dragStart.col, dragCurrent.col) + 1,
          r0: Math.min(dragStart.row, dragCurrent.row),
          r1: Math.max(dragStart.row, dragCurrent.row) + 1,
        }
      : {
          c0: roiCols[0],
          c1: roiCols[1],
          r0: roiRows[0],
          r1: roiRows[1],
        };

  return (
    <div>
      <div
        ref={containerRef}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          if (dragStart) {
            setDragStart(null);
            setDragCurrent(null);
          }
        }}
        className="relative w-full aspect-square max-w-[540px] mx-auto rounded-2xl overflow-hidden border border-stone-300 cursor-crosshair select-none bg-stone-950 shadow-sm"
      >
        <img
          src={rgbDataUrl}
          alt="Interactive RGB leaf selection canvas"
          draggable={false}
          className="w-full h-full object-fill block pointer-events-none"
        />

        {/* Crisp live coordinate badge */}
        <div className="absolute top-3 left-3 px-3 py-1.5 rounded-lg bg-stone-950/80 text-white font-mono text-[13.5px] pointer-events-none tabular-nums border border-white/15 backdrop-blur-[2px]">
          {mode === "single_pixel"
            ? `px (${pixelCol}, ${pixelRow})`
            : `ROI [${activeRoi.c0}..${activeRoi.c1}, ${activeRoi.r0}..${activeRoi.r1}]`}
        </div>

        {/* Fullscreen zoom inspect trigger isolated from drag handlers */}
        <button
          type="button"
          onMouseDown={(e) => e.stopPropagation()}
          onClick={(e) => {
            e.stopPropagation();
            setZoom(1);
            setExpanded(true);
          }}
          title="Inspect RGB preview in fullscreen"
          className="absolute top-3 right-3 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-950/75 hover:bg-[#10281e] text-white text-[13.5px] font-semibold border border-white/20 shadow-sm cursor-pointer backdrop-blur-[2px]"
        >
          <Maximize2 className="w-4 h-4" />
          <span className="hidden sm:inline">Expand</span>
        </button>

        {mode === "single_pixel" ? (
          <>
            <div
              className="absolute top-0 bottom-0 w-px bg-amber-300/95 pointer-events-none"
              style={{ left: `${((pixelCol + 0.5) / imageWidth) * 100}%` }}
            />
            <div
              className="absolute left-0 right-0 h-px bg-amber-300/95 pointer-events-none"
              style={{ top: `${((pixelRow + 0.5) / imageHeight) * 100}%` }}
            />
            <div
              className="absolute w-4.5 h-4.5 -ml-[9px] -mt-[9px] rounded-full border-2 border-amber-300 bg-emerald-900/45 pointer-events-none shadow"
              style={{
                left: `${((pixelCol + 0.5) / imageWidth) * 100}%`,
                top: `${((pixelRow + 0.5) / imageHeight) * 100}%`,
              }}
            />
          </>
        ) : (
          <div
            className="absolute border-2 border-cyan-300 bg-cyan-400/15 pointer-events-none shadow-sm"
            style={{
              left: `${(activeRoi.c0 / imageWidth) * 100}%`,
              top: `${(activeRoi.r0 / imageHeight) * 100}%`,
              width: `${((activeRoi.c1 - activeRoi.c0) / imageWidth) * 100}%`,
              height: `${((activeRoi.r1 - activeRoi.r0) / imageHeight) * 100}%`,
            }}
          />
        )}
      </div>
      <p className="mt-3 text-[15px] text-stone-600 text-center">
        {mode === "single_pixel"
          ? "Click anywhere on the image to inspect an exact pixel."
          : "Click and drag across the image to draw a rectangular region (ROI)."}
      </p>

      <FullscreenModal
        isOpen={expanded}
        onClose={() => setExpanded(false)}
        title="High-Resolution Coordinate Reference View"
        subtitle={
          mode === "single_pixel"
            ? `Active marker at pixel (${pixelCol}, ${pixelRow}) on ${imageWidth}×${imageHeight} grid`
            : `Active ROI [cols ${activeRoi.c0}..${activeRoi.c1}, rows ${activeRoi.r0}..${activeRoi.r1}] on ${imageWidth}×${imageHeight} grid`
        }
        headerActions={
          <div className="inline-flex items-center gap-1.5 bg-stone-100 p-1 rounded-xl border border-stone-200">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
              aria-label="Zoom out"
              className="p-2 rounded-lg hover:bg-white text-stone-800"
            >
              <ZoomOut className="w-4 h-4" />
            </button>
            <span className="px-2.5 text-[14px] font-mono font-semibold text-stone-800 tabular-nums min-w-[58px] text-center">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(3.5, Number((z + 0.25).toFixed(2))))}
              aria-label="Zoom in"
              className="p-2 rounded-lg hover:bg-white text-stone-800"
            >
              <ZoomIn className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              aria-label="Reset zoom"
              className="p-2 rounded-lg hover:bg-white text-stone-700"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>
        }
      >
        <div className="w-full min-h-[60vh] overflow-auto rounded-xl bg-stone-950 border border-stone-200 p-4 flex items-center justify-center">
          <img
            src={rgbDataUrl}
            alt="Fullscreen RGB coordinate reference"
            style={{ transform: `scale(${zoom})`, transformOrigin: "center center" }}
            className="max-h-[72vh] w-auto object-contain transition-transform duration-150 ease-out"
          />
        </div>
      </FullscreenModal>
    </div>
  );
};
