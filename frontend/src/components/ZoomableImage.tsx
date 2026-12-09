import React, { useState } from "react";
import { Maximize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { FullscreenModal } from "./FullscreenModal";

interface ZoomableImageProps {
  src: string;
  alt: string;
  title: string;
  subtitle?: string;
  className?: string;
  wrapperClassName?: string;
  maxWidthClass?: string;
}

export const ZoomableImage: React.FC<ZoomableImageProps> = ({
  src,
  alt,
  title,
  subtitle,
  className = "w-full rounded-xl border border-stone-200 bg-stone-950 block",
  wrapperClassName = "",
  maxWidthClass = "",
}) => {
  const [open, setOpen] = useState(false);
  const [zoom, setZoom] = useState(1);

  const handleOpen = () => {
    setZoom(1);
    setOpen(true);
  };

  return (
    <>
      <div className={`group relative ${maxWidthClass} ${wrapperClassName}`}>
        <img src={src} alt={alt} className={className} />
        <button
          type="button"
          onClick={handleOpen}
          title={`Expand ${title} in fullscreen viewer`}
          className="absolute top-3 right-3 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-950/75 hover:bg-[#10281e] text-white text-[13.5px] font-semibold border border-white/20 shadow-sm opacity-90 group-hover:opacity-100 transition-all backdrop-blur-[2px]"
        >
          <Maximize2 className="w-4 h-4" />
          <span className="hidden sm:inline">Expand</span>
        </button>
      </div>

      <FullscreenModal
        isOpen={open}
        onClose={() => setOpen(false)}
        title={title}
        subtitle={subtitle}
        headerActions={
          <div className="inline-flex items-center gap-1.5 bg-stone-100 p-1 rounded-xl border border-stone-200">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
              aria-label="Zoom out"
              className="p-2 rounded-lg hover:bg-white text-stone-800 transition-colors"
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
              className="p-2 rounded-lg hover:bg-white text-stone-800 transition-colors"
            >
              <ZoomIn className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              aria-label="Reset zoom"
              className="p-2 rounded-lg hover:bg-white text-stone-700 transition-colors"
              title="Reset zoom to 100%"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>
        }
      >
        <div className="w-full min-h-[60vh] overflow-auto rounded-xl bg-stone-950 border border-stone-200 p-4 flex items-center justify-center">
          <img
            src={src}
            alt={alt}
            style={{ transform: `scale(${zoom})`, transformOrigin: "center center" }}
            className="max-h-[72vh] w-auto object-contain transition-transform duration-150 ease-out"
          />
        </div>
      </FullscreenModal>
    </>
  );
};
