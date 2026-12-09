import React, { useEffect } from "react";
import { X } from "lucide-react";

interface FullscreenModalProps {
  isOpen: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  headerActions?: React.ReactNode;
  children: React.ReactNode;
}

export const FullscreenModal: React.FC<FullscreenModalProps> = ({
  isOpen,
  onClose,
  title,
  subtitle,
  headerActions,
  children,
}) => {
  useEffect(() => {
    if (!isOpen) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", handleKey);
      document.body.style.overflow = prevOverflow;
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-stone-950/70 backdrop-blur-[2px] p-4 sm:p-6 lg:p-8"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div
        className="animate-modal-enter w-full max-w-6xl max-h-[92vh] flex flex-col rounded-2xl bg-white border border-stone-200 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 bg-[#fafaf8] border-b border-stone-200 flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-0">
            <h3 className="text-[20px] sm:text-[22px] font-bold text-stone-950 truncate">{title}</h3>
            {subtitle && <p className="text-[14.5px] text-stone-600 mt-0.5 truncate">{subtitle}</p>}
          </div>
          <div className="flex items-center gap-2.5 shrink-0">
            {headerActions}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close fullscreen view"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-stone-300 bg-white hover:bg-stone-100 text-stone-800 text-[15px] font-semibold transition-colors"
            >
              <X className="w-4 h-4" /> Close
            </button>
          </div>
        </div>
        <div className="flex-1 overflow-auto p-6 lg:p-8 bg-white">{children}</div>
      </div>
    </div>
  );
};
