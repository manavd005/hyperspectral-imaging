import React, { createContext, useCallback, useContext, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";

export type ToastKind = "success" | "warning" | "error" | "info";

interface ToastItem {
  id: number;
  kind: ToastKind;
  title: string;
  message?: string;
}

interface ToastContextValue {
  pushToast: (kind: ToastKind, title: string, message?: string) => void;
}

const ToastContext = createContext<ToastContextValue>({
  pushToast: () => {},
});

export const useToast = () => useContext(ToastContext);

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const dismiss = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback(
    (kind: ToastKind, title: string, message?: string) => {
      const id = Date.now() + Math.floor(Math.random() * 10000);
      setToasts((prev) => [...prev.slice(-3), { id, kind, title, message }]);
      window.setTimeout(() => {
        dismiss(id);
      }, 4800);
    },
    [dismiss],
  );

  const iconFor = (kind: ToastKind) => {
    if (kind === "success") return <CheckCircle2 className="w-5 h-5 text-[#2d6a4f] shrink-0 mt-0.5" />;
    if (kind === "warning") return <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />;
    if (kind === "error") return <XCircle className="w-5 h-5 text-red-700 shrink-0 mt-0.5" />;
    return <Info className="w-5 h-5 text-[#2d6a4f] shrink-0 mt-0.5" />;
  };

  const stylesFor = (kind: ToastKind) => {
    if (kind === "success") return "bg-white border-[#b7d4c0] text-stone-950";
    if (kind === "warning") return "bg-amber-50 border-amber-300 text-amber-950";
    if (kind === "error") return "bg-red-50 border-red-300 text-red-950";
    return "bg-white border-stone-300 text-stone-950";
  };

  return (
    <ToastContext.Provider value={{ pushToast }}>
      {children}
      <div
        className="fixed bottom-5 right-5 z-50 flex flex-col gap-3 max-w-md w-[calc(100vw-2.5rem)] pointer-events-none"
        aria-live="polite"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`animate-toast-enter pointer-events-auto rounded-2xl border p-4 shadow-lg flex items-start gap-3 ${stylesFor(
              t.kind,
            )}`}
          >
            {iconFor(t.kind)}
            <div className="flex-1 min-w-0">
              <div className="text-[15px] font-bold leading-snug">{t.title}</div>
              {t.message && <p className="text-[14px] opacity-85 mt-0.5 leading-snug">{t.message}</p>}
            </div>
            <button
              type="button"
              onClick={() => dismiss(t.id)}
              aria-label="Dismiss notification"
              className="p-1 rounded-lg hover:bg-black/5 text-stone-500 hover:text-stone-900 shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
};
