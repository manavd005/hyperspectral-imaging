import React, { useEffect, useRef, useState } from "react";

interface AnimatedMetricValueProps {
  value: number;
  decimals?: number;
  suffix?: string;
  prefix?: string;
  localeFormat?: boolean;
  durationMs?: number;
  className?: string;
}

/**
 * Counts up smoothly from 0 on initial appearance only, avoiding distracting
 * re-animations when parent state or filters update afterward.
 */
export const AnimatedMetricValue: React.FC<AnimatedMetricValueProps> = ({
  value,
  decimals = 0,
  suffix = "",
  prefix = "",
  localeFormat = true,
  durationMs = 520,
  className = "",
}) => {
  const hasAnimatedRef = useRef(false);
  const [displayValue, setDisplayValue] = useState<number>(value);

  useEffect(() => {
    if (!Number.isFinite(value)) return;
    if (hasAnimatedRef.current) {
      setDisplayValue(value);
      return;
    }

    hasAnimatedRef.current = true;
    let rafId = 0;
    const startTime = performance.now();

    const tick = (now: number) => {
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplayValue(value * eased);
      if (progress < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        setDisplayValue(value);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [value, durationMs]);

  const formatted =
    decimals > 0
      ? displayValue.toFixed(decimals)
      : localeFormat
        ? Math.round(displayValue).toLocaleString()
        : String(Math.round(displayValue));

  return (
    <span className={`tabular-nums ${className}`}>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
};
