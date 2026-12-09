import { useEffect, useRef, useState } from "react";

export function useElementWidth() {
  const ref = useRef(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = ref.current;
    if (!element) return undefined;

    const update = (next) => {
      setWidth((previous) =>
        Math.abs(previous - next) < 0.5 ? previous : next
      );
    };

    update(element.getBoundingClientRect().width);
    if (typeof ResizeObserver === "undefined") return undefined;

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect) update(rect.width);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return [ref, width];
}

export function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

export function niceStep(range, count = 5) {
  const rough = range / Math.max(count, 1);
  if (!Number.isFinite(rough) || rough <= 0) return 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const normalised = rough / power;
  const nice = normalised <= 1 ? 1 : normalised <= 2 ? 2 : normalised <= 5 ? 5 : 10;
  return nice * power;
}

// Ticks anchored at zero, for values where an honest zero baseline matters
// (latency, throughput). Returns a domain that includes the maximum value.
export function ticksFromZero(maxValue, count = 5) {
  if (!Number.isFinite(maxValue) || maxValue <= 0) return [0, 1];
  const step = niceStep(maxValue, count);
  const ticks = [];
  const last = Math.ceil(maxValue / step);
  for (let index = 0; index <= last; index += 1) {
    ticks.push(Number((index * step).toPrecision(12)));
  }
  if (ticks.length < 2) ticks.push(step);
  return ticks;
}

// Ticks for a zoomed range (the per-request timeline), where zero would hide
// the variation we are trying to show.
export function ticksBetween(minValue, maxValue, count = 4) {
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) return [0, 1];
  let min = minValue;
  let max = maxValue;
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const step = niceStep(max - min, count);
  const start = Math.floor(min / step) * step;
  const end = Math.ceil(max / step) * step;
  const ticks = [];
  for (let value = start; value <= end + step * 0.5; value += step) {
    ticks.push(Number(value.toPrecision(12)));
  }
  if (ticks.length < 2) ticks.push(Number((start + step).toPrecision(12)));
  return ticks;
}

export function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return undefined;
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(query.matches);
    const onChange = (event) => setReduced(event.matches);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  return reduced;
}
