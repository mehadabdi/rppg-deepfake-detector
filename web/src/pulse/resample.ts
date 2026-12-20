import type { RGB } from "./pos";

/**
 * Put samples taken at uneven times onto an even grid by linear interpolation.
 * Webcam frames arrive a few milliseconds early or late, and the spectrum
 * assumes they don't.
 */
export function resample(times: ArrayLike<number>, values: readonly RGB[], start: number, fps: number, count: number): RGB[] {
  const out: RGB[] = [];
  let j = 0;
  for (let k = 0; k < count; k++) {
    const t = start + k / fps;
    while (j < times.length - 2 && times[j + 1] < t) j++;
    const t0 = times[j];
    const t1 = times[j + 1];
    const w = t1 > t0 ? Math.min(1, Math.max(0, (t - t0) / (t1 - t0))) : 0;
    const a = values[j];
    const b = values[j + 1];
    out.push([a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w]);
  }
  return out;
}

/** The camera's rate from the median gap between frames, rounded to a whole number. */
export function frameRate(times: ArrayLike<number>): number {
  const gaps: number[] = [];
  for (let i = Math.max(1, times.length - 300); i < times.length; i++) gaps.push(times[i] - times[i - 1]);
  gaps.sort((a, b) => a - b);
  const median = gaps[gaps.length >> 1];
  return median > 0 ? Math.round(1 / median) : 30;
}
