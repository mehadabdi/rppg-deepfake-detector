import { mean, roundHalfEven, std } from "./math";

export type RGB = readonly [number, number, number];

const EPS = 1e-9;

/** Window length, kept even. */
function windowLength(fps: number, seconds = 1.6): number {
  const n = roundHalfEven(seconds * fps);
  return n + (n % 2);
}

/** POS (Wang et al., 2017), same as rppg.methods.pos. 1.6 s windows, overlap-added. */
export function pos(rgb: readonly RGB[], fps: number): Float64Array {
  const n = rgb.length;
  const l = windowLength(fps);
  if (n < l) throw new RangeError(`need at least ${l} frames, got ${n}`);

  const out = new Float64Array(n);
  const s0 = new Float64Array(l);
  const s1 = new Float64Array(l);
  const h = new Float64Array(l);
  for (let t = 0; t + l <= n; t++) {
    let r = 0, g = 0, b = 0;
    for (let i = t; i < t + l; i++) {
      r += rgb[i][0];
      g += rgb[i][1];
      b += rgb[i][2];
    }
    r = r / l + EPS;
    g = g / l + EPS;
    b = b / l + EPS;
    for (let i = 0; i < l; i++) {
      const [cr, cg, cb] = rgb[t + i];
      s0[i] = cg / g - cb / b;
      s1[i] = -2 * (cr / r) + cg / g + cb / b;
    }
    const alpha = std(s0) / (std(s1) + EPS);
    for (let i = 0; i < l; i++) h[i] = s0[i] + alpha * s1[i];
    const m = mean(h);
    for (let i = 0; i < l; i++) out[t + i] += h[i] - m;
  }
  return out;
}
