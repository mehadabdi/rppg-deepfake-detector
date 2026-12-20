/**
 * Butterworth band-pass design and zero-phase filtering, ported from
 * scipy.signal (butter, lfilter_zi, filtfilt) so the browser filters a trace
 * exactly the way the research code does.
 */

interface Complex {
  re: number;
  im: number;
}

const complex = (re: number, im = 0): Complex => ({ re, im });
const plus = (a: Complex, b: Complex) => complex(a.re + b.re, a.im + b.im);
const minus = (a: Complex, b: Complex) => complex(a.re - b.re, a.im - b.im);
const times = (a: Complex, b: Complex) => complex(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const scaled = (a: Complex, k: number) => complex(a.re * k, a.im * k);

function divided(a: Complex, b: Complex): Complex {
  const d = b.re * b.re + b.im * b.im;
  return complex((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}

/** Principal square root. Either branch works below, since both roots get used. */
function root(a: Complex): Complex {
  const r = Math.hypot(a.re, a.im);
  const re = Math.sqrt(Math.max(0, (r + a.re) / 2));
  const im = Math.sqrt(Math.max(0, (r - a.re) / 2));
  return complex(re, a.im < 0 ? -im : im);
}

/** Coefficients of the monic polynomial with these roots (numpy.poly), real part only. */
function polynomial(roots: Complex[]): number[] {
  let coeffs: Complex[] = [complex(1)];
  for (const r of roots) {
    const next = coeffs.map((c) => c);
    next.push(complex(0));
    for (let i = 1; i < next.length; i++) next[i] = minus(next[i], times(r, coeffs[i - 1]));
    coeffs = next;
  }
  return coeffs.map((c) => c.re);
}

export interface Filter {
  b: number[];
  a: number[];
}

/**
 * Digital Butterworth band-pass of the given order between `low` and `high` Hz,
 * the same coefficients as scipy.signal.butter(order, [low, high] / nyquist, "band").
 */
export function butterBandpass(order: number, low: number, high: number, fps: number): Filter {
  const nyquist = fps / 2;
  const fs = 2; // scipy designs in normalised frequency, with fs = 2
  const warped = [low / nyquist, Math.min(high / nyquist, 0.99)].map((w) => 2 * fs * Math.tan((Math.PI * w) / fs));
  const bandwidth = warped[1] - warped[0];
  const center = Math.sqrt(warped[0] * warped[1]);

  // Analog prototype: poles on the left half of the unit circle, no zeros.
  const prototype: Complex[] = [];
  for (let m = -order + 1; m < order; m += 2) {
    const angle = (Math.PI * m) / (2 * order);
    prototype.push(complex(-Math.cos(angle), -Math.sin(angle)));
  }

  // Low-pass to band-pass: each pole splits in two, and `order` zeros land at s = 0.
  const poles: Complex[] = [];
  const lowpass = prototype.map((p) => scaled(p, bandwidth / 2));
  for (const p of lowpass) poles.push(plus(p, root(minus(times(p, p), complex(center * center)))));
  for (const p of lowpass) poles.push(minus(p, root(minus(times(p, p), complex(center * center)))));
  const zeros: Complex[] = Array.from({ length: order }, () => complex(0));
  let gain = bandwidth ** order;

  // Bilinear transform to the z-plane.
  const fs2 = complex(2 * fs);
  const zPoles = poles.map((p) => divided(plus(fs2, p), minus(fs2, p)));
  const zZeros = [
    ...zeros.map((z) => divided(plus(fs2, z), minus(fs2, z))),
    ...Array.from({ length: poles.length - zeros.length }, () => complex(-1)),
  ];
  let numerator = complex(1);
  for (const z of zeros) numerator = times(numerator, minus(fs2, z));
  let denominator = complex(1);
  for (const p of poles) denominator = times(denominator, minus(fs2, p));
  gain *= divided(numerator, denominator).re;

  return { b: polynomial(zZeros).map((c) => c * gain), a: polynomial(zPoles) };
}

/** Direct form II transposed, with an initial state (scipy.signal.lfilter). */
function lfilter({ b, a }: Filter, x: ArrayLike<number>, state: number[]): Float64Array {
  const order = a.length - 1;
  const z = state.slice();
  const y = new Float64Array(x.length);
  for (let n = 0; n < x.length; n++) {
    const xn = x[n];
    const yn = b[0] * xn + z[0];
    for (let i = 1; i < order; i++) z[i - 1] = b[i] * xn + z[i] - a[i] * yn;
    z[order - 1] = b[order] * xn - a[order] * yn;
    y[n] = yn;
  }
  return y;
}

/** Solve A x = y by Gaussian elimination with partial pivoting (A is tiny here). */
function solve(A: number[][], y: number[]): number[] {
  const n = y.length;
  const m = A.map((row, i) => [...row, y[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
    [m[col], m[pivot]] = [m[pivot], m[col]];
    for (let r = col + 1; r < n; r++) {
      const f = m[r][col] / m[col][col];
      for (let c = col; c <= n; c++) m[r][c] -= f * m[col][c];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = m[r][n];
    for (let c = r + 1; c < n; c++) s -= m[r][c] * x[c];
    x[r] = s / m[r][r];
  }
  return x;
}

/** The state that makes the filter's step response start in steady state (scipy.signal.lfilter_zi). */
function steadyState({ b, a }: Filter): number[] {
  const n = a.length - 1;
  // I - companion(a).T, written out: a's tail runs down the first column, -1 sits above the diagonal.
  const A = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0) + (j === 0 ? a[i + 1] : 0) - (j === i + 1 ? 1 : 0)),
  );
  return solve(A, b.slice(1).map((bi, i) => bi - a[i + 1] * b[0]));
}

/**
 * Zero-phase filtering: forward, then backward, after extending both ends by an
 * odd reflection of 3 x (filter length) samples (scipy.signal.filtfilt defaults).
 */
export function filtfilt(filter: Filter, x: ArrayLike<number>): Float64Array {
  const n = x.length;
  const edge = 3 * Math.max(filter.a.length, filter.b.length);
  if (n <= edge) throw new RangeError(`need more than ${edge} samples to filter, got ${n}`);

  const ext = new Float64Array(n + 2 * edge);
  for (let i = 0; i < edge; i++) {
    ext[i] = 2 * x[0] - x[edge - i];
    ext[edge + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  }
  for (let i = 0; i < n; i++) ext[edge + i] = x[i];

  const zi = steadyState(filter);
  const forward = lfilter(filter, ext, zi.map((z) => z * ext[0]));
  forward.reverse();
  const backward = lfilter(filter, forward, zi.map((z) => z * forward[0]));
  backward.reverse();
  return backward.slice(edge, edge + n);
}

const designs = new Map<string, Filter>();

/** The research code's band-pass: order 3, zero phase. Designs are cached per frame rate. */
export function bandpass(x: ArrayLike<number>, fps: number, low: number, high: number): Float64Array {
  const key = `${fps}:${low}:${high}`;
  let filter = designs.get(key);
  if (!filter) designs.set(key, (filter = butterBandpass(3, low, high, fps)));
  return filtfilt(filter, x);
}
