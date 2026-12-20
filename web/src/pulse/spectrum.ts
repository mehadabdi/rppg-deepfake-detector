import { fft } from "./fft";

/** Where a resting or lightly active heart rate can be: 0.7-3 Hz, 42-180 BPM. */
export const PULSE_BAND: readonly [number, number] = [0.7, 3.0];

/** Spectra are zero-padded to at least this many points for a smooth peak. */
const MIN_POINTS = 4096;

export interface Spectrum {
  freqs: Float64Array;
  power: Float64Array;
}

/**
 * Hann-window periodogram with density scaling, matching
 * scipy.signal.periodogram(x, fs, window="hann", nfft=4096, detrend=False),
 * which is what the research code calls.
 */
export function periodogram(x: ArrayLike<number>, fps: number): Spectrum {
  const n = x.length;
  let size = MIN_POINTS;
  while (size < n) size <<= 1;

  const re = new Float64Array(size);
  const im = new Float64Array(size);
  let windowEnergy = 0;
  for (let i = 0; i < n; i++) {
    // The periodic Hann window, as scipy uses for spectral estimates.
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
    re[i] = x[i] * w;
    windowEnergy += w * w;
  }
  fft(re, im);

  const bins = size / 2 + 1;
  const freqs = new Float64Array(bins);
  const power = new Float64Array(bins);
  const binWidth = 1 / (size * (1 / fps)); // written the way numpy.fft.rfftfreq computes it
  const scale = 1 / (fps * windowEnergy);
  for (let k = 0; k < bins; k++) {
    freqs[k] = k * binWidth;
    const p = (re[k] * re[k] + im[k] * im[k]) * scale;
    power[k] = k === 0 || k === bins - 1 ? p : 2 * p;
  }
  return { freqs, power };
}

function inBand(f: number, band: readonly [number, number]): boolean {
  return f >= band[0] && f <= band[1];
}

/** Frequency of the highest point inside the band. */
export function peakHz({ freqs, power }: Spectrum, band = PULSE_BAND): number {
  let best = -1;
  for (let k = 0; k < freqs.length; k++) {
    if (inBand(freqs[k], band) && (best < 0 || power[k] > power[best])) best = k;
  }
  return freqs[best];
}

/**
 * SNR from de Haan & Jeanne (2013): power within 0.1 Hz of the peak and 0.2 Hz
 * of its first harmonic, against the rest of the band, in dB.
 */
export function snrDb(spectrum: Spectrum, band = PULSE_BAND): number {
  const { freqs, power } = spectrum;
  const top = peakHz(spectrum, band);
  let near = 0;
  let rest = 0;
  for (let k = 0; k < freqs.length; k++) {
    const f = freqs[k];
    if (!inBand(f, band)) continue;
    if (Math.abs(f - top) <= 0.1 || Math.abs(f - 2 * top) <= 0.2) near += power[k];
    else rest += power[k];
  }
  return 10 * Math.log10(near / (rest + 1e-30));
}
