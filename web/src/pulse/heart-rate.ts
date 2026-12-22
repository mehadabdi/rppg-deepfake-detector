import { bandpass } from "./butter";
import { pos, type RGB } from "./pos";
import { PULSE_BAND, peakHz, periodogram, snrDb, type Spectrum } from "./spectrum";

export interface HeartRate {
  bpm: number;
  snrDb: number;
  /** band-passed signal */
  pulse: Float64Array;
  spectrum: Spectrum;
}

/** Spectrum peak of a band-passed signal. */
export function rate(pulse: Float64Array, fps: number): HeartRate {
  const spectrum = periodogram(pulse, fps);
  return { bpm: 60 * peakHz(spectrum), snrDb: snrDb(spectrum), pulse, spectrum };
}

/** POS -> band-pass -> spectrum peak, as in rppg.part2. */
export function heartRate(rgb: readonly RGB[], fps: number): HeartRate {
  return rate(bandpass(pos(rgb, fps), fps, ...PULSE_BAND), fps);
}
