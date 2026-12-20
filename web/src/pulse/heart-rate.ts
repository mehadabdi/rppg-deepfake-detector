import { bandpass } from "./butter";
import { pos, type RGB } from "./pos";
import { PULSE_BAND, peakHz, periodogram, snrDb, type Spectrum } from "./spectrum";

export interface HeartRate {
  bpm: number;
  snrDb: number;
  /** The band-passed POS signal, for drawing. */
  pulse: Float64Array;
  spectrum: Spectrum;
}

/**
 * The research pipeline's heart rate: POS, band-passed to 0.7-3 Hz, then the
 * highest peak of its spectrum (rppg.part2.pulse, spectrum, peak_hz, snr_db).
 */
export function heartRate(rgb: readonly RGB[], fps: number): HeartRate {
  const pulse = bandpass(pos(rgb, fps), fps, ...PULSE_BAND);
  const spectrum = periodogram(pulse, fps);
  return { bpm: 60 * peakHz(spectrum), snrDb: snrDb(spectrum), pulse, spectrum };
}
