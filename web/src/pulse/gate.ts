/**
 * When to say "found it". An enhanced view of a single rhythm will make any
 * face pulse at that rate, noise included, so the site only claims a heartbeat
 * when all four of these hold over the 30 seconds.
 */

/** A clear peak: its power (with its harmonic) at least matches the rest of the band.
 *  Noise alone got there in under 1% of simulated 30 s recordings. */
export const MIN_SNR_DB = 0;
/** The estimate has settled: every reading over the last 10 s within this of the final one. */
export const MAX_DRIFT_BPM = 5;
/** The wall must not beat at the same rate (the WHOOP check's rule: a flickering light or screen). */
export const LIGHT_TOLERANCE_BPM = 5;
/** The face has to be found in nearly every frame (the research code allows 10% missing). */
export const MIN_FACE_SHARE = 0.9;

export type Verdict =
  | { clear: true; bpm: number }
  | { clear: false; reason: "face" | "light" | "noise" | "unsteady"; bpm: number };

export interface Evidence {
  bpm: number;
  snrDb: number;
  /** Readings from the last 10 seconds of the measurement. */
  recentBpm: number[];
  /** The wall corners' rate, when at least one corner stayed clear of the face. */
  wallBpm: number | null;
  faceShare: number;
}

export function judge(e: Evidence): Verdict {
  const { bpm } = e;
  if (e.faceShare < MIN_FACE_SHARE) return { clear: false, reason: "face", bpm };
  if (e.wallBpm !== null && Math.abs(e.wallBpm - bpm) <= LIGHT_TOLERANCE_BPM) return { clear: false, reason: "light", bpm };
  if (e.snrDb < MIN_SNR_DB) return { clear: false, reason: "noise", bpm };
  if (e.recentBpm.some((b) => Math.abs(b - bpm) > MAX_DRIFT_BPM)) return { clear: false, reason: "unsteady", bpm };
  return { clear: true, bpm };
}
