// A reading only counts as clear when all four checks pass. Anything less is a best guess.

/** Pure noise passes this in under 1% of simulated 30 s runs. */
export const MIN_SNR_DB = 0;
/** Max spread of readings over the last 10 s. */
export const MAX_DRIFT_BPM = 5;
/** Wall at the same rate means flickering light. */
export const LIGHT_TOLERANCE_BPM = 5;
/** Same 10% missing-face limit as the research code. */
export const MIN_FACE_SHARE = 0.9;

export type Reason = "face" | "light" | "noise" | "unsteady";

export type Verdict = { clear: true; bpm: number } | { clear: false; reason: Reason; bpm: number };

export interface Evidence {
  bpm: number;
  snrDb: number;
  /** last 10 s */
  recentBpm: number[];
  /** null if the face covered both corners */
  wall: { bpm: number; snrDb: number } | null;
  faceShare: number;
}

export function judge(e: Evidence): Verdict {
  const { bpm, wall } = e;
  if (e.faceShare < MIN_FACE_SHARE) return { clear: false, reason: "face", bpm };
  // a still wall peaks at a random rate, so it only counts with a clear peak of its own
  const flicker = wall !== null && wall.snrDb >= MIN_SNR_DB && Math.abs(wall.bpm - bpm) <= LIGHT_TOLERANCE_BPM;
  if (flicker) return { clear: false, reason: "light", bpm };
  if (e.snrDb < MIN_SNR_DB) return { clear: false, reason: "noise", bpm };
  if (e.recentBpm.some((b) => Math.abs(b - bpm) > MAX_DRIFT_BPM)) return { clear: false, reason: "unsteady", bpm };
  return { clear: true, bpm };
}
