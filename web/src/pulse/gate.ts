// A reading only counts as clear when all four checks pass.

/** Pure noise passes this in under 1% of simulated 30 s runs. */
export const MIN_SNR_DB = 0;
/** Max spread of readings over the last 10 s. */
export const MAX_DRIFT_BPM = 5;
/** Wall at the same rate means flickering light. */
export const LIGHT_TOLERANCE_BPM = 5;
/** Same 10% missing-face limit as the research code. */
export const MIN_FACE_SHARE = 0.9;

/** Looser limits for a faint beat (amplify only). */
export const FAINT_SNR_DB = -3;
export const FAINT_DRIFT_BPM = 10;

export type Verdict =
  | { clear: true; bpm: number }
  | { clear: false; reason: "face" | "light" | "noise" | "unsteady"; bpm: number };

export interface Evidence {
  bpm: number;
  snrDb: number;
  /** last 10 s */
  recentBpm: number[];
  /** null if the face covered both corners */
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

/** Weak but usable beat. Face and light checks still apply. */
export function faint(e: Evidence): boolean {
  if (e.faceShare < MIN_FACE_SHARE) return false;
  if (e.wallBpm !== null && Math.abs(e.wallBpm - e.bpm) <= LIGHT_TOLERANCE_BPM) return false;
  if (e.snrDb < FAINT_SNR_DB) return false;
  return e.recentBpm.every((b) => Math.abs(b - e.bpm) <= FAINT_DRIFT_BPM);
}
