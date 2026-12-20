import type { Sample } from "./camera";
import { bandpass } from "./butter";
import { heartRate, type HeartRate } from "./heart-rate";
import { pos, type RGB } from "./pos";
import { frameRate, resample } from "./resample";
import { PULSE_BAND } from "./spectrum";

/** A corner the face touched in more frames than this is left out, as in the research code. */
const OVERLAP_LIMIT = 0.1;

export interface Reading {
  face: HeartRate;
  /** The wall corners' rate, or null when the face covered both. */
  wallBpm: number | null;
  /** Share of frames where the detector saw the face. */
  faceShare: number;
  fps: number;
  seconds: number;
}

function even(samples: Sample[], pick: (s: Sample) => RGB): { rgb: RGB[]; fps: number } {
  const times = samples.map((s) => s.t);
  const fps = frameRate(times);
  const count = Math.floor((times[times.length - 1] - times[0]) * fps) + 1;
  return { rgb: resample(times, samples.map(pick), times[0], fps, count), fps };
}

/** Heart rate of the face, and of the wall as a check on the light, over a run of samples. */
export function read(samples: Sample[]): Reading | null {
  if (samples.length < 2) return null;
  const seconds = samples[samples.length - 1].t - samples[0].t;
  const { rgb, fps } = even(samples, (s) => s.face);
  if (rgb.length < 3 * fps) return null;

  const face = heartRate(rgb, fps);
  const clear = [0, 1].filter((c) => samples.filter((s) => s.covered[c]).length / samples.length <= OVERLAP_LIMIT);
  let wallBpm: number | null = null;
  if (clear.length) {
    const wall = even(samples, (s) => {
      const picked = clear.map((c) => s.walls[c]);
      return [0, 1, 2].map((k) => picked.reduce((sum, p) => sum + p[k], 0) / picked.length) as unknown as RGB;
    });
    wallBpm = heartRate(wall.rgb, wall.fps).bpm;
  }
  const faceShare = samples.filter((s) => s.found).length / samples.length;
  return { face, wallBpm, faceShare, fps, seconds };
}

/** The band-passed pulse over a run of samples, on an even grid, for drawing and for beats. */
export function wave(samples: Sample[]): { values: Float64Array; fps: number; end: number } | null {
  if (samples.length < 2) return null;
  const { rgb, fps } = even(samples, (s) => s.face);
  if (rgb.length < 3 * fps) return null;
  return { values: bandpass(pos(rgb, fps), fps, ...PULSE_BAND), fps, end: samples[0].t + (rgb.length - 1) / fps };
}
