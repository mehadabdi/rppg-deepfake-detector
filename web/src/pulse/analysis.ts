import { brightness } from "./brightness";
import { bandpass } from "./butter";
import type { Sample } from "./camera";
import { heartRate, rate, type HeartRate } from "./heart-rate";
import { pos, type RGB } from "./pos";
import { frameRate, resample } from "./resample";
import { PULSE_BAND } from "./spectrum";

/** Skip corners the face covers in >10% of frames (as in the research code). */
const OVERLAP_LIMIT = 0.1;
/** Brightness also follows movement, so it has to be much clearer than color. */
const BRIGHTNESS_MIN_SNR_DB = 1;
const BRIGHTNESS_MARGIN_DB = 3;
/** Cut from both ends of a stretch, while the tracker catches up. */
const TRIM_SECONDS = 1;

/** Where the pulse showed up. */
export type Mode = "color" | "brightness";

export interface Reading {
  face: HeartRate;
  mode: Mode;
  /** null when the face covered both corners */
  wall: HeartRate | null;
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

/** Mean color of the corners the face stayed out of. */
function wallTrace(samples: Sample[]): RGB[] | null {
  const clear = [0, 1].filter((c) => samples.filter((s) => s.covered[c]).length / samples.length <= OVERLAP_LIMIT);
  if (!clear.length) return null;
  const average = (s: Sample) => [0, 1, 2].map((k) => clear.reduce((sum, c) => sum + s.walls[c][k], 0) / clear.length);
  return even(samples, (s) => average(s) as unknown as RGB).rgb;
}

/** Face heart rate, plus wall rate as a lighting check. */
export function read(samples: Sample[]): Reading | null {
  if (samples.length < 2) return null;
  const seconds = samples[samples.length - 1].t - samples[0].t;
  const { rgb, fps } = even(samples, (s) => s.face);
  if (rgb.length < 3 * fps) return null;

  let face = heartRate(rgb, fps);
  let mode: Mode = "color";
  const corners = wallTrace(samples);
  if (corners) {
    const bright = rate(brightness(rgb, corners, fps), fps);
    if (bright.snrDb >= BRIGHTNESS_MIN_SNR_DB && bright.snrDb >= face.snrDb + BRIGHTNESS_MARGIN_DB) {
      face = bright;
      mode = "brightness";
    }
  }
  const wall = corners && heartRate(corners, fps);
  const faceShare = samples.filter((s) => s.found).length / samples.length;
  return { face, mode, wall, faceShare, fps, seconds };
}

/** Longest stretch with the face in view. */
export function inView(samples: Sample[]): Sample[] {
  let best = [0, 0];
  let from = 0;
  samples.forEach((s, i) => {
    if (!s.found) from = i + 1;
    else if (i + 1 - from > best[1] - best[0]) best = [from, i + 1];
  });
  const stretch = samples.slice(best[0], best[1]);
  if (!stretch.length) return [];
  const [first, last] = [stretch[0].t + TRIM_SECONDS, stretch[stretch.length - 1].t - TRIM_SECONDS];
  return stretch.filter((s) => s.t >= first && s.t <= last);
}

/** Band-passed pulse on an even grid. */
export function wave(samples: Sample[], mode: Mode = "color"): { values: Float64Array; fps: number; end: number } | null {
  if (samples.length < 2) return null;
  const { rgb, fps } = even(samples, (s) => s.face);
  if (rgb.length < 3 * fps) return null;
  const corners = mode === "brightness" ? wallTrace(samples) : null;
  const values = corners ? brightness(rgb, corners, fps) : bandpass(pos(rgb, fps), fps, ...PULSE_BAND);
  return { values, fps, end: samples[0].t + (rgb.length - 1) / fps };
}
