import { bandpass } from "./butter";
import { clamp, mean } from "./math";
import type { RGB } from "./pos";
import { PULSE_BAND } from "./spectrum";

/** Band-passed brightness, relative to its mean. */
function relative(rgb: readonly RGB[], fps: number): Float64Array {
  const sums = rgb.map(([r, g, b]) => r + g + b);
  const level = mean(sums) + 1e-9;
  return bandpass(sums.map((v) => v / level - 1), fps, ...PULSE_BAND);
}

/**
 * Skin brightness with the wall's share taken out, since room light and auto exposure move both.
 * On some webcams the pulse only shows up here, and POS cancels it by design.
 */
export function brightness(face: readonly RGB[], wall: readonly RGB[], fps: number): Float64Array {
  const skin = relative(face, fps);
  const room = relative(wall, fps);
  let shared = 0;
  let total = 0;
  for (let i = 0; i < skin.length; i++) {
    shared += skin[i] * room[i];
    total += room[i] * room[i];
  }
  const share = total > 0 ? clamp(shared / total, 0, 1.5) : 0;
  return skin.map((v, i) => v - share * room[i]);
}
