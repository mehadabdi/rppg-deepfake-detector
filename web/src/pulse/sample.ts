import type { RGB } from "./pos";
import { REGIONS, type Rect, type Region } from "./regions";
import { paddedSize } from "./yunet";

/**
 * Pixels the way a canvas hands them out: RGBA, row by row. They may be a crop
 * of a bigger frame, in which case `left` and `top` say where the crop starts.
 */
export interface Pixels {
  data: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
  left?: number;
  top?: number;
}

interface Sum {
  r: number;
  g: number;
  b: number;
  count: number;
}

function sumRect(px: Pixels, [x0, y0, x1, y1]: Rect, into: Sum): void {
  const { data, width, left = 0, top = 0 } = px;
  for (let y = y0; y < y1; y++) {
    let i = ((y - top) * width + (x0 - left)) * 4;
    for (let x = x0; x < x1; x++, i += 4) {
      into.r += data[i];
      into.g += data[i + 1];
      into.b += data[i + 2];
    }
  }
  into.count += Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
}

function meanOf(sum: Sum): RGB | null {
  return sum.count > 0 ? [sum.r / sum.count, sum.g / sum.count, sum.b / sum.count] : null;
}

/**
 * The face trace for one frame: all seven skin regions pooled, each weighted by
 * its pixel count, as rppg.clips does for its "face" trace.
 */
export function faceColor(px: Pixels, rects: Record<Region, Rect>): RGB | null {
  const sum: Sum = { r: 0, g: 0, b: 0, count: 0 };
  for (const name of REGIONS) sumRect(px, rects[name], sum);
  return meanOf(sum);
}

/** Mean color of the given wall patches pooled together, or null if there are none. */
export function wallColor(px: Pixels, patches: readonly Rect[]): RGB | null {
  const sum: Sum = { r: 0, g: 0, b: 0, count: 0 };
  for (const rect of patches) sumRect(px, rect, sum);
  return meanOf(sum);
}

/**
 * The detector's input: the frame as planar float BGR (OpenCV's blobFromImage
 * of a BGR image, no scaling), padded with black to multiples of 32.
 */
export function detectorInput(px: Pixels): { tensor: Float32Array; width: number; height: number } {
  const [width, height] = paddedSize(px.width, px.height);
  const plane = width * height;
  const tensor = new Float32Array(3 * plane);
  const { data } = px;
  for (let y = 0; y < px.height; y++) {
    for (let x = 0; x < px.width; x++) {
      const src = (y * px.width + x) * 4;
      const dst = y * width + x;
      tensor[dst] = data[src + 2];
      tensor[plane + dst] = data[src + 1];
      tensor[2 * plane + dst] = data[src];
    }
  }
  return { tensor, width, height };
}
