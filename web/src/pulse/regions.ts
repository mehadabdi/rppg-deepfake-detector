import { clamp, roundHalfEven } from "./math";

/** (x0, y0, x1, y1), in whole pixels, x1 and y1 exclusive. */
export type Rect = readonly [number, number, number, number];
export type Point = readonly [number, number];

/** YuNet's five landmarks: two eyes, nose tip, two mouth corners. */
export type Landmarks = readonly [Point, Point, Point, Point, Point];

export const REGIONS = [
  "forehead",
  "left_cheek",
  "right_cheek",
  "upper_lip",
  "left_mouth",
  "right_mouth",
  "chin",
] as const;
export type Region = (typeof REGIONS)[number];

const sub = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1]];
const add = (a: Point, b: Point): Point => [a[0] + b[0], a[1] + b[1]];
const mul = (a: Point, k: number): Point => [a[0] * k, a[1] * k];
const dot = (a: Point, b: Point) => a[0] * b[0] + a[1] * b[1];
const norm = (a: Point) => Math.hypot(a[0], a[1]);

/**
 * The seven skin regions of rppg.landmarks.region_rects. Every size scales with
 * the distance between the eyes, so the regions stay on the same patch of skin
 * as the face moves closer or further away.
 */
export function regionRects(points: Landmarks, width: number, height: number): Record<Region, Rect> {
  const eyes = [points[0], points[1]].sort((p, q) => p[0] - q[0]);
  const mouth = [points[3], points[4]].sort((p, q) => p[0] - q[0]);
  const nose = points[2];
  const eyeMid = mul(add(eyes[0], eyes[1]), 0.5);
  const mouthMid = mul(add(mouth[0], mouth[1]), 0.5);
  const d = norm(sub(eyes[1], eyes[0])) + 1e-6;
  const down = mul(sub(mouthMid, eyeMid), 1 / (norm(sub(mouthMid, eyeMid)) + 1e-6));
  const right = mul(sub(eyes[1], eyes[0]), 1 / d);

  const box = (center: Point, w: number, h: number) =>
    [center[0] - w / 2, center[1] - h / 2, center[0] + w / 2, center[1] + h / 2] as const;
  const lipGap = Math.max(dot(sub(mouthMid, nose), down), 0.15 * d);

  const raw: Record<Region, readonly [number, number, number, number]> = {
    forehead: box(sub(eyeMid, mul(down, 0.62 * d)), 1.2 * d, 0.42 * d),
    left_cheek: box(sub(add(eyes[0], mul(down, 0.5 * d)), mul(right, 0.06 * d)), 0.45 * d, 0.34 * d),
    right_cheek: box(add(add(eyes[1], mul(down, 0.5 * d)), mul(right, 0.06 * d)), 0.45 * d, 0.34 * d),
    upper_lip: box(add(nose, mul(down, 0.62 * lipGap)), 0.6 * d, 0.32 * lipGap),
    left_mouth: box(add(sub(mouth[0], mul(right, 0.3 * d)), mul(down, 0.05 * d)), 0.32 * d, 0.5 * d),
    right_mouth: box(add(add(mouth[1], mul(right, 0.3 * d)), mul(down, 0.05 * d)), 0.32 * d, 0.5 * d),
    chin: box(add(mouthMid, mul(down, 0.48 * d)), 0.7 * d, 0.28 * d),
  };

  const out = {} as Record<Region, Rect>;
  for (const name of REGIONS) {
    const [x0, y0, x1, y1] = raw[name];
    out[name] = [
      Math.trunc(clamp(x0, 0, width - 1)),
      Math.trunc(clamp(y0, 0, height - 1)),
      Math.trunc(clamp(x1, 1, width)),
      Math.trunc(clamp(y1, 1, height)),
    ];
  }
  return out;
}

/** Square patches in the top corners, 10% of the frame height, inset by 5% (rppg.clips.background_rects). */
export function wallRects(width: number, height: number): [Rect, Rect] {
  const side = roundHalfEven(0.1 * height);
  const inset = roundHalfEven(0.05 * height);
  return [
    [inset, inset, inset + side, inset + side],
    [width - inset - side, inset, width - inset, inset + side],
  ];
}

/** Whether an (x, y, w, h) face box, grown by 20%, touches a rectangle (rppg.clips.overlaps). */
export function touches(box: readonly [number, number, number, number], rect: Rect, margin = 0.2): boolean {
  const [x, y, w, h] = box;
  const x0 = x - (margin * w) / 2;
  const y0 = y - (margin * h) / 2;
  const x1 = x + w * (1 + margin / 2);
  const y1 = y + h * (1 + margin / 2);
  return x0 < rect[2] && rect[0] < x1 && y0 < rect[3] && rect[1] < y1;
}
