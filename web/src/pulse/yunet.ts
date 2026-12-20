import type { Landmarks } from "./regions";

/** One face: box as (x, y, w, h), the five landmarks, and the detector's confidence. */
export interface Face {
  box: [number, number, number, number];
  landmarks: Landmarks;
  score: number;
}

export const STRIDES = [8, 16, 32] as const;
export const SCORE_THRESHOLD = 0.6;
export const NMS_THRESHOLD = 0.3;
export const TOP_K = 50;

/** YuNet wants both sides to be multiples of 32; the image sits top-left on black. */
export function paddedSize(width: number, height: number): [number, number] {
  return [Math.ceil(width / 32) * 32, Math.ceil(height / 32) * 32];
}

/** The model's twelve outputs, by name (cls_8, obj_8, bbox_8, kps_8, ...). */
export type Outputs = Record<string, ArrayLike<number>>;

/**
 * Turn YuNet's raw outputs into faces, the way OpenCV's FaceDetectorYN does:
 * every cell of every stride predicts one face, scored by sqrt(class x object),
 * then overlapping boxes are thinned out.
 */
export function decode(outputs: Outputs, paddedWidth: number, paddedHeight: number): Face[] {
  const faces: Face[] = [];
  for (const stride of STRIDES) {
    const cols = paddedWidth / stride;
    const rows = paddedHeight / stride;
    const cls = outputs[`cls_${stride}`];
    const obj = outputs[`obj_${stride}`];
    const bbox = outputs[`bbox_${stride}`];
    const kps = outputs[`kps_${stride}`];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
        if (score < SCORE_THRESHOLD) continue;
        const cx = (c + bbox[i * 4]) * stride;
        const cy = (r + bbox[i * 4 + 1]) * stride;
        const w = Math.exp(bbox[i * 4 + 2]) * stride;
        const h = Math.exp(bbox[i * 4 + 3]) * stride;
        const point = (n: number) => [(kps[i * 10 + 2 * n] + c) * stride, (kps[i * 10 + 2 * n + 1] + r) * stride] as const;
        faces.push({
          box: [cx - w / 2, cy - h / 2, w, h],
          landmarks: [point(0), point(1), point(2), point(3), point(4)],
          score,
        });
      }
    }
  }
  return faces.length > 1 ? suppress(faces) : faces;
}

/** Overlap of two boxes cut to whole pixels, as cv::Rect2i does in OpenCV's NMS. */
function overlap(a: Face["box"], b: Face["box"]): number {
  const [ax, ay, aw, ah] = a.map(Math.trunc);
  const [bx, by, bw, bh] = b.map(Math.trunc);
  const w = Math.min(ax + aw, bx + bw) - Math.max(ax, bx);
  const h = Math.min(ay + ah, by + bh) - Math.max(ay, by);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / (aw * ah + bw * bh - inter);
}

/** Greedy non-maximum suppression (cv::dnn::NMSBoxes): keep the best, drop what overlaps it. */
function suppress(faces: Face[]): Face[] {
  const order = faces
    .map((face, i) => ({ face, i }))
    .sort((p, q) => q.face.score - p.face.score || p.i - q.i)
    .slice(0, TOP_K);
  const kept: Face[] = [];
  for (const { face } of order) {
    if (kept.every((k) => overlap(k.box, face.box) <= NMS_THRESHOLD)) kept.push(face);
  }
  return kept;
}
