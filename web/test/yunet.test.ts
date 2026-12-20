import { describe, expect, it } from "vitest";
import { FaceTracker } from "../src/pulse/tracker";
import { decode, paddedSize, type Face, type Outputs } from "../src/pulse/yunet";

/** Empty outputs for a padded image, with a way to plant one confident cell. */
function outputs(width: number, height: number) {
  const out: Record<string, Float32Array> = {};
  for (const s of [8, 16, 32]) {
    const cells = (width / s) * (height / s);
    out[`cls_${s}`] = new Float32Array(cells);
    out[`obj_${s}`] = new Float32Array(cells);
    out[`bbox_${s}`] = new Float32Array(cells * 4);
    out[`kps_${s}`] = new Float32Array(cells * 10);
  }
  const plant = (s: number, row: number, col: number, score: number, logSize = Math.log(4)) => {
    const i = row * (width / s) + col;
    out[`cls_${s}`][i] = score;
    out[`obj_${s}`][i] = score;
    out[`bbox_${s}`].set([0.5, 0.5, logSize, logSize], i * 4);
    out[`kps_${s}`].set([0.2, 0.3, 0.8, 0.3, 0.5, 0.5, 0.3, 0.8, 0.7, 0.8], i * 10);
  };
  return { out: out as Outputs, plant };
}

describe("paddedSize", () => {
  it("rounds both sides up to multiples of 32", () => {
    expect(paddedSize(480, 360)).toEqual([480, 384]);
    expect(paddedSize(481, 1)).toEqual([512, 32]);
  });
});

describe("decode", () => {
  it("places a box and landmarks from a cell's offsets", () => {
    const { out, plant } = outputs(64, 64);
    plant(16, 1, 2, 0.9);
    const [face] = decode(out, 64, 64);
    // centre (2 + 0.5, 1 + 0.5) * 16, size e^ln4 * 16 = 64
    expect(face.box.map((v) => +v.toFixed(4))).toEqual([8, -8, 64, 64]);
    expect(face.landmarks[0].map((v) => +v.toFixed(4))).toEqual([35.2, 20.8]);
    expect(face.score).toBeCloseTo(0.9, 6);
  });

  it("drops cells under the score threshold", () => {
    const { out, plant } = outputs(64, 64);
    plant(8, 3, 3, 0.55);
    expect(decode(out, 64, 64)).toHaveLength(0);
  });

  it("keeps the most confident of two overlapping faces, and both of two apart", () => {
    const { out, plant } = outputs(128, 128);
    plant(16, 2, 2, 0.8);
    plant(16, 2, 3, 0.95);
    plant(16, 6, 6, 0.7, Math.log(1.5));
    const faces = decode(out, 128, 128);
    expect(faces.map((f) => +f.score.toFixed(2))).toEqual([0.95, 0.7]);
  });
});

describe("FaceTracker", () => {
  const face = (x: number, score = 0.9, shift = 0): Face => ({
    box: [x, 100, 100, 120],
    landmarks: [[x + 30 + shift, 140], [x + 70 + shift, 140], [x + 50, 165], [x + 35, 190], [x + 65, 190]],
    score,
  });

  it("holds the last position when the face is lost", () => {
    const t = new FaceTracker();
    t.update([face(100)]);
    expect(t.update([])?.box[0]).toBe(100);
  });

  it("moves slowly for jitter and quickly for real movement", () => {
    const jitter = new FaceTracker();
    jitter.update([face(100)]);
    expect(jitter.update([face(101, 0.9, 0)])?.box[0]).toBeCloseTo(100.1, 6);

    const move = new FaceTracker();
    move.update([face(100)]);
    expect(move.update([face(130)])?.box[0]).toBeCloseTo(118, 6);
  });

  it("stays on the face it follows even when another is more confident", () => {
    const t = new FaceTracker();
    t.update([face(100, 0.7)]);
    expect(t.update([face(400, 0.99), face(102, 0.7)])?.box[0]).toBeLessThan(110);
  });
});
