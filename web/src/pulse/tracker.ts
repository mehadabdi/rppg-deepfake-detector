import type { Face } from "./yunet";
import type { Landmarks } from "./regions";

/** Box (4 numbers) followed by the five landmarks (10 numbers), like the Python tracker's state. */
type State = number[];

const flatten = (face: Face): State => [...face.box, ...face.landmarks.flat()];

function iou(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const w = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9);
}

/**
 * Follows one face with the same jitter suppression as rppg.landmarks.LandmarkTracker:
 * small changes barely move the estimate, real movement is followed quickly.
 * Detector noise would otherwise slide the skin regions around every frame,
 * and that movement shows up in the color trace.
 */
export class FaceTracker {
  private state: State | null = null;

  constructor(
    private readonly moveThreshold = 0.08,
    private readonly slow = 0.1,
    private readonly fast = 0.6,
  ) {}

  /** Feed one frame's detections (possibly none); returns the tracked face, or null before the first one. */
  update(faces: Face[]): { box: [number, number, number, number]; landmarks: Landmarks } | null {
    if (faces.length > 0) {
      const detected = flatten(this.pick(faces));
      if (this.state === null) {
        this.state = detected;
      } else {
        const old = this.state;
        const eyeGap = Math.hypot(old[6] - old[4], old[7] - old[5]) + 1e-6;
        let moved = 0;
        for (let p = 0; p < 5; p++) {
          moved += Math.hypot(detected[4 + 2 * p] - old[4 + 2 * p], detected[5 + 2 * p] - old[5 + 2 * p]);
        }
        const rate = moved / 5 / eyeGap > this.moveThreshold ? this.fast : this.slow;
        this.state = old.map((v, i) => (1 - rate) * v + rate * detected[i]);
      }
    }
    return this.current();
  }

  current() {
    const s = this.state;
    if (s === null) return null;
    return {
      box: [s[0], s[1], s[2], s[3]] as [number, number, number, number],
      landmarks: [
        [s[4], s[5]],
        [s[6], s[7]],
        [s[8], s[9]],
        [s[10], s[11]],
        [s[12], s[13]],
      ] as Landmarks,
    };
  }

  reset(): void {
    this.state = null;
  }

  /** Stay on the face already being followed; otherwise take the most confident one. */
  private pick(faces: Face[]): Face {
    if (this.state !== null) {
      const box = this.state.slice(0, 4);
      let best = -1;
      let bestIou = 0.2;
      faces.forEach((f, i) => {
        const v = iou(box, f.box);
        if (v > bestIou) [best, bestIou] = [i, v];
      });
      if (best >= 0) return faces[best];
    }
    return faces.reduce((a, b) => (b.score > a.score ? b : a));
  }
}
