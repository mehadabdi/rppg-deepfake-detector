import { describe, expect, it } from "vitest";
import { inView, read, wave } from "../src/pulse/analysis";
import type { Sample } from "../src/pulse/camera";
import type { RGB } from "../src/pulse/pos";

/** Blood shifts green most, then blue, then red. */
const BLOOD: RGB = [0.43, 1, 0.69];
const GRAY: RGB = [1, 1, 1];

interface Options {
  fps?: number;
  seconds?: number;
  /** size and direction of the planted pulse */
  size?: number;
  direction?: RGB;
  /** how much the head's movement changes its brightness */
  sway?: number;
  /** rhythm shared by the face and the wall, like auto exposure or a lamp */
  room?: (t: number) => number;
}

/** A face with a planted 72 BPM pulse in front of a wall, with repeatable sensor noise. */
function recording({ fps = 30, seconds = 30, size = 0, direction = BLOOD, sway = 0, room = () => 0 }: Options): Sample[] {
  let seed = 7;
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647 - 0.5;
  const noise = () => 0.2 * random();
  let drift = 0;
  return Array.from({ length: Math.round(seconds * fps) + 1 }, (_, i) => {
    const t = 100 + i / fps;
    drift = 0.96 * drift + sway * random();
    const beat = size * Math.sin(2 * Math.PI * 1.2 * t);
    const color = (base: RGB, light: number, pulse: number) => base.map((c, k) => c * light * (1 + pulse * direction[k]) + noise()) as unknown as RGB;
    const wall = () => color([140, 140, 135], 1 + room(t), 0);
    return { t, face: color([150, 110, 95], 1 + room(t) + drift, beat), walls: [wall(), wall()], covered: [false, false], found: true };
  });
}

describe("read", () => {
  it("finds a pulse in skin color", () => {
    const reading = read(recording({ size: 0.004, sway: 0.01 }))!;
    expect(reading.mode).toBe("color");
    expect(reading.face.bpm).toBeCloseTo(72, 0);
    expect(reading.face.snrDb).toBeGreaterThan(0);
  });

  it("finds a pulse that only shows up as brightness", () => {
    const reading = read(recording({ size: 0.004, direction: GRAY, sway: 0.003 }))!;
    expect(reading.mode).toBe("brightness");
    expect(reading.face.bpm).toBeCloseTo(72, 0);
    expect(reading.face.snrDb).toBeGreaterThan(0);
  });

  it("doesn't take a rhythm in the room's light for a pulse", () => {
    const reading = read(recording({ room: (t) => 0.01 * Math.sin(2 * Math.PI * 1.5 * t) }))!;
    expect(reading.mode).toBe("color");
    expect(reading.face.snrDb).toBeLessThan(0);
  });

  it.each([5, 7, 15])("works at %i frames per second", (fps) => {
    const samples = recording({ fps, size: 0.004 });
    expect(read(samples)!.face.bpm).toBeCloseTo(72, 0);
    // the live trace only has the last few seconds
    expect(wave(samples.slice(-4 * fps))).not.toBeNull();
  });
});

describe("inView", () => {
  it("keeps the longest stretch with a face, minus its edges", () => {
    const samples = recording({ fps: 10 }).map((s, i) => ({ ...s, found: i < 200 || i > 240 }));
    const stretch = inView(samples);
    expect(stretch[0].t).toBeCloseTo(101, 6);
    expect(stretch[stretch.length - 1].t).toBeCloseTo(118.9, 6);
  });

  it("is empty when there never was one", () => {
    expect(inView(recording({ fps: 10 }).map((s) => ({ ...s, found: false })))).toEqual([]);
  });
});
