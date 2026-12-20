import { describe, expect, it } from "vitest";
import { heartRate } from "../src/pulse/heart-rate";
import { pos, type RGB } from "../src/pulse/pos";
import { expectClose, fixtures } from "./helpers";

const traces = (rows: number[][]) => rows.map((r) => [r[0], r[1], r[2]] as RGB);

describe("pos", () => {
  it.each(fixtures.pos)("matches rppg.methods.pos at $fps fps", ({ fps, rgb, out }) => {
    expectClose(pos(traces(rgb), fps), out);
  });

  it("needs at least one full window", () => {
    expect(() => pos(traces([[1, 2, 3]]), 30)).toThrow(RangeError);
  });
});

describe("heartRate", () => {
  it.each(fixtures.heart_rate)("matches the research heart rate and SNR ($fps fps)", ({ fps, rgb, bpm, snr_db }) => {
    const result = heartRate(traces(rgb), fps);
    expect(result.bpm).toBeCloseTo(bpm, 9);
    expect(result.snrDb).toBeCloseTo(snr_db, 6);
  });
});
