import { describe, expect, it } from "vitest";
import { faint, judge, type Evidence } from "../src/pulse/gate";

const base: Evidence = { bpm: 72, snrDb: 2, recentBpm: [71, 72, 73], wallBpm: null, faceShare: 1 };

describe("faint", () => {
  it("accepts a weak peak that held its rate", () => {
    const e = { ...base, snrDb: -2, recentBpm: [65, 72, 79] };
    expect(judge(e).clear).toBe(false);
    expect(faint(e)).toBe(true);
  });

  it("rejects a peak lost in the noise", () => {
    expect(faint({ ...base, snrDb: -5 })).toBe(false);
  });

  it("rejects a rate that wandered", () => {
    expect(faint({ ...base, snrDb: -1, recentBpm: [60, 72, 85] })).toBe(false);
  });

  it("never counts a pulsing wall or a missing face", () => {
    expect(faint({ ...base, snrDb: -1, wallBpm: 74 })).toBe(false);
    expect(faint({ ...base, snrDb: -1, faceShare: 0.5 })).toBe(false);
  });
});
