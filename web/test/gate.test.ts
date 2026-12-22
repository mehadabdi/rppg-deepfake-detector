import { describe, expect, it } from "vitest";
import { judge, type Evidence } from "../src/pulse/gate";

const base: Evidence = { bpm: 72, snrDb: 2, recentBpm: [71, 72, 73], wall: { bpm: 110, snrDb: -4 }, faceShare: 1 };
const reason = (e: Evidence) => {
  const verdict = judge(e);
  return verdict.clear ? "clear" : verdict.reason;
};

describe("judge", () => {
  it("accepts a clear, steady peak", () => {
    expect(judge(base)).toEqual({ clear: true, bpm: 72 });
    expect(reason({ ...base, wall: null })).toBe("clear");
  });

  it("ignores a wall that peaks at the same rate by chance", () => {
    expect(reason({ ...base, wall: { bpm: 74, snrDb: -3 } })).toBe("clear");
  });

  it("catches a wall that really pulses", () => {
    expect(reason({ ...base, wall: { bpm: 74, snrDb: 3 } })).toBe("light");
  });

  it("says what got in the way", () => {
    expect(reason({ ...base, snrDb: -1 })).toBe("noise");
    expect(reason({ ...base, recentBpm: [60, 72, 73] })).toBe("unsteady");
    expect(reason({ ...base, faceShare: 0.8 })).toBe("face");
  });
});
