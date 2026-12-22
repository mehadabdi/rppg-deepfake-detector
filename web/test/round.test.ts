import { describe, expect, it } from "vitest";
import clips from "../src/data/game.json";
import type { Answer } from "../src/ui/deck";
import { pickRound, ROUNDS } from "../src/views/round";

const pool = clips as { src: string; truth: Answer }[];
const ai = (round: typeof pool) => round.filter((clip) => clip.truth === "ai").length;

describe("pickRound", () => {
  it("deals ten different clips, about half of them AI", () => {
    const counts = new Set<number>();
    for (let i = 0; i < 300; i++) {
      const round = pickRound(pool, []);
      expect(new Set(round.map((clip) => clip.src)).size).toBe(ROUNDS);
      counts.add(ai(round));
    }
    expect([...counts].sort()).toEqual([4, 5, 6]);
  });

  it("never repeats a clip in the second game", () => {
    for (let i = 0; i < 300; i++) {
      const first = pickRound(pool, []).map((clip) => clip.src);
      const second = pickRound(pool, first).map((clip) => clip.src);
      expect(second.filter((src) => first.includes(src))).toEqual([]);
    }
  });

  it("brings back the oldest clips once the new ones run out", () => {
    const first = pickRound(pool, []).map((clip) => clip.src);
    const second = pickRound(pool, first).map((clip) => clip.src);
    const third = pickRound(pool, [...first, ...second]);
    expect(third).toHaveLength(ROUNDS);
    expect(ai(third)).toBeGreaterThanOrEqual(4);
    expect(ai(third)).toBeLessThanOrEqual(6);
    const unseen = pool.filter((clip) => !first.includes(clip.src) && !second.includes(clip.src));
    for (const clip of unseen) expect(third).toContain(clip);
  });
});
