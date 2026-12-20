import { describe, expect, it } from "vitest";
import { type Landmarks, REGIONS, regionRects, touches, wallRects } from "../src/pulse/regions";
import { fixtures } from "./helpers";

describe("regionRects", () => {
  it.each(fixtures.regions.map((c, i) => ({ ...c, i })))("matches rppg.landmarks.region_rects (face $i)", (c) => {
    const rects = regionRects(c.points as unknown as Landmarks, c.width, c.height);
    for (const name of REGIONS) expect(rects[name]).toEqual(c.rects[name]);
  });
});

describe("wallRects and touches", () => {
  it.each(fixtures.background)("match rppg.clips at $width x $height", (c) => {
    const [left, right] = wallRects(c.width, c.height);
    expect(left).toEqual(c.rects.background_left);
    expect(right).toEqual(c.rects.background_right);
    c.boxes.forEach((box, i) => {
      expect([touches(box as [number, number, number, number], left), touches(box as [number, number, number, number], right)]).toEqual(c.overlaps[i]);
    });
  });
});
