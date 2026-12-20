import { expect } from "vitest";
import fixtures from "./fixtures/pulse.json";

export { fixtures };

/** Element-wise closeness, relative to the size of the expected values. */
export function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-9): void {
  expect(actual.length).toBe(expected.length);
  let scale = 0;
  for (let i = 0; i < expected.length; i++) scale = Math.max(scale, Math.abs(expected[i]));
  let worst = 0;
  for (let i = 0; i < expected.length; i++) worst = Math.max(worst, Math.abs(actual[i] - expected[i]));
  expect(worst / (scale || 1)).toBeLessThan(tolerance);
}
