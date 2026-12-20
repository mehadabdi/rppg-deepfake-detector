import { describe, expect, it } from "vitest";
import { butterBandpass, filtfilt } from "../src/pulse/butter";
import { fft } from "../src/pulse/fft";
import { PULSE_BAND } from "../src/pulse/spectrum";
import { expectClose, fixtures } from "./helpers";

describe("butterBandpass", () => {
  it.each(fixtures.butter)("matches scipy.signal.butter at $fps fps", ({ fps, b, a }) => {
    const filter = butterBandpass(3, PULSE_BAND[0], PULSE_BAND[1], fps);
    expectClose(filter.b, b);
    expectClose(filter.a, a);
  });
});

describe("filtfilt", () => {
  it.each(fixtures.filtfilt)("matches scipy.signal.filtfilt at $fps fps", ({ fps, x, y }) => {
    expectClose(filtfilt(butterBandpass(3, PULSE_BAND[0], PULSE_BAND[1], fps), x), y);
  });

  it("refuses traces shorter than its padding", () => {
    expect(() => filtfilt(butterBandpass(3, 0.7, 3, 30), new Float64Array(21))).toThrow(RangeError);
  });
});

describe("fft", () => {
  it("agrees with a direct DFT", () => {
    const n = 64;
    const x = Array.from({ length: n }, (_, i) => Math.sin(i * 0.7) + 0.3 * Math.cos(i * 2.1) + (i % 5) / 7);
    const re = Float64Array.from(x);
    const im = new Float64Array(n);
    fft(re, im);
    for (let k = 0; k < n; k++) {
      let dr = 0;
      let di = 0;
      for (let t = 0; t < n; t++) {
        dr += x[t] * Math.cos((-2 * Math.PI * k * t) / n);
        di += x[t] * Math.sin((-2 * Math.PI * k * t) / n);
      }
      expect(re[k]).toBeCloseTo(dr, 9);
      expect(im[k]).toBeCloseTo(di, 9);
    }
  });

  it("only takes powers of two", () => {
    expect(() => fft(new Float64Array(12), new Float64Array(12))).toThrow(RangeError);
  });
});
