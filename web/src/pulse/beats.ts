/** Lag behind live so the filter output has settled. */
export const DELAY_SECONDS = 1;

/** Beat = local max above 0.4 x RMS, at least 60% of a period after the last. */
export class BeatFinder {
  private last = -Infinity;
  private checked = -Infinity;

  constructor(private bpm: number) {}

  setRate(bpm: number): void {
    this.bpm = bpm;
  }

  /** Times of new beats. */
  update(values: ArrayLike<number>, fps: number, end: number): number[] {
    const n = values.length;
    let rms = 0;
    for (let i = 0; i < n; i++) rms += values[i] * values[i];
    rms = Math.sqrt(rms / n);
    const newest = end - DELAY_SECONDS;
    const minGap = (0.6 * 60) / this.bpm;
    const found: number[] = [];
    for (let i = 1; i < n - 1; i++) {
      const t = end - (n - 1 - i) / fps;
      if (t <= this.checked || t > newest) continue;
      if (values[i] > values[i - 1] && values[i] >= values[i + 1] && values[i] > 0.4 * rms && t - this.last >= minGap) {
        found.push(t);
        this.last = t;
      }
    }
    this.checked = Math.max(this.checked, newest);
    return found;
  }

  /** Delayed value / RMS, roughly -1.5 to 1.5. */
  static level(values: ArrayLike<number>, fps: number): number {
    const n = values.length;
    let rms = 0;
    for (let i = 0; i < n; i++) rms += values[i] * values[i];
    rms = Math.sqrt(rms / n) || 1;
    const i = Math.max(0, n - 1 - Math.round(DELAY_SECONDS * fps));
    return values[i] / rms;
  }
}
