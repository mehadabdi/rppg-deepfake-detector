/** How far behind live the beats and the tint run. The filter needs a little
 *  signal after a moment before its value there is settled. */
export const DELAY_SECONDS = 1;

/**
 * Picks heartbeats out of the filtered pulse as it streams in: a beat is a
 * local maximum, above the signal's typical size, at least 60% of a beat
 * period after the last one.
 */
export class BeatFinder {
  private last = -Infinity;
  private checked = -Infinity;

  constructor(private bpm: number) {}

  setRate(bpm: number): void {
    this.bpm = bpm;
  }

  /** New beats (their times) in `values`, an even trace ending at time `end`. */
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

  /** The pulse's size at the delayed point, relative to its typical size (about -1.5 to 1.5). */
  static level(values: ArrayLike<number>, fps: number): number {
    const n = values.length;
    let rms = 0;
    for (let i = 0; i < n; i++) rms += values[i] * values[i];
    rms = Math.sqrt(rms / n) || 1;
    const i = Math.max(0, n - 1 - Math.round(DELAY_SECONDS * fps));
    return values[i] / rms;
  }
}
