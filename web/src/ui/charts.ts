import type { Spectrum } from "../pulse/spectrum";

function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function fit(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = Math.min(2, devicePixelRatio || 1);
  const { width, height } = canvas.getBoundingClientRect();
  const w = Math.round(width * dpr);
  const h = Math.round(height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return ctx;
}

/** The pulse as a strip chart: the last few seconds, newest on the right. */
export class StripChart {
  private scale = 0;

  constructor(private readonly canvas: HTMLCanvasElement) {}

  draw(values: ArrayLike<number> | null): void {
    const ctx = fit(this.canvas);
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!values || values.length < 2) {
      this.scale = 0;
      return;
    }
    let sum = 0;
    for (let i = 0; i < values.length; i++) sum += values[i] * values[i];
    const spread = 3 * Math.sqrt(sum / values.length) || 1;
    // Ease the vertical scale so the trace doesn't jump in size every frame.
    this.scale = this.scale ? this.scale + (spread - this.scale) * 0.08 : spread;

    ctx.beginPath();
    for (let i = 0; i < values.length; i++) {
      const x = (i / (values.length - 1)) * (width - 6);
      const y = height / 2 - (values[i] / this.scale) * height * 0.42;
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    ctx.strokeStyle = cssColor("--pulse");
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.stroke();

    const last = values[values.length - 1];
    ctx.beginPath();
    ctx.arc(width - 6, height / 2 - (last / this.scale) * height * 0.42, 3.5, 0, 2 * Math.PI);
    ctx.fillStyle = cssColor("--pulse");
    ctx.fill();
  }
}

const MIN_BPM = 40;
const MAX_BPM = 180;

/** Power against heart rate, with the strongest rhythm marked. */
export class SpectrumChart {
  constructor(private readonly canvas: HTMLCanvasElement) {}

  draw(spectrum: Spectrum | null, peakBpm: number | null, confident: boolean): void {
    const ctx = fit(this.canvas);
    const { width, height } = this.canvas.getBoundingClientRect();
    const axis = 22;
    const plot = height - axis - 18;
    const xOf = (bpm: number) => ((bpm - MIN_BPM) / (MAX_BPM - MIN_BPM)) * width;

    ctx.font = `500 12px ${cssColor("--font-ui")}`;
    ctx.fillStyle = cssColor("--ink-soft");
    ctx.textAlign = "center";
    for (const bpm of [60, 90, 120, 150]) ctx.fillText(String(bpm), xOf(bpm), height - 6);
    ctx.textAlign = "right";
    ctx.fillText("BPM", width - 2, height - 6);

    if (!spectrum) return;
    const { freqs, power } = spectrum;
    let max = 0;
    for (let k = 0; k < freqs.length; k++) {
      const bpm = freqs[k] * 60;
      if (bpm >= MIN_BPM && bpm <= MAX_BPM) max = Math.max(max, power[k]);
    }
    if (!max) return;

    const color = confident ? cssColor("--pulse") : cssColor("--ink-soft");
    ctx.beginPath();
    let started = false;
    for (let k = 0; k < freqs.length; k++) {
      const bpm = freqs[k] * 60;
      if (bpm < MIN_BPM || bpm > MAX_BPM) continue;
      const x = xOf(bpm);
      const y = 18 + plot - (power[k] / max) * plot;
      if (started) ctx.lineTo(x, y);
      else ctx.moveTo(x, y), (started = true);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.stroke();

    if (peakBpm !== null) {
      const x = xOf(peakBpm);
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, 18);
      ctx.lineTo(x, 18 + plot);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.textAlign = x > width - 30 ? "right" : x < 30 ? "left" : "center";
      ctx.font = `600 13px ${cssColor("--font-ui")}`;
      ctx.fillText(String(Math.round(peakBpm)), x, 12);
    }
  }
}
