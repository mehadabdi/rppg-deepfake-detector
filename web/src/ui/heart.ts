import { animate, type Animated } from "../motion/loop";
import { reducedMotion } from "../motion/reduced";
import { Spring } from "../motion/spring";

/** The heart, in a 100 x 92 box. */
const HEART = new Path2D(
  "M50 88C22 68 3 49 3 29C3 13 15 3 29 3C39 3 46 9 50 17C54 9 61 3 71 3C85 3 97 13 97 29C97 49 78 68 50 88Z",
);
const BOTTOM = 88;
const TOP = 4;
const COLUMNS = 29;
const SPACING = 100 / (COLUMNS - 1);
const STEP = 1 / 120;

// Surface waves: speed, pull back to level, and damping, tuned so a nudge
// sloshes for about two seconds and settles.
const WAVE_SPEED = 55;
const RESTORE = 26;
const FRICTION = 2.4;
// The whole surface tilting back and forth, like liquid in a glass that was bumped.
const TILT_FREQ = 1.7;
const TILT_DAMPING = 2.1;

function cssColor(name: string, fallback: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

/**
 * Liquid heart: a glass heart with red liquid in it. A beat nudges the glass,
 * so the liquid sloshes (a tilt plus ripples that run across and reflect off
 * the walls) and then settles. The level rises while a measurement collects.
 */
export class LiquidHeart implements Animated {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly heights = new Float64Array(COLUMNS);
  private readonly speeds = new Float64Array(COLUMNS);
  private tilt = 0;
  private tiltSpeed = 0;
  private side = 1;
  private readonly level: Spring;
  private readonly colors = {
    top: cssColor("--pulse", "#c4223f"),
    bottom: cssColor("--pulse-deep", "#a11632"),
    ink: cssColor("--ink", "#1f2430"),
  };

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    this.level = new Spring(0.08, { stiffness: 40, damping: 12 }, () => animate(this), 0.0005);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  /** How full the glass is, 0 to 1. */
  fill(level: number): void {
    this.level.to(Math.min(1, Math.max(0, level)));
  }

  /** A heartbeat: nudge the glass. */
  slosh(strength = 1): void {
    if (reducedMotion()) return;
    this.side = -this.side;
    this.tiltSpeed += this.side * 3.2 * strength;
    const edge = this.side > 0 ? 0 : COLUMNS - 1;
    for (let i = 0; i < 5; i++) {
      const j = Math.abs(edge - i);
      this.speeds[j] += 40 * strength * (1 - i / 5);
    }
    animate(this);
  }

  tick(dt: number): boolean {
    for (let t = dt; t > 1e-9; t -= STEP) this.step(Math.min(t, STEP));
    this.draw();
    let energy = Math.abs(this.tilt) + Math.abs(this.tiltSpeed);
    for (let i = 0; i < COLUMNS; i++) energy += Math.abs(this.heights[i]) + Math.abs(this.speeds[i]) * 0.1;
    return energy > 0.004 || !this.level.settled;
  }

  private step(h: number): void {
    const k = (WAVE_SPEED * WAVE_SPEED) / (SPACING * SPACING);
    for (let i = 0; i < COLUMNS; i++) {
      const left = this.heights[Math.max(0, i - 1)];
      const right = this.heights[Math.min(COLUMNS - 1, i + 1)];
      const pull = k * (left + right - 2 * this.heights[i]) - RESTORE * this.heights[i] - FRICTION * this.speeds[i];
      this.speeds[i] += pull * h;
    }
    for (let i = 0; i < COLUMNS; i++) this.heights[i] += this.speeds[i] * h;
    const w = 2 * Math.PI * TILT_FREQ;
    this.tiltSpeed += (-w * w * this.tilt - 2 * TILT_DAMPING * this.tiltSpeed) * h;
    this.tilt += this.tiltSpeed * h;
  }

  private resize(): void {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const { width, height } = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.draw();
  }

  private draw(): void {
    const { ctx, canvas } = this;
    const scale = Math.min(canvas.width / 100, canvas.height / 92) * 0.96;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(scale, 0, 0, scale, (canvas.width - 100 * scale) / 2, (canvas.height - 92 * scale) / 2);

    ctx.fillStyle = "rgb(255 255 255 / 0.7)";
    ctx.fill(HEART);

    const surface = BOTTOM - (BOTTOM - TOP) * this.level.value;
    const shape = Math.min(1, this.level.value * 6); // waves shrink to nothing in an empty glass
    const ys = Array.from(this.heights, (hgt, i) => surface - shape * (hgt + this.tilt * 12 * ((i * SPACING - 50) / 50)));

    ctx.save();
    ctx.clip(HEART);
    const gradient = ctx.createLinearGradient(0, TOP, 0, BOTTOM);
    gradient.addColorStop(0, this.colors.top);
    gradient.addColorStop(1, this.colors.bottom);
    ctx.beginPath();
    ctx.moveTo(-2, 100);
    ys.forEach((y, i) => ctx.lineTo(i * SPACING, y));
    ctx.lineTo(102, 100);
    ctx.closePath();
    ctx.fillStyle = gradient;
    ctx.fill();
    ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(i * SPACING, y) : ctx.moveTo(0, y)));
    ctx.strokeStyle = "rgb(255 255 255 / 0.5)";
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.restore();

    ctx.lineWidth = 1.6;
    ctx.strokeStyle = this.colors.ink;
    ctx.stroke(HEART);
    ctx.beginPath();
    ctx.moveTo(12, 33);
    ctx.bezierCurveTo(11, 22, 17, 13, 26, 12);
    ctx.strokeStyle = "rgb(255 255 255 / 0.9)";
    ctx.lineWidth = 2.6;
    ctx.lineCap = "round";
    ctx.stroke();
  }
}
