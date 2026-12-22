import { Spring, type SpringConfig } from "../motion/spring";
import { reducedMotion } from "../motion/reduced";

export type Answer = "ai" | "real";

const SWING: SpringConfig = { stiffness: 260, damping: 14 };
const RETURN: SpringConfig = { stiffness: 300, damping: 22 };
const FLING: SpringConfig = { stiffness: 60, damping: 12 };
/** Degrees of tilt per px/s of drag speed, and the most it will tilt. */
const TILT_PER_SPEED = 0.018;
const MAX_TILT = 22;

/** Card to drag with a mouse: left for AI, right for Real. Tilts with drag speed. */
export class SwipeCard {
  private readonly x: Spring;
  private readonly y: Spring;
  private readonly tilt: Spring;
  private readonly trail: { t: number; x: number }[] = [];
  private start: { x: number; y: number } | null = null;
  private grabAbove = true;
  private gone = false;

  constructor(
    private readonly card: HTMLElement,
    private readonly onAnswer: (answer: Answer) => void,
  ) {
    const draw = () => {
      card.style.translate = `${this.x.value}px ${this.y.value}px`;
      card.style.rotate = `${this.tilt.value}deg`;
      const lean = Math.max(-1, Math.min(1, this.x.value / this.threshold));
      card.style.setProperty("--lean-real", String(Math.max(0, lean)));
      card.style.setProperty("--lean-ai", String(Math.max(0, -lean)));
    };
    this.x = new Spring(0, RETURN, draw, 0.1);
    this.y = new Spring(0, RETURN, draw, 0.1);
    this.tilt = new Spring(0, SWING, draw, 0.01);

    card.addEventListener("pointerdown", (e) => this.grab(e));
    card.addEventListener("pointermove", (e) => this.drag(e));
    card.addEventListener("pointerup", () => this.drop());
    card.addEventListener("pointercancel", () => this.drop(true));
  }

  private get threshold(): number {
    return Math.min(160, this.card.offsetWidth * 0.32);
  }

  throw(answer: Answer): void {
    if (this.gone) return;
    this.gone = true;
    const direction = answer === "real" ? 1 : -1;
    const distance = innerWidth * 0.75 + this.card.offsetWidth;
    if (reducedMotion()) {
      this.x.jump(direction * distance);
    } else {
      this.x.config = FLING;
      this.x.to(direction * distance, this.x.velocity || direction * 1400);
      this.tilt.to(direction * MAX_TILT * 0.8);
    }
    this.onAnswer(answer);
  }

  /** Back to the middle, ready for another clip. */
  reset(): void {
    this.gone = false;
    this.start = null;
    this.x.config = RETURN;
    for (const spring of [this.x, this.y, this.tilt]) spring.jump(0);
    this.card.removeAttribute("style");
  }

  private grab(e: PointerEvent): void {
    // on a phone, a sideways swipe can also send the browser back a page
    if (this.gone || e.button !== 0 || e.pointerType !== "mouse") return;
    this.card.setPointerCapture(e.pointerId);
    const r = this.card.getBoundingClientRect();
    this.grabAbove = e.clientY < r.top + r.height / 2;
    this.card.style.transformOrigin = `${e.clientX - r.left}px ${e.clientY - r.top}px`;
    this.start = { x: e.clientX - this.x.value, y: e.clientY - this.y.value };
    this.trail.length = 0;
    this.card.classList.add("is-dragging");
  }

  private drag(e: PointerEvent): void {
    if (!this.start) return;
    const x = e.clientX - this.start.x;
    this.x.jump(x);
    this.y.jump((e.clientY - this.start.y) * 0.35);
    const now = e.timeStamp / 1000;
    this.trail.push({ t: now, x });
    while (this.trail.length > 2 && now - this.trail[0].t > 0.08) this.trail.shift();
    const speed = this.speed();
    const tilt = Math.max(-MAX_TILT, Math.min(MAX_TILT, speed * TILT_PER_SPEED)) * (this.grabAbove ? 1 : -1);
    this.tilt.to(tilt);
  }

  private drop(cancelled = false): void {
    if (!this.start) return;
    this.start = null;
    this.card.classList.remove("is-dragging");
    const speed = this.speed();
    const x = this.x.value;
    if (!cancelled && (Math.abs(x) > this.threshold || (Math.abs(speed) > 900 && Math.sign(speed) === Math.sign(x)))) {
      this.x.velocity = speed;
      this.throw(x > 0 ? "real" : "ai");
      return;
    }
    this.x.config = RETURN;
    this.x.to(0, speed);
    this.y.to(0);
    this.tilt.to(0);
  }

  private speed(): number {
    const t = this.trail;
    if (t.length < 2) return 0;
    const dt = t[t.length - 1].t - t[0].t;
    return dt > 0 ? (t[t.length - 1].x - t[0].x) / dt : 0;
  }
}
