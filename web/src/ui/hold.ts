import { animate, type Animated } from "../motion/loop";
import { reducedMotion } from "../motion/reduced";

const FILL_SECONDS = 0.7;
const DRAIN_SECONDS = 0.35;

/** Hold-to-confirm button. A plain click (assistive tech) confirms right away. */
export class HoldButton implements Animated {
  private level = 0;
  private holding = false;
  private done = false;
  private keyboard = false;

  constructor(
    readonly button: HTMLButtonElement,
    private readonly onConfirm: () => void,
  ) {
    button.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      button.setPointerCapture(e.pointerId);
      this.press();
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"] as const) {
      button.addEventListener(type, () => this.release());
    }
    button.addEventListener("keydown", (e) => {
      if ((e.key === " " || e.key === "Enter") && !e.repeat) {
        e.preventDefault();
        this.keyboard = true;
        this.press();
      }
    });
    button.addEventListener("keyup", (e) => {
      if (e.key === " " || e.key === "Enter") this.release();
    });
    // click without a press = screen reader / switch control
    button.addEventListener("click", (e) => {
      if (e.detail === 0 && !this.keyboard && !this.done) this.confirm();
      this.keyboard = false;
    });
    button.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  reset(): void {
    this.done = false;
    this.holding = false;
    this.level = 0;
    this.draw();
  }

  tick(dt: number): boolean {
    if (this.done) return false;
    this.level += this.holding ? dt / FILL_SECONDS : -dt / DRAIN_SECONDS;
    this.level = Math.min(1, Math.max(0, this.level));
    this.draw();
    if (this.level >= 1) {
      this.confirm();
      return false;
    }
    return this.holding || this.level > 0;
  }

  private press(): void {
    if (this.done || this.button.disabled) return;
    this.holding = true;
    this.button.classList.add("is-holding");
    animate(this);
  }

  private release(): void {
    this.holding = false;
    this.button.classList.remove("is-holding");
    if (!this.done) animate(this);
  }

  private confirm(): void {
    this.done = true;
    this.holding = false;
    this.level = 1;
    this.draw();
    if (!reducedMotion()) navigator.vibrate?.(12);
    this.onConfirm();
  }

  private draw(): void {
    const shown = this.holding || this.done ? this.level * this.level * (3 - 2 * this.level) : this.level;
    this.button.style.setProperty("--held", shown.toFixed(4));
  }
}
