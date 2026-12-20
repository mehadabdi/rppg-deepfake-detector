import { Spring, SPRINGS } from "../motion/spring";

/**
 * Toggle squash: the knob stretches along the track in proportion to how fast
 * it's moving, and comes back round as it lands.
 */
export class SquashToggle {
  private readonly knob: HTMLElement;
  private readonly position: Spring;

  constructor(
    readonly button: HTMLButtonElement,
    private readonly onChange: (on: boolean) => void = () => {},
  ) {
    this.knob = button.querySelector(".toggle__knob")!;
    this.position = new Spring(this.on ? 1 : 0, SPRINGS.bouncy, (x, s) => this.draw(x, s.velocity));
    this.draw(this.position.value, 0);
    button.addEventListener("click", () => this.set(!this.on));
  }

  get on(): boolean {
    return this.button.getAttribute("aria-checked") === "true";
  }

  set disabled(value: boolean) {
    this.button.disabled = value;
  }

  set(on: boolean, notify = true): void {
    if (on === this.on) return;
    this.button.setAttribute("aria-checked", String(on));
    this.position.to(on ? 1 : 0);
    if (notify) this.onChange(on);
  }

  private draw(x: number, velocity: number): void {
    const track = this.knob.parentElement!;
    const travel = track.clientWidth - this.knob.offsetWidth - 2 * this.knob.offsetLeft;
    const stretch = Math.min(Math.abs(velocity) * 0.075, 0.7);
    this.knob.style.transformOrigin = velocity > 0 ? "100% 50%" : "0% 50%";
    this.knob.style.transform = `translateX(${x * travel}px) scale(${1 + stretch}, ${1 - stretch * 0.28})`;
  }
}
