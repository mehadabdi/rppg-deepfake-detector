import { Spring, SPRINGS } from "../motion/spring";

const BAR_HEIGHT = 10;

/**
 * Button to progress: the button itself turns into the progress bar (it
 * stretches to full width and thins out while its label fades), fills up,
 * and then turns back into a button with a new label.
 */
export class ProgressButton {
  private readonly label: HTMLElement;
  private readonly fill: HTMLElement;
  private readonly morph: Spring;
  private from = { width: 0, height: 0 };
  private to = { width: 0, height: 0 };

  constructor(readonly button: HTMLButtonElement) {
    this.label = button.querySelector(".progress-button__label")!;
    this.fill = button.querySelector(".progress-button__fill")!;
    this.morph = new Spring(0, SPRINGS.gentle, (m) => this.draw(m), 0.002);
  }

  get barMode(): boolean {
    return this.morph.target === 1;
  }

  /** Become the bar. */
  start(ariaLabel: string): void {
    this.measure();
    this.button.classList.add("is-bar");
    this.button.setAttribute("aria-label", ariaLabel);
    this.progress(0);
    this.morph.to(1);
  }

  progress(p: number): void {
    this.fill.style.setProperty("--progress", String(Math.min(1, Math.max(0, p))));
  }

  /** Turn back into a button that says `text`. */
  finish(text: string): void {
    this.label.textContent = text;
    this.button.removeAttribute("aria-label");
    this.measure();
    this.button.classList.remove("is-bar");
    this.morph.to(0);
  }

  private measure(): void {
    const style = this.button.style;
    const { width, height } = style;
    style.width = style.height = "";
    const button = this.button.getBoundingClientRect();
    style.width = width;
    style.height = height;
    const track = this.button.parentElement!.getBoundingClientRect();
    this.from = { width: button.width, height: button.height };
    this.to = { width: track.width, height: BAR_HEIGHT };
  }

  private draw(m: number): void {
    const style = this.button.style;
    if (m === 0 && this.morph.target === 0) {
      style.width = style.height = "";
      this.label.style.opacity = "";
      this.label.style.scale = "";
      this.fill.style.opacity = "0";
      this.progress(0);
      return;
    }
    style.width = `${this.from.width + (this.to.width - this.from.width) * m}px`;
    style.height = `${this.from.height + (this.to.height - this.from.height) * Math.min(1, Math.max(0, m))}px`;
    const fade = Math.max(0, 1 - m * 2.2);
    this.label.style.opacity = String(fade);
    this.label.style.scale = String(0.92 + 0.08 * fade);
    this.fill.style.opacity = String(Math.min(1, Math.max(0, m * 1.6 - 0.3)));
  }
}
