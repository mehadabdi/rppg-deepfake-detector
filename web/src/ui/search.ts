import { Spring, SPRINGS } from "../motion/spring";

const CLOSED = 44;

/**
 * Search expand: the round icon unrolls into a text field (the magnifier rolls
 * as the field runs out from under it) and then slides aside for the text.
 */
export class SearchExpand {
  private readonly toggle: HTMLButtonElement;
  private readonly field: HTMLInputElement;
  private readonly icon: SVGElement;
  private readonly openness: Spring;

  constructor(
    private readonly root: HTMLElement,
    onQuery: (query: string) => void,
    private readonly width = 320,
  ) {
    this.toggle = root.querySelector(".search__toggle")!;
    this.field = root.querySelector(".search__field")!;
    this.icon = this.toggle.querySelector("svg")!;
    this.openness = new Spring(0, SPRINGS.snappy, (t) => this.draw(t), 0.002);

    this.toggle.addEventListener("click", () => (this.isOpen ? this.close() : this.open()));
    this.field.addEventListener("input", () => onQuery(this.field.value.trim()));
    this.field.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        this.field.value = "";
        onQuery("");
        this.close();
        this.toggle.focus();
      }
    });
    this.field.addEventListener("blur", () => {
      if (!this.field.value) setTimeout(() => !root.contains(document.activeElement) && this.close(), 120);
    });
  }

  get isOpen(): boolean {
    return this.openness.target === 1;
  }

  open(): void {
    this.toggle.setAttribute("aria-expanded", "true");
    this.field.tabIndex = 0;
    this.openness.to(1);
    this.field.focus({ preventScroll: true });
  }

  close(): void {
    this.toggle.setAttribute("aria-expanded", "false");
    this.field.tabIndex = -1;
    this.openness.to(0);
  }

  private draw(t: number): void {
    const full = Math.min(this.width, this.root.parentElement!.clientWidth);
    this.root.style.width = `${CLOSED + (full - CLOSED) * t}px`;
    // Rolling: the icon turns by the distance the field has run out, then settles upright.
    const rolled = (1 - t) * t * 4;
    this.icon.style.rotate = `${-rolled * 140}deg`;
    this.icon.style.translate = `${-3 * t}px 0`;
    this.field.style.opacity = String(Math.max(0, (t - 0.35) / 0.65));
    this.field.style.translate = `${(1 - t) * -10}px 0`;
  }
}
