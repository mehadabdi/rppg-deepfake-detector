import { Spring, SPRINGS, type SpringConfig } from "../motion/spring";

/** The edge that trails behind follows on a softer spring than the one in front. */
const TRAILING: SpringConfig = { stiffness: 170, damping: 22 };

/**
 * Tab pill glide. An ink pill sits behind the current item; when it moves,
 * the edge in front goes first and the back edge catches up, so the pill
 * stretches on the way and lands at the new item's width. The labels on the
 * pill are a paper-colored copy clipped to it, so each word changes color
 * exactly where the pill passes over it.
 */
export class PillTabs {
  readonly items: HTMLElement[];
  private readonly ink: HTMLElement;
  private readonly left: Spring;
  private readonly right: Spring;
  private current = -1;

  constructor(private readonly root: HTMLElement) {
    this.items = [...root.querySelectorAll<HTMLElement>(":scope > .tabs__list .tabs__item")];
    this.ink = document.createElement("div");
    this.ink.className = "tabs__ink";
    this.ink.setAttribute("aria-hidden", "true");
    const copy = root.querySelector(".tabs__list")!.cloneNode(true) as HTMLElement;
    copy.querySelectorAll(".tabs__item").forEach((el) => {
      const span = document.createElement("span");
      span.className = "tabs__item";
      span.textContent = el.textContent;
      el.replaceWith(span);
    });
    this.ink.append(copy);
    root.append(this.ink);

    const draw = () => {
      this.ink.style.setProperty("--left", `${this.left.value}px`);
      this.ink.style.setProperty("--right", `${this.right.value}px`);
    };
    this.left = new Spring(0, SPRINGS.snappy, draw, 0.05);
    this.right = new Spring(root.clientWidth, SPRINGS.snappy, draw, 0.05);
    new ResizeObserver(() => this.current >= 0 && this.select(this.current, false)).observe(root);
  }

  select(index: number, animate = true): void {
    const item = this.items[index];
    if (!item) return;
    const left = item.offsetLeft;
    const right = this.root.clientWidth - (item.offsetLeft + item.offsetWidth);
    if (!animate || this.current < 0) {
      this.left.jump(left);
      this.right.jump(right);
    } else {
      const movingRight = left > this.left.target;
      this.left.config = movingRight ? TRAILING : SPRINGS.snappy;
      this.right.config = movingRight ? SPRINGS.snappy : TRAILING;
      this.left.to(left);
      this.right.to(right);
    }
    this.current = index;
    this.items.forEach((el, i) => {
      if (el instanceof HTMLAnchorElement) {
        if (i === index) el.setAttribute("aria-current", "page");
        else el.removeAttribute("aria-current");
      } else {
        el.setAttribute("aria-pressed", String(i === index));
      }
    });
  }
}
