import { Spring, type SpringConfig } from "../motion/spring";

const OPEN: SpringConfig = { stiffness: 420, damping: 26 };
const GAP = 10;
const MARGIN = 12;

/**
 * Origin-aware explainers: each "What is this?" panel grows out of the very
 * button that opened it, wherever that button is, instead of fading in from
 * nowhere. One open at a time; Escape, a click elsewhere or scrolling closes it.
 */
export function explainers(root: ParentNode = document): void {
  let open: { button: HTMLButtonElement; panel: HTMLElement; spring: Spring } | null = null;

  const close = (returnFocus = false) => {
    if (!open) return;
    const { button, panel, spring } = open;
    open = null;
    button.setAttribute("aria-expanded", "false");
    spring.to(0);
    if (spring.settled) panel.hidden = true;
    if (returnFocus) button.focus();
  };

  root.querySelectorAll<HTMLButtonElement>("button.explain[aria-controls]").forEach((button) => {
    const panel = document.getElementById(button.getAttribute("aria-controls")!)!;
    panel.tabIndex = -1;
    const spring = new Spring(0, OPEN, (s) => {
      panel.style.opacity = String(Math.min(1, s * 1.5));
      panel.style.scale = String(0.35 + 0.65 * s);
      if (s === 0 && spring.target === 0) panel.hidden = true;
    });

    button.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasOpen = open?.button === button;
      close();
      if (wasOpen) return;

      panel.hidden = false;
      const b = button.getBoundingClientRect();
      const { width, height } = panel.getBoundingClientRect();
      const below = b.bottom + GAP + height < innerHeight - MARGIN || b.top - GAP - height < MARGIN;
      const top = below ? b.bottom + GAP : b.top - GAP - height;
      const viewport = document.documentElement.clientWidth; // without the scrollbar, unlike innerWidth
      const left = Math.min(Math.max(MARGIN, b.left + b.width / 2 - width / 2), viewport - width - MARGIN);
      panel.style.top = `${top}px`;
      panel.style.left = `${left}px`;
      panel.style.setProperty("--origin-x", `${b.left + b.width / 2 - left}px`);
      panel.style.setProperty("--origin-y", `${below ? -GAP : height + GAP}px`);

      button.setAttribute("aria-expanded", "true");
      open = { button, panel, spring };
      spring.to(1);
      panel.focus({ preventScroll: true });
    });
    panel.addEventListener("click", (e) => e.stopPropagation());
  });

  document.addEventListener("click", () => close());
  document.addEventListener("keydown", (e) => e.key === "Escape" && close(true));
  window.addEventListener("scroll", () => close(), { passive: true });
  window.addEventListener("resize", () => close());
}
