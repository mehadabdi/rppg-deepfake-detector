import { Spring, type SpringConfig } from "../motion/spring";
import { finePointer } from "../motion/reduced";

const PULL: SpringConfig = { stiffness: 220, damping: 18 };

/**
 * Magnetic button: within reach of the cursor it leans toward it, and its label
 * leans a little further than the button does. Only with a mouse or trackpad.
 */
export function magnetic(button: HTMLElement, label: HTMLElement, { lean = 0.2, extra = 0.14, reach = 56 } = {}): () => void {
  if (!finePointer()) return () => {};
  const shift = { x: 0, y: 0, lx: 0, ly: 0 };
  const draw = () => {
    button.style.translate = `${shift.x}px ${shift.y}px`;
    label.style.translate = `${shift.lx}px ${shift.ly}px`;
  };
  const springs = (["x", "y", "lx", "ly"] as const).map(
    (key) => new Spring(0, PULL, (v) => ((shift[key] = v), draw())),
  );

  const move = (e: PointerEvent) => {
    if (e.pointerType !== "mouse" || button.matches(":disabled, [aria-disabled='true']")) return release();
    const r = button.getBoundingClientRect();
    // Measure from where the button would be at rest, not where it has leaned to.
    const cx = r.left + r.width / 2 - shift.x;
    const cy = r.top + r.height / 2 - shift.y;
    const dx = e.clientX - cx;
    const dy = e.clientY - cy;
    if (Math.abs(dx) > r.width / 2 + reach || Math.abs(dy) > r.height / 2 + reach) return release();
    springs[0].to(dx * lean);
    springs[1].to(dy * lean);
    springs[2].to(dx * extra);
    springs[3].to(dy * extra);
  };
  const release = () => springs.forEach((s) => s.to(0));

  window.addEventListener("pointermove", move, { passive: true });
  document.addEventListener("pointerleave", release);
  return () => {
    window.removeEventListener("pointermove", move);
    document.removeEventListener("pointerleave", release);
    springs.forEach((s) => s.jump(0));
  };
}
