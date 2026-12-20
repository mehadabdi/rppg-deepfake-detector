import { reducedMotion } from "../motion/reduced";

/**
 * Skeleton handoff. While loading, a shimmering skeleton stands in for the
 * content. To reveal, the shimmer makes one last sweep, and everything it
 * passes over is already the real content: no swap, no flash.
 */
export function reveal(el: HTMLElement): Promise<void> {
  if (el.dataset.state === "shown") return Promise.resolve();
  if (reducedMotion()) {
    el.dataset.state = "shown";
    return Promise.resolve();
  }
  el.dataset.state = "loading";
  void el.offsetWidth; // start the transition from the loading state
  el.dataset.state = "revealing";
  return new Promise((resolve) => {
    const finish = () => {
      if (el.dataset.state === "revealing") el.dataset.state = "shown";
      resolve();
    };
    el.addEventListener("transitionend", finish, { once: true });
    setTimeout(finish, 1100); // in case the transition never runs
  });
}

export function conceal(el: HTMLElement): void {
  el.dataset.state = "loading";
}
