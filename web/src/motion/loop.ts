/** Anything that animates: advanced every frame until it says it's done. */
export interface Animated {
  /** Advance by `dt` seconds. Return false once settled. */
  tick(dt: number): boolean;
}

const active = new Set<Animated>();
let last = 0;
let frame = 0;

function run(now: number): void {
  // A long gap (a background tab, a breakpoint) shouldn't fling anything across the screen.
  const dt = last ? Math.min((now - last) / 1000, 1 / 30) : 1 / 60;
  last = now;
  for (const a of [...active]) if (!a.tick(dt)) active.delete(a);
  frame = active.size ? requestAnimationFrame(run) : 0;
  if (!frame) last = 0;
}

/** Start advancing `a` every frame (no-op if it already is). */
export function animate(a: Animated): void {
  active.add(a);
  if (!frame) frame = requestAnimationFrame(run);
}

export function stop(a: Animated): void {
  active.delete(a);
}
