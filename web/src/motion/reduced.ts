const query = window.matchMedia("(prefers-reduced-motion: reduce)");

/** Whether the visitor has asked their device for less motion. Read it live; it can change. */
export const reducedMotion = (): boolean => query.matches;

/** Whether there's a mouse or trackpad to follow (magnetic effects make no sense on touch). */
export const finePointer = (): boolean => window.matchMedia("(hover: hover) and (pointer: fine)").matches;
