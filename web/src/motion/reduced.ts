const query = window.matchMedia("(prefers-reduced-motion: reduce)");

export const reducedMotion = (): boolean => query.matches;

/** true with a mouse or trackpad */
export const finePointer = (): boolean => window.matchMedia("(hover: hover) and (pointer: fine)").matches;
