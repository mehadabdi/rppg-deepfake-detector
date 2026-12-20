/** Small numeric helpers shared by the pulse code. */

/** Python's round(): halves go to the even neighbour (round(38.5) == 38). */
export function roundHalfEven(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

export function mean(x: ArrayLike<number>, start = 0, end = x.length): number {
  let sum = 0;
  for (let i = start; i < end; i++) sum += x[i];
  return sum / (end - start);
}

/** Population standard deviation (numpy's default, ddof=0). */
export function std(x: ArrayLike<number>, start = 0, end = x.length): number {
  const m = mean(x, start, end);
  let sum = 0;
  for (let i = start; i < end; i++) sum += (x[i] - m) ** 2;
  return Math.sqrt(sum / (end - start));
}
