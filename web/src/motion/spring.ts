import { animate, stop, type Animated } from "./loop";
import { reducedMotion } from "./reduced";

export interface SpringConfig {
  stiffness: number;
  damping: number;
  mass?: number;
}

export const SPRINGS = {
  snappy: { stiffness: 520, damping: 34 },
  bouncy: { stiffness: 380, damping: 17 },
  gentle: { stiffness: 140, damping: 20 },
  lazy: { stiffness: 90, damping: 16 },
} satisfies Record<string, SpringConfig>;

const STEP = 1 / 240; // fixed substep: stable for every stiffness used here

/** Damped spring. Keeps velocity when the target changes. */
export class Spring implements Animated {
  value: number;
  target: number;
  velocity = 0;

  constructor(
    initial: number,
    public config: SpringConfig,
    private readonly onChange: (value: number, spring: Spring) => void,
    private readonly precision = 0.001,
  ) {
    this.value = this.target = initial;
  }

  /** Jumps instead with reduced motion on. */
  to(target: number, velocity?: number): this {
    this.target = target;
    if (velocity !== undefined) this.velocity = velocity;
    if (reducedMotion()) return this.jump(target);
    animate(this);
    return this;
  }

  jump(value: number): this {
    stop(this);
    this.value = this.target = value;
    this.velocity = 0;
    this.onChange(value, this);
    return this;
  }

  get settled(): boolean {
    return Math.abs(this.velocity) < this.precision * 10 && Math.abs(this.value - this.target) < this.precision;
  }

  tick(dt: number): boolean {
    const { stiffness, damping, mass = 1 } = this.config;
    for (let t = dt; t > 1e-9; t -= STEP) {
      const h = Math.min(t, STEP);
      const force = -stiffness * (this.value - this.target) - damping * this.velocity;
      this.velocity += (force / mass) * h;
      this.value += this.velocity * h;
    }
    if (this.settled) {
      this.value = this.target;
      this.velocity = 0;
    }
    this.onChange(this.value, this);
    return !this.settled;
  }
}
