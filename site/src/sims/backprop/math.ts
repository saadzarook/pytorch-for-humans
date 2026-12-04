/**
 * Backprop "chain of blame": a one-neuron model p = w·x + b, loss L = (p − y)².
 * Pure functions, checked against torch autograd in backprop.test.ts (golden.json).
 */
import cfg from './config.json';

export const X = cfg.x;
export const Y = cfg.y;
export const LR = cfg.lr;
export const START = cfg.start;

export interface Round {
  /** forward: z = w·x, p = z + b, e = p − y, L = e² */
  z: number;
  p: number;
  e: number;
  L: number;
  /** backward: ∂L/∂e = ∂L/∂p = ∂L/∂z = ∂L/∂b = 2e,  ∂L/∂w = 2e·x */
  g: number;
  gw: number;
  /** update: w ← w − lr·∂L/∂w,  b ← b − lr·∂L/∂b */
  w2: number;
  b2: number;
}

export function computeRound(w: number, b: number, x = X, y = Y, lr = LR): Round {
  const z = w * x;
  const p = z + b;
  const e = p - y;
  const L = e * e;
  const g = 2 * e;
  const gw = g * x;
  return { z, p, e, L, g, gw, w2: w - lr * gw, b2: b - lr * g };
}

/**
 * The "one knob, used twice" graph: p₁ = w·x₁, p₂ = w·x₂, L = (p₁ − y₁)² + (p₂ − y₂)².
 * w feeds two branches, so its gradient is the SUM of what each branch sends back.
 */
export const SHARED = cfg.shared;

export interface SharedRound {
  /** forward, one entry per branch */
  p: [number, number];
  e: [number, number];
  l: [number, number];
  L: number;
  /** backward: ∂L/∂pᵢ = 2eᵢ, and each branch's blame for w = ∂L/∂pᵢ · xᵢ */
  gp: [number, number];
  blame: [number, number];
  /** ∂L/∂w = blame₁ + blame₂ */
  gw: number;
  w2: number;
}

export function computeSharedRound(w: number, x = SHARED.x, y = SHARED.y, lr = SHARED.lr): SharedRound {
  const p: [number, number] = [w * x[0], w * x[1]];
  const e: [number, number] = [p[0] - y[0], p[1] - y[1]];
  const l: [number, number] = [e[0] * e[0], e[1] * e[1]];
  const gp: [number, number] = [2 * e[0], 2 * e[1]];
  const blame: [number, number] = [gp[0] * x[0], gp[1] * x[1]];
  const gw = blame[0] + blame[1];
  return { p, e, l, L: l[0] + l[1], gp, blame, gw, w2: w - lr * gw };
}
