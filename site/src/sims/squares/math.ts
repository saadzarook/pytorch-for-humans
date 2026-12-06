/**
 * The squares behind "mean squared error": each point's miss, squared, and which
 * one dominates. The line fitting itself (loss, gradient, exact best fit, one
 * gradient-descent step) is shared with the contour sim.
 * Checked against real torch in squares.test.ts (golden.json).
 */
import cfg from './config.json';
import { lineFit, stepFit, simulate, type Dataset } from '../contour/math';

export { lineFit, stepFit, simulate, type Dataset };

/** The data for a preset: the base minutes, with that preset's changes applied. */
export function presetData(id: string): Dataset {
  const preset = cfg.presets.find((p) => p.id === id);
  const y = [...cfg.y];
  for (const [i, v] of Object.entries((preset?.changes ?? {}) as Record<string, number>)) y[Number(i)] = v;
  return { x: [...cfg.x], y };
}

export interface Squares {
  /** predicted minus actual, per point */
  errors: number[];
  /** errors squared: the area of each square */
  areas: number[];
  /** mean of the areas: the loss */
  loss: number;
  /** index of the biggest square, and its share of the total area (0..1) */
  largestIndex: number;
  largestShare: number;
}

export function squares({ x, y }: Dataset, w: number, b: number): Squares {
  const errors = x.map((xi, i) => w * xi + b - y[i]);
  const areas = errors.map((e) => e * e);
  const total = areas.reduce((s, a) => s + a, 0);
  const largestIndex = areas.indexOf(Math.max(...areas));
  return { errors, areas, loss: total / x.length, largestIndex, largestShare: total > 0 ? areas[largestIndex] / total : 0 };
}
