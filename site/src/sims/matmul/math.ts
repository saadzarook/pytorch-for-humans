/**
 * Matrix multiplication of two 2-D tensors: every cell of the result is one row
 * of `a` times one column of `b`, added up.
 * Pure functions (no DOM), checked against torch's `@` in matmul.test.ts (golden.json).
 */

export interface Matrix {
  /** [rows, cols] */
  shape: number[];
  /** row by row */
  values: number[];
}

export type MatmulShape = { ok: true; shape: [number, number] } | { ok: false; error: string };

export const shapeText = (shape: number[]) => `(${shape.join(', ')})`;

/** (n, k) @ (k, m) -> (n, m). The inner sizes must match, or PyTorch refuses with this message. */
export function matmulShape(a: number[], b: number[]): MatmulShape {
  if (a[1] !== b[0]) return { ok: false, error: `mat1 and mat2 shapes cannot be multiplied (${a[0]}x${a[1]} and ${b[0]}x${b[1]})` };
  return { ok: true, shape: [a[0], b[1]] };
}

/** The pairs multiplied for result cell [i, j]: row i of a, column j of b. */
export function terms(a: Matrix, b: Matrix, i: number, j: number): [number, number][] {
  const k = a.shape[1];
  return Array.from({ length: k }, (_, t) => [a.values[i * k + t], b.values[t * b.shape[1] + j]] as [number, number]);
}

export const cell = (a: Matrix, b: Matrix, i: number, j: number) => terms(a, b, i, j).reduce((sum, [x, y]) => sum + x * y, 0);

/** a @ b, row by row. Only call when matmulShape says ok. */
export function matmul(a: Matrix, b: Matrix): number[] {
  const out: number[] = [];
  for (let i = 0; i < a.shape[0]; i++) for (let j = 0; j < b.shape[1]; j++) out.push(cell(a, b, i, j));
  return out;
}
