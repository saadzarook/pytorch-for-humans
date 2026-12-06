/**
 * Reshape: one flat run of numbers in memory, read through different shapes.
 * Pure functions (no DOM), checked against torch.reshape in reshape.test.ts (golden.json).
 */
import cfg from './config.json';

export const N = cfg.n;
export const MAX_DIMS = cfg.maxDims;

export type Resolved = { ok: true; shape: number[] } | { ok: false; error: string };

/** "(3, 4)" / "(12,)": how Python prints a shape. */
export function shapeText(shape: number[]): string {
  return shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
}

export function product(shape: number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

/**
 * What torch.reshape does with a requested shape for `n` elements: fill in a
 * single -1, or fail with PyTorch's own error message.
 */
export function resolveShape(req: number[], n = N): Resolved {
  const listed = `[${req.join(', ')}]`;
  let infer = -1;
  for (let i = 0; i < req.length; i++) {
    if (req[i] === -1) {
      if (infer >= 0) return { ok: false, error: 'only one dimension can be inferred' };
      infer = i;
    } else if (req[i] < 0) {
      return { ok: false, error: `invalid shape dimension ${req[i]} at index ${i} of shape ${listed}` };
    }
  }
  const invalid: Resolved = { ok: false, error: `shape '${listed}' is invalid for input of size ${n}` };
  if (infer < 0) return product(req) === n ? { ok: true, shape: [...req] } : invalid;
  const known = product(req.filter((_, i) => i !== infer));
  if (known === 0 || n % known !== 0) return invalid;
  const shape = [...req];
  shape[infer] = n / known;
  return { ok: true, shape };
}

/** How far you move in memory for one step along each dimension. The last is always 1. */
export function strides(shape: number[]): number[] {
  const out = new Array<number>(shape.length).fill(1);
  for (let i = shape.length - 2; i >= 0; i--) out[i] = out[i + 1] * shape[i + 1];
  return out;
}

/** Memory position -> index in `shape` (e.g. 7 in (3, 4) -> [1, 3]). */
export function unravel(offset: number, shape: number[]): number[] {
  const st = strides(shape);
  let rest = offset;
  return st.map((s) => {
    const i = Math.floor(rest / s);
    rest -= i * s;
    return i;
  });
}

/** Index in `shape` -> memory position (e.g. [1, 3] in (3, 4) -> 7). */
export function ravel(index: number[], shape: number[]): number {
  const st = strides(shape);
  return index.reduce((sum, i, k) => sum + i * st[k], 0);
}

/** The numbers 0..n-1 as nested lists of `shape`, the way tensor.tolist() prints them. */
export function nested(shape: number[], n = product(shape)): unknown {
  const build = (dim: number, start: number): unknown => {
    if (dim === shape.length) return start;
    const st = strides(shape)[dim];
    return Array.from({ length: shape[dim] }, (_, i) => build(dim + 1, start + i * st));
  };
  return shape.length === 0 || n === 0 ? [] : build(0, 0);
}

/** "7 = 1 × 4 + 3": the arithmetic that turns an index into a memory position. */
export function formula(offset: number, shape: number[]): string {
  const st = strides(shape);
  const idx = unravel(offset, shape);
  const terms = idx.map((i, k) => (st[k] === 1 ? String(i) : `${i} × ${st[k]}`));
  return `${offset} = ${terms.join(' + ')}`;
}

/**
 * Where each memory position is drawn, in cell units: blocks sit side by side,
 * each block is rows × cols. 1-D shapes are one row; 2-D shapes are one block.
 */
export interface Cell {
  block: number;
  row: number;
  col: number;
}
export function placement(shape: number[]): { blocks: number; rows: number; cols: number; cells: Cell[] } {
  const pad = [...new Array<number>(MAX_DIMS - shape.length).fill(1), ...shape];
  const [blocks, rows, cols] = pad;
  const cells = Array.from({ length: product(shape) }, (_, o) => {
    const [block, row, col] = unravel(o, pad);
    return { block, row, col };
  });
  return { blocks, rows, cols, cells };
}
