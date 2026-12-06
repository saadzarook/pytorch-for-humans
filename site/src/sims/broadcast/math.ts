/**
 * Broadcasting: how PyTorch combines two tensors of different shapes.
 * Pure functions (no DOM), checked against real torch in broadcast.test.ts (golden.json).
 */

/** One column of the right-aligned shape comparison. `null` = that tensor has no such dimension. */
export interface DimCheck {
  a: number | null;
  b: number | null;
  /** Size in the result, or null if the two sizes clash. */
  out: number | null;
  verdict: 'same' | 'stretch-a' | 'stretch-b' | 'clash';
}

export type Broadcast =
  | { ok: true; shape: number[]; dims: DimCheck[] }
  | { ok: false; error: string; dims: DimCheck[]; clashAt: number };

/** "(3, 4)" / "(12,)" / "()": how Python prints a shape. */
export function shapeText(shape: number[]): string {
  return shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
}

export const count = (shape: number[]) => shape.reduce((x, y) => x * y, 1);

/**
 * The broadcasting rule: line the shapes up from the RIGHT; in each column the
 * sizes must be equal, or one of them must be 1 (or missing, which counts as 1).
 * Like PyTorch, the check runs right to left and reports the first clash.
 */
export function broadcast(a: number[], b: number[]): Broadcast {
  const n = Math.max(a.length, b.length);
  const dims: DimCheck[] = [];
  let clashAt = -1;
  for (let i = n - 1; i >= 0; i--) {
    const da = a[i - (n - a.length)] ?? null;
    const db = b[i - (n - b.length)] ?? null;
    const sa = da ?? 1;
    const sb = db ?? 1;
    let check: DimCheck;
    if (sa === sb) check = { a: da, b: db, out: sa, verdict: da === null ? 'stretch-a' : db === null ? 'stretch-b' : 'same' };
    else if (sa === 1) check = { a: da, b: db, out: sb, verdict: 'stretch-a' };
    else if (sb === 1) check = { a: da, b: db, out: sa, verdict: 'stretch-b' };
    else {
      check = { a: da, b: db, out: null, verdict: 'clash' };
      if (clashAt < 0) clashAt = i;
    }
    dims.unshift(check);
  }
  if (clashAt >= 0) {
    const c = dims[clashAt];
    return {
      ok: false,
      error: `The size of tensor a (${c.a}) must match the size of tensor b (${c.b}) at non-singleton dimension ${clashAt}`,
      dims,
      clashAt,
    };
  }
  return { ok: true, shape: dims.map((d) => d.out!), dims };
}

/** Repeat `values` (shape `from`, memory order) until they fill shape `to`. */
export function expand(values: number[], from: number[], to: number[]): number[] {
  const pad = [...new Array<number>(to.length - from.length).fill(1), ...from];
  const strides = pad.map((_, i) => count(pad.slice(i + 1)));
  const toStrides = to.map((_, i) => count(to.slice(i + 1)));
  return Array.from({ length: count(to) }, (_, o) => {
    let src = 0;
    let rest = o;
    for (let k = 0; k < to.length; k++) {
      const idx = Math.floor(rest / toStrides[k]);
      rest -= idx * toStrides[k];
      src += (pad[k] === 1 ? 0 : idx) * strides[k];
    }
    return values[src];
  });
}

export type Op = '+' | '-' | '*';
const APPLY: Record<Op, (x: number, y: number) => number> = { '+': (x, y) => x + y, '-': (x, y) => x - y, '*': (x, y) => x * y };

export interface Operand {
  shape: number[];
  values: number[];
}

/** a op b with broadcasting: the result, plus both operands stretched to the result's shape. */
export function combine(a: Operand, b: Operand, op: Op) {
  const r = broadcast(a.shape, b.shape);
  if (!r.ok) return r;
  const ea = expand(a.values, a.shape, r.shape);
  const eb = expand(b.values, b.shape, r.shape);
  return { ...r, a: ea, b: eb, values: ea.map((x, i) => APPLY[op](x, eb[i])) };
}
