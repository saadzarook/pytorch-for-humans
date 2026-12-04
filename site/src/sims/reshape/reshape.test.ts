import { describe, expect, it } from 'vitest';
import cfg from './config.json';
import facts from './facts.json';
import golden from './golden.json';
import { formula, nested, placement, ravel, resolveShape, shapeText, strides, unravel } from './math';

interface Case {
  requested: number[];
  ok: boolean;
  error?: string;
  resolved?: number[];
  nested?: unknown;
  strides?: number[];
  indices?: number[][];
}

describe('reshape vs torch.reshape (golden.json)', () => {
  for (const c of golden.cases as Case[]) {
    const name = shapeText(c.requested);
    if (!c.ok) {
      it(`${name}: fails with PyTorch's exact message`, () => {
        expect(resolveShape(c.requested, golden.n)).toEqual({ ok: false, error: c.error });
      });
      continue;
    }
    it(`${name}: resolved shape, layout, strides and every index`, () => {
      const r = resolveShape(c.requested, golden.n);
      expect(r).toEqual({ ok: true, shape: c.resolved });
      const shape = c.resolved!;
      expect(nested(shape)).toEqual(c.nested);
      expect(strides(shape)).toEqual(c.strides);
      c.indices!.forEach((idx, offset) => {
        expect(unravel(offset, shape)).toEqual(idx);
        expect(ravel(idx, shape)).toBe(offset);
      });
    });
  }
});

describe('the live sim logic reproduces the narration facts (facts.json)', () => {
  it('the -1 preset is filled in the way PyTorch fills it', () => {
    const infer = cfg.presets.find((p) => p.id === 'infer')!;
    expect(resolveShape(infer.shape)).toEqual({ ok: true, shape: facts.inferred });
  });

  it('the broken preset produces the error text the narration quotes', () => {
    const bad = cfg.presets.find((p) => p.id === 'bad')!;
    expect(resolveShape(bad.shape)).toEqual({ ok: false, error: facts.badErrorText });
  });

  it('every drawable shape places each number exactly once, in reading order', () => {
    for (const c of facts.valid.filter((v) => v.resolved.length <= cfg.maxDims)) {
      const { blocks, rows, cols, cells } = placement(c.resolved);
      expect(blocks * rows * cols).toBe(facts.n);
      const order = cells.map((p) => (p.block * rows + p.row) * cols + p.col);
      expect(order).toEqual(facts.base);
    }
  });

  it('the index arithmetic shown in the narrator adds up', () => {
    expect(formula(7, [3, 4])).toBe('7 = 1 × 4 + 3');
    expect(formula(7, [2, 2, 3])).toBe('7 = 1 × 6 + 0 × 3 + 1');
    expect(formula(7, [12])).toBe('7 = 7');
  });
});
