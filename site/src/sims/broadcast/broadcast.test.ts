import { describe, expect, it } from 'vitest';
import { firstMismatch } from '../kit/testing';
import cfg from './config.json';
import facts from './facts.json';
import golden from './golden.json';
import { broadcast, combine, shapeText, type Op } from './math';

interface Case {
  a: number[];
  b: number[];
  op: string;
  ok: boolean;
  error?: string;
  shape?: number[];
  values?: number[];
  aExpanded?: number[];
  bExpanded?: number[];
  values_a: number[];
  values_b: number[];
}

describe('broadcasting vs real torch (golden.json)', () => {
  for (const c of golden.cases as Case[]) {
    const name = `${shapeText(c.a)} ${c.op} ${shapeText(c.b)}`;
    if (!c.ok) {
      it(`${name}: fails with PyTorch's exact message`, () => {
        const r = broadcast(c.a, c.b);
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.error).toBe(c.error);
      });
      continue;
    }
    it(`${name}: result shape, both stretched operands and every value`, () => {
      const r = combine({ shape: c.a, values: c.values_a }, { shape: c.b, values: c.values_b }, c.op as Op);
      expect(r.ok).toBe(true);
      if (!r.ok) return;
      expect(r.shape).toEqual(c.shape);
      expect(firstMismatch(r.a, c.aExpanded)).toBeNull();
      expect(firstMismatch(r.b, c.bExpanded)).toBeNull();
      expect(firstMismatch(r.values, c.values)).toBeNull();
    });
  }
});

describe('the live sim logic reproduces the narration facts (facts.json)', () => {
  it('the trap preset silently makes 9 numbers out of 3 and 3', () => {
    const p = cfg.presets.find((x) => x.id === 'trap')!;
    const r = combine(p.a, p.b, p.op as Op);
    expect(r.ok && r.values.length).toBe(facts.trapGot.count);
  });

  it('the broken preset produces the error text the narration quotes', () => {
    const p = cfg.presets.find((x) => x.id === 'bad')!;
    const r = broadcast(p.a.shape, p.b.shape);
    expect(!r.ok && r.error).toBe(facts.badErrorText);
  });

  it('verdicts say which side stretches', () => {
    expect(broadcast([2, 3], [3]).dims.map((d) => d.verdict)).toEqual(['stretch-b', 'same']);
    expect(broadcast([3, 1], [1, 4]).dims.map((d) => d.verdict)).toEqual(['stretch-b', 'stretch-a']);
    expect(broadcast([2, 3], [2]).dims.map((d) => d.verdict)).toEqual(['stretch-b', 'clash']);
  });
});
