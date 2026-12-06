import { describe, expect, it } from 'vitest';
import { firstMismatch } from '../kit/testing';
import cfg from './config.json';
import facts from './facts.json';
import golden from './golden.json';
import { matmul, matmulShape, shapeText, terms } from './math';

interface Case {
  a: number[];
  b: number[];
  values_a: number[];
  values_b: number[];
  ok: boolean;
  error?: string;
  shape?: number[];
  values?: number[];
}

describe('matmul vs torch `@` (golden.json)', () => {
  for (const c of golden.cases as Case[]) {
    const name = `${shapeText(c.a)} @ ${shapeText(c.b)}`;
    if (!c.ok) {
      it(`${name}: fails with PyTorch's exact message`, () => {
        expect(matmulShape(c.a, c.b)).toEqual({ ok: false, error: c.error });
      });
      continue;
    }
    it(`${name}: result shape and every cell`, () => {
      expect(matmulShape(c.a, c.b)).toEqual({ ok: true, shape: c.shape });
      const out = matmul({ shape: c.a, values: c.values_a }, { shape: c.b, values: c.values_b });
      expect(firstMismatch(out, c.values)).toBeNull();
    });
  }
});

describe('the live sim logic reproduces the narration facts (facts.json)', () => {
  const preset = (id: string) => cfg.presets.find((p) => p.id === id)!;

  it('the pizza preset is distance × w + b for every delivery', () => {
    const p = preset('pizza');
    expect(firstMismatch(matmul(p.a, p.b), facts.pizzaByHand)).toBeNull();
  });

  it('the broken preset produces the error text the narration quotes', () => {
    const p = preset('bad');
    expect(matmulShape(p.a.shape, p.b.shape)).toEqual({ ok: false, error: facts.badErrorText });
  });

  it('the pairs shown in the arithmetic strip are row i of a with column j of b', () => {
    const p = preset('basic');
    expect(terms(p.a, p.b, 0, 1)).toEqual([[1, 8], [2, 10], [3, 12]]);
    expect(terms(p.a, p.b, 1, 0)).toEqual([[4, 7], [5, 9], [6, 11]]);
  });
});
