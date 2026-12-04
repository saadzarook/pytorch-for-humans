import { describe, expect, it } from 'vitest';
import { close } from '../kit/testing';
import golden from './golden.json';
import facts from './facts.json';
import { computeRound, computeSharedRound } from './math';

describe('backprop vs torch autograd (golden.json)', () => {
  for (const c of golden.cases) {
    it(`w=${c.w}, b=${c.b}: loss, w.grad, b.grad and the update`, () => {
      const r = computeRound(c.w, c.b);
      expect(close(r.L, c.loss)).toBe(true);
      expect(close(r.gw, c.w_grad)).toBe(true);
      expect(close(r.g, c.b_grad)).toBe(true);
      expect(close(r.w2, c.w2)).toBe(true);
      expect(close(r.b2, c.b2)).toBe(true);
    });
  }

  it('the "Skip 10 rounds" sequence matches round by round', () => {
    let { w, b } = golden.rounds[0];
    for (const ref of golden.rounds) {
      const r = computeRound(w, b);
      expect(close(r.L, ref.loss)).toBe(true);
      ({ w2: w, b2: b } = r);
    }
  });
});

describe('"one knob, used twice" vs torch autograd (golden.json)', () => {
  for (const c of golden.shared.cases) {
    it(`w=${c.w}: both branches, their blames, the summed w.grad and the update`, () => {
      const r = computeSharedRound(c.w);
      c.preds.forEach((v, i) => expect(close(r.p[i], v)).toBe(true));
      c.branch_losses.forEach((v, i) => expect(close(r.l[i], v)).toBe(true));
      c.blames.forEach((v, i) => expect(close(r.blame[i], v)).toBe(true));
      expect(close(r.L, c.loss)).toBe(true);
      expect(close(r.gw, c.w_grad)).toBe(true);
      expect(close(r.w2, c.w2)).toBe(true);
    });
  }

  it('the "Skip 10 rounds" sequence matches round by round', () => {
    let w = golden.shared.rounds[0].w;
    for (const ref of golden.shared.rounds) {
      const r = computeSharedRound(w);
      expect(close(r.L, ref.loss)).toBe(true);
      expect(close(r.gw, ref.w_grad)).toBe(true);
      w = r.w2;
    }
  });

  it('reproduces the narration facts: the blames add, and they cancel at the bottom', () => {
    const start = computeSharedRound(golden.shared.rounds[0].w);
    expect(start.blame.map((v) => v.toFixed(2))).toEqual(facts.shared.startBlames);
    expect(start.gw.toFixed(2)).toBe(facts.shared.startGrad);
    const bottom = computeSharedRound(facts.shared.bestW);
    expect(close(bottom.L, facts.shared.minLoss)).toBe(true);
    expect(Math.abs(bottom.gw)).toBeLessThan(1e-9);
  });
});
