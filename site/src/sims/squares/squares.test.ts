import { describe, expect, it } from 'vitest';
import { close, firstMismatch } from '../kit/testing';
import cfg from './config.json';
import facts from './facts.json';
import golden from './golden.json';
import { lineFit, presetData, simulate, squares, stepFit } from './math';

interface Ref {
  best: { w: number; b: number; loss: number; errors: number[]; largestIndex: number; largestShare: number };
  states: { w: number; b: number; loss: number }[];
}

describe('squares vs real torch (golden.json)', () => {
  for (const [id, ref] of Object.entries(golden as Record<string, Ref>)) {
    const data = presetData(id);
    const fit = lineFit(data);

    it(`${id}: the exact best line, its loss and every miss match torch.linalg.lstsq`, () => {
      // lstsq solves in float64 with a different algorithm: agree to 1e-6 relative, as everywhere else.
      expect(close(fit.best.w, ref.best.w)).toBe(true);
      expect(close(fit.best.b, ref.best.b)).toBe(true);
      const sq = squares(data, ref.best.w, ref.best.b);
      expect(close(sq.loss, ref.best.loss)).toBe(true);
      expect(firstMismatch(sq.errors, ref.best.errors)).toBeNull();
      expect(sq.largestIndex).toBe(ref.best.largestIndex);
      expect(close(sq.largestShare, ref.best.largestShare)).toBe(true);
    });

    it(`${id}: each of ${ref.states.length - 1} gradient-descent steps from torch.optim.SGD's exact state`, () => {
      for (let i = 0; i + 1 < ref.states.length; i++) {
        const s = ref.states[i];
        expect(close(fit.mse(s.w, s.b), s.loss)).toBe(true);
        const r = stepFit(fit, s.w, s.b, cfg.lr, i + 1, cfg.maxSteps);
        expect(firstMismatch([r.w, r.b], [ref.states[i + 1].w, ref.states[i + 1].b])).toBeNull();
      }
    });
  }
});

describe('the live sim logic reproduces the narration facts (facts.json)', () => {
  for (const [id, f] of Object.entries(facts.presets)) {
    it(`${id}: ${f.run.kind} after ${f.run.steps} steps, on the best line`, () => {
      const data = presetData(id);
      const out = simulate(lineFit(data), cfg.lr, cfg.start, cfg.maxSteps);
      expect({ kind: out.kind, steps: out.steps }).toEqual({ kind: f.run.kind, steps: f.run.steps });
      expect(Math.round(squares(data, f.best.w, f.best.b).largestShare * 100).toString()).toBe(f.largestSharePercent);
    });
  }
});
