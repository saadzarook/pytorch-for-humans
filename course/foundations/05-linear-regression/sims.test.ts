/**
 * Parity: the "after scaling" contour sim on this lesson's page must behave exactly as
 * facts.json (computed in Python by facts.py) says, because the lesson's prose quotes those facts.
 */
import { describe, expect, it } from 'vitest';
import { lineFit, simulate } from '../../../site/src/sims/contour/math';
import data from './data.json';
import facts from './facts.json';

describe('scaled contour sim reproduces facts.json', () => {
  const fit = lineFit({ x: facts.scaled.x, y: data.delivery.y });
  const cfg = data.scaledContour;

  for (const p of cfg.presets) {
    const outcome = (facts.presetOutcomes as Record<string, string>)[p.id];
    it(`${p.label} (lr ${p.lr}): ${outcome}`, () => {
      const out = simulate(fit, p.lr, cfg.start, cfg.maxSteps);
      expect(`${out.kind} after ${out.steps} steps`).toBe(outcome);
    });
  }

  it(`best fit on the rescaled data ≈ ${facts.scaled.bestB} min + ${facts.scaled.bestW} min per spread`, () => {
    expect(fit.best.w.toFixed(2)).toBe(facts.scaled.bestW);
    expect(fit.best.b.toFixed(2)).toBe(facts.scaled.bestB);
  });

  it('the start and the best line are inside the map the sim draws', () => {
    const inside = (v: number, [lo, hi]: number[]) => v > lo && v < hi;
    expect(inside(cfg.start.w, cfg.view.w) && inside(cfg.start.b, cfg.view.b)).toBe(true);
    expect(inside(fit.best.w, cfg.view.w) && inside(fit.best.b, cfg.view.b)).toBe(true);
  });
});
