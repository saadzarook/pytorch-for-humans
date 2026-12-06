/**
 * The squares behind "mean squared error". Every delivery's miss is drawn as a
 * square (side = the miss, area = the miss squared); the loss is their average
 * area. Play lets gradient descent shrink the squares. Drag a point (or use the
 * buttons) to change the data and watch the best line follow, especially when
 * one delivery goes badly wrong.
 * Maths checked against real torch (squares.test.ts).
 */
import cfg from './config.json';
import facts from './facts.json';
import { lineFit, presetData, squares, stepFit, type Dataset } from './math';
import type { OutcomeKind } from '../contour/math';
import { dot, fitCanvas, label, onResize, scale, type Surface } from '../kit/canvas';
import { bindPresets } from '../kit/controls';
import { wireRunControls } from '../kit/dom';
import { EventLog } from '../kit/eventLog';
import { fmt } from '../kit/format';
import { Narrator } from '../kit/narrator';
import { onThemeChange, readColors, type SimColors } from '../kit/theme';
import { part, type MountFn } from '../kit/types';

const PAD = { l: 40, r: 12, t: 12, b: 34 };
const pct = (v: number) => `${Math.round(v * 100)}%`;
const f1 = (v: number) => fmt(v, 1);

export const mount: MountFn = (root) => {
  const canvas = part<HTMLCanvasElement>(root, 'stage');
  const narr = new Narrator(part(root, 'narrator'));
  const log = new EventLog(part<HTMLUListElement>(root, 'log'));
  const readout = part(root, 'readout');
  const normalBest = facts.presets.normal.best;

  let data: Dataset = presetData('normal');
  let fit = lineFit(data);
  let w = cfg.start.w;
  let b = cfg.start.b;
  let steps = 0;
  let end: OutcomeKind | null = null;
  let selected = 0;
  let dragging = -1;
  let dominated = false;
  let C: SimColors = readColors();
  let surf!: Surface;

  const scales = () => ({
    x: scale(cfg.view.x[0], cfg.view.x[1], PAD.l, surf.width - PAD.r),
    y: scale(cfg.view.y[0], cfg.view.y[1], surf.height - PAD.b, PAD.t),
  });

  function draw() {
    const { ctx, width, height } = surf;
    const { x, y } = scales();
    const mono = `11px ${C.fontMono}`;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = C.surface;
    ctx.fillRect(0, 0, width, height);
    // Axes
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = C.textMuted;
    ctx.font = mono;
    for (let v = cfg.view.y[0]; v <= cfg.view.y[1]; v += 10) {
      ctx.beginPath();
      ctx.moveTo(PAD.l, Math.round(y(v)) + 0.5);
      ctx.lineTo(width - PAD.r, Math.round(y(v)) + 0.5);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(String(v), PAD.l - 6, y(v) + 4);
    }
    ctx.textAlign = 'center';
    for (let v = cfg.view.x[0]; v <= cfg.view.x[1]; v++) ctx.fillText(String(v), x(v), height - PAD.b + 14);
    ctx.font = `12px ${C.fontSans}`;
    ctx.fillText('distance (km) →', (PAD.l + width - PAD.r) / 2, height - 4);
    ctx.save();
    ctx.translate(11, (PAD.t + height - PAD.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('minutes', 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.l, PAD.t, width - PAD.l - PAD.r, height - PAD.t - PAD.b);
    ctx.clip();
    const sq = squares(data, w, b);
    // The squares: side = the miss, in the same pixels-per-minute as the y axis.
    data.x.forEach((xi, i) => {
      const side = Math.abs(y(data.y[i]) - y(w * xi + b));
      const top = Math.min(y(data.y[i]), y(w * xi + b));
      const big = i === sq.largestIndex;
      ctx.globalAlpha = big ? 0.3 : 0.14;
      ctx.fillStyle = big ? C.amber : C.curve;
      ctx.fillRect(x(xi), top, side, side);
      ctx.globalAlpha = big ? 0.9 : 0.45;
      ctx.strokeStyle = big ? C.amber : C.curve;
      ctx.lineWidth = big ? 2 : 1;
      ctx.strokeRect(x(xi), top, side, side);
    });
    ctx.globalAlpha = 1;
    // The best possible line for the current data (dashed), and your line.
    const line = (lw: number, lb: number) => {
      ctx.beginPath();
      ctx.moveTo(x(cfg.view.x[0]), y(lw * cfg.view.x[0] + lb));
      ctx.lineTo(x(cfg.view.x[1]), y(lw * cfg.view.x[1] + lb));
      ctx.stroke();
    };
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = C.tangent;
    ctx.lineWidth = 1.5;
    line(fit.best.w, fit.best.b);
    ctx.setLineDash([]);
    ctx.strokeStyle = C.mark;
    ctx.lineWidth = 2.5;
    line(w, b);
    ctx.restore();

    data.x.forEach((xi, i) => {
      if (i === selected) {
        ctx.beginPath();
        ctx.arc(x(xi), y(data.y[i]), 10, 0, Math.PI * 2);
        ctx.strokeStyle = C.amber;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      dot(ctx, x(xi), y(data.y[i]), 5, C.point, C.surface);
    });
    // Labels where the eye already is.
    label(ctx, 'best possible line', x(3.05), y(fit.best.w * 3.05 + fit.best.b) + 14, C.textMuted, C.surface, mono);
    label(ctx, 'your line', x(0.25), y(w * 0.25 + b) - 12, C.mark, C.surface, mono);
    const li = sq.largestIndex;
    if (sq.loss > 0.01) {
      // Keep the label on the canvas: flip it to the left of points near the right edge.
      const right = x(data.x[li]) > width * 0.55;
      label(ctx, `biggest square: ${pct(sq.largestShare)} of the loss`, x(data.x[li]) + (right ? -8 : 8), Math.min(y(data.y[li]), y(w * data.x[li] + b)) - 9, C.amber, C.surface, mono, right ? 'right' : 'left');
    }
  }

  function texts() {
    const sq = squares(data, w, b);
    readout.textContent = `step ${steps} · w = ${fmt(w, 2)} · b = ${fmt(b, 2)} · loss (average square) = ${fmt(sq.loss, 2)}`;
  }

  function narrate() {
    const sq = squares(data, w, b);
    const i = sq.largestIndex;
    const miss = Math.abs(sq.errors[i]);
    const biggest = `The biggest square belongs to the delivery at ${data.x[i]} km: a miss of ${f1(miss)} minutes costs ${f1(miss)}² = ${fmt(sq.areas[i], 1)}, which is ${pct(sq.largestShare)} of the total.`;
    if (end === 'converged') {
      const best = squares(data, fit.best.w, fit.best.b);
      const moved =
        Math.abs(fit.best.w - normalBest.w) > 0.05 || Math.abs(fit.best.b - normalBest.b) > 0.05
          ? ` In a normal week the best line is ${f1(normalBest.b)} min + ${f1(normalBest.w)} min per km. One changed delivery moved it this far, and that one delivery is ${pct(best.largestShare)} of the loss on its own.`
          : '';
      return narr.set(`Step ${steps} · converged`, `🎯 On the best line after ${steps} steps`, `Gradient descent landed on the dashed line: <b>${f1(b)} min + ${f1(w)} min per km</b>. No other line makes the average square smaller than ${fmt(best.loss, 2)}.${moved}`);
    }
    if (end === 'gave up') return narr.set(`Step ${steps} · out of time`, '⏱️ Still getting there', 'Press Play again to keep going.');
    if (steps === 0)
      return narr.set(
        'Ready',
        'Every miss is a square',
        `Each dot is a delivery. The red line is your current guess (it starts flat, at zero). For every delivery, the gap between the dot and the line is its <b>miss</b>, and the square drawn on that gap has area miss². The <b>loss</b> is the average area of the ${data.x.length} squares. Press <b>Play</b> to let gradient descent shrink them, or drag a dot to change the data.`,
      );
    narr.set(`Step ${steps}`, 'Shrinking the squares', `Loss = average square = <b>${fmt(sq.loss, 2)}</b>. ${biggest}`);
  }

  function restart() {
    w = cfg.start.w;
    b = cfg.start.b;
    steps = 0;
    end = null;
  }

  /** The data changed: refit the dashed line and say what happened. */
  function dataChanged(i: number, how: string) {
    fit = lineFit(data);
    end = null;
    const best = squares(data, fit.best.w, fit.best.b);
    narr.set(
      'Data changed',
      `The ${data.x[i]} km delivery now took ${f1(data.y[i])} minutes`,
      `${how} The dashed best line moved to <b>${f1(fit.best.b)} min + ${f1(fit.best.w)} min per km</b>. Squaring makes big misses count far more than small ones: a miss twice as big costs four times as much. So the line bends towards whichever delivery is furthest off. Press <b>Play</b> to let your line follow.`,
    );
    if (best.largestShare > 0.5 && !dominated) {
      dominated = true;
      log.add(`step ${steps}`, `<b>One delivery dominates</b>: even on the best line, the ${data.x[best.largestIndex]} km delivery is ${pct(best.largestShare)} of the loss.`);
    }
    if (best.largestShare <= 0.5) dominated = false;
    texts();
    loop.redraw();
  }

  const { loop, cleanup } = wireRunControls(root, {
    rates: cfg.rates,
    speed: 'slow',
    step: () => {
      if (end === 'converged') return false;
      const r = stepFit(fit, w, b, cfg.lr, steps + 1, steps + cfg.maxSteps);
      w = r.w;
      b = r.b;
      steps++;
      end = r.end;
      if (end === 'converged') log.add(`step ${steps}`, `🎯 <b>Converged</b> on the best line: ${f1(b)} min + ${f1(w)} min per km.`);
      texts();
      narrate();
      return !end;
    },
    render: () => draw(),
    beforePlay: () => {
      if (end === 'converged') restart();
    },
    beforeStep: () => {
      if (end === 'converged') restart();
    },
    onReset: () => {
      data = presetData('normal');
      fit = lineFit(data);
      restart();
      selected = 0;
      dominated = false;
      log.clear();
      presets.clearPressed();
      texts();
      narrate();
      loop.redraw();
    },
  });

  const presets = bindPresets(part(root, 'weeks'), cfg.presets, (p) => {
    loop.pause();
    data = presetData(p.id);
    fit = lineFit(data);
    const changed = Object.keys(p.changes).map(Number);
    if (changed.length === 0) {
      restart();
      dominated = false;
      log.add(`step ${steps}`, '<b>A normal week</b>: back to the original deliveries.');
      texts();
      narrate();
      loop.redraw();
      return;
    }
    selected = changed[0];
    log.add(`step ${steps}`, `<b>${p.label}</b>: the ${data.x[selected]} km delivery took ${data.y[selected]} minutes.`);
    dataChanged(selected, 'One delivery went badly wrong.');
  });

  // ---- changing the data: drag a dot, or use the buttons (keyboard-friendly).
  const clampY = (v: number) => Math.max(cfg.view.y[0] + 1, Math.min(cfg.view.y[1] - 1, v));
  function setY(i: number, v: number, how: string) {
    data.y[i] = Math.round(clampY(v) * 10) / 10;
    presets.clearPressed();
    dataChanged(i, how);
  }
  part(root, 'pick').addEventListener('click', () => {
    selected = (selected + 1) % data.x.length;
    narr.set('Point selected', `The ${data.x[selected]} km delivery (${f1(data.y[selected])} minutes)`, 'The ringed dot is selected. Use <b>▲ later</b> and <b>▼ earlier</b> to move it, or drag it.');
    loop.redraw();
  });
  part(root, 'later').addEventListener('click', () => setY(selected, data.y[selected] + cfg.nudge, `You made it ${cfg.nudge} minutes later.`));
  part(root, 'earlier').addEventListener('click', () => setY(selected, data.y[selected] - cfg.nudge, `You made it ${cfg.nudge} minutes earlier.`));

  const pointAt = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    const { x, y } = scales();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    let best = -1;
    let bestD = 24; // pixels: generous, for fingers
    data.x.forEach((xi, i) => {
      const d = Math.hypot(x(xi) - px, y(data.y[i]) - py);
      if (d < bestD) [best, bestD] = [i, d];
    });
    return { index: best, value: y.invert(py) };
  };
  canvas.addEventListener('pointerdown', (e) => {
    const hit = pointAt(e);
    if (hit.index < 0) return;
    loop.pause();
    dragging = selected = hit.index;
    canvas.setPointerCapture(e.pointerId);
    e.preventDefault();
    loop.redraw();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (dragging < 0) return;
    data.y[dragging] = Math.round(clampY(pointAt(e).value) * 10) / 10;
    fit = lineFit(data);
    end = null;
    texts();
    loop.redraw();
  });
  const drop = () => {
    if (dragging < 0) return;
    const i = dragging;
    dragging = -1;
    presets.clearPressed();
    dataChanged(i, 'You dragged it.');
  };
  canvas.addEventListener('pointerup', drop);
  canvas.addEventListener('pointercancel', drop);

  const resize = () => {
    surf = fitCanvas(canvas, 1.5, 380);
  };
  resize();
  texts();
  narrate();
  draw();
  const stopResize = onResize(part(root, 'box'), () => {
    resize();
    loop.redraw();
  });
  const stopTheme = onThemeChange(() => {
    C = readColors();
    loop.redraw();
  });

  return {
    destroy() {
      cleanup();
      stopResize();
      stopTheme();
    },
  };
};
