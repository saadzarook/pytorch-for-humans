/**
 * Stretch to fit: broadcasting, one narrated stage at a time.
 * Meet the two tensors -> line their shapes up from the right -> compare each
 * pair of sizes -> stretch (ghost cells) -> combine cell by cell.
 * Maths and error text checked against real torch (broadcast.test.ts).
 */
import cfg from './config.json';
import { broadcast, combine, count, shapeText, type DimCheck, type Op, type Operand } from './math';
import { bindPresets } from '../kit/controls';
import { bindKeys } from '../kit/keyboard';
import { Narrator } from '../kit/narrator';
import { Stepper } from '../kit/stepper';
import { part, type MountFn } from '../kit/types';

const NS = 'http://www.w3.org/2000/svg';
const CELL = 38;
const GRID = { y: 150, xs: [24, 236, 448], w: 4 * CELL };
const TABLE = { label: 24, col0: 250, colW: 80, ya: 26, yb: 48, yr: 74, yv: 96 };
const OP_TEXT: Record<string, string> = { '+': '+', '-': '−', '*': '×' };

interface Preset {
  id: string;
  label: string;
  op: string;
  a: Operand;
  b: Operand;
}

/** Shape as [rows, cols] for drawing (this sim draws up to 2 dimensions). */
const rc = (shape: number[]): [number, number] => (shape.length === 0 ? [1, 1] : shape.length === 1 ? [1, shape[0]] : [shape[0], shape[1]]);
const num = (v: number) => String(v);

function verdictLine(d: DimCheck): string {
  const sa = d.a === null ? 'nothing' : String(d.a);
  const sb = d.b === null ? 'nothing' : String(d.b);
  if (d.verdict === 'clash') return `<b>${sa}</b> and <b>${sb}</b>: different, and neither is 1. ✕`;
  if (d.verdict === 'same') return `<b>${sa}</b> and <b>${sb}</b>: equal, fine.`;
  const [who, small] = d.verdict === 'stretch-a' ? ['a', d.a] : ['b', d.b];
  return small === null
    ? `<b>${sa}</b> and <b>${sb}</b>: a missing size counts as 1, so <code>${who}</code> stretches to ${d.out}.`
    : `<b>${sa}</b> and <b>${sb}</b>: the 1 stretches, so <code>${who}</code> becomes ${d.out} here.`;
}

export const mount: MountFn = (root) => {
  const svg = part<SVGSVGElement>(root, 'stage');
  const narr = new Narrator(part(root, 'narrator'));
  const readout = part(root, 'readout');
  const presetsList = cfg.presets as Preset[];

  const el = <K extends keyof SVGElementTagNameMap>(tag: K, at: Record<string, string | number>, parent: Element = svg) => {
    const e = document.createElementNS(NS, tag);
    for (const k in at) e.setAttribute(k, String(at[k]));
    parent.appendChild(e);
    return e;
  };
  const text = (s: string, at: Record<string, string | number>, parent: Element = svg) => {
    const t = el('text', at, parent);
    t.textContent = s;
    return t;
  };

  let preset = presetsList[1];
  let stage = 0;

  const info = () => {
    const b = broadcast(preset.a.shape, preset.b.shape);
    const full = combine(preset.a, preset.b, preset.op as Op);
    return { b, full, stages: b.ok ? 5 : 4 };
  };

  function drawTable(dims: DimCheck[], ok: boolean, resultShape: number[] | null) {
    const g = el('g', { class: 'table' });
    text(`a  ${shapeText(preset.a.shape)}`, { class: 'row', x: TABLE.label, y: TABLE.ya }, g);
    text(`b  ${shapeText(preset.b.shape)}`, { class: 'row', x: TABLE.label, y: TABLE.yb }, g);
    if (stage < 1) return;
    text('← lined up from the right', { class: 'hint', x: TABLE.col0 + (dims.length - 1) * TABLE.colW + 50, y: TABLE.ya }, g);
    dims.forEach((d, i) => {
      const x = TABLE.col0 + i * TABLE.colW;
      // A missing size is shown as a faint 1 once we are comparing.
      const cellText = (v: number | null) => (v === null ? (stage >= 2 ? '1' : '·') : String(v));
      text(cellText(d.a), { class: d.a === null ? 'size missing' : 'size', x, y: TABLE.ya }, g);
      text(cellText(d.b), { class: d.b === null ? 'size missing' : 'size', x, y: TABLE.yb }, g);
      if (stage >= 2) {
        const mark = d.verdict === 'clash' ? `✕ ${d.a} ≠ ${d.b}` : d.verdict === 'same' ? '✓ same' : `✓ 1 → ${d.out}`;
        text(d.out === null ? '?' : String(d.out), { class: d.verdict === 'clash' ? 'size bad' : 'size out', x, y: TABLE.yr }, g);
        text(mark, { class: d.verdict === 'clash' ? 'mark bad' : 'mark', x, y: TABLE.yv }, g);
      }
    });
    if (stage >= 2) {
      el('line', { class: 'rule', x1: TABLE.label, x2: TABLE.col0 + (dims.length - 1) * TABLE.colW + 40, y1: TABLE.yb + 10, y2: TABLE.yb + 10 }, g);
      text(ok && resultShape ? `result  ${shapeText(resultShape)}` : 'result  ✕ no shape fits', { class: ok ? 'row' : 'row bad', x: TABLE.label, y: TABLE.yr }, g);
    }
  }

  function drawGrid(k: number, caption: string, shape: number[], values: number[] | null, real: [number, number], showGhosts: boolean, focus: [number, number] | null) {
    const g = el('g', { class: 'grid' });
    const [rows, cols] = rc(shape);
    const x0 = GRID.xs[k];
    text(caption, { class: 'cap', x: x0, y: GRID.y - 12 }, g);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        const isReal = r < real[0] && c < real[1];
        if (!isReal && !showGhosts) continue;
        const cg = el('g', { class: `cell${isReal ? '' : ' ghost'}${focus && focus[0] === r && focus[1] === c ? ' on' : ''}` }, g);
        el('rect', { x: x0 + c * CELL + 1, y: GRID.y + r * CELL + 1, width: CELL - 2, height: CELL - 2, rx: 4 }, cg);
        text(values ? num(values[r * cols + c]) : '?', { class: 'num', x: x0 + c * CELL + CELL / 2, y: GRID.y + r * CELL + CELL / 2 }, cg);
      }
    return rows;
  }

  function render() {
    const { b, full, stages } = info();
    svg.replaceChildren();
    const ok = b.ok;
    const resultShape = b.ok ? b.shape : null;
    drawTable(b.dims, ok, resultShape);

    const failing = !ok && stage >= 2;
    svg.classList.toggle('err', failing);
    const stretched = ok && stage >= 3;
    const done = ok && stage >= 4;
    // Until the stretch, each tensor is drawn in its own shape; after it, in the result's shape.
    const aReal = rc(preset.a.shape);
    const bReal = rc(preset.b.shape);
    const [R, C] = resultShape ? rc(resultShape) : [1, 1];
    const focus: [number, number] | null = done ? [R - 1, C - 1] : null;
    const fullOk = full.ok ? full : null;
    const rowsA = drawGrid(0, `a  ${shapeText(preset.a.shape)}${stretched && count(preset.a.shape) !== R * C ? ` → ${shapeText(resultShape!)}` : ''}`, stretched ? resultShape! : preset.a.shape, stretched ? fullOk!.a : preset.a.values, aReal, stretched, focus);
    const rowsB = drawGrid(1, `b  ${shapeText(preset.b.shape)}${stretched && count(preset.b.shape) !== R * C ? ` → ${shapeText(resultShape!)}` : ''}`, stretched ? resultShape! : preset.b.shape, stretched ? fullOk!.b : preset.b.values, bReal, stretched, focus);
    const midY = GRID.y + (Math.max(rowsA, rowsB) * CELL) / 2;
    text(OP_TEXT[preset.op], { class: 'op', x: (GRID.xs[0] + GRID.w + GRID.xs[1]) / 2, y: midY });
    if (ok && stage >= 2) {
      text('=', { class: 'op', x: (GRID.xs[1] + GRID.w + GRID.xs[2]) / 2, y: midY });
      drawGrid(2, `a ${OP_TEXT[preset.op]} b  ${shapeText(resultShape!)}`, resultShape!, done ? fullOk!.values : null, [R, C], false, focus);
    }
    if (stretched) text('faded cells are ghosts: reused values, no extra memory', { class: 'hint', x: GRID.xs[0], y: GRID.y + R * CELL + 22 });

    // ---- narration
    const opWord = OP_TEXT[preset.op];
    const aS = shapeText(preset.a.shape);
    const bS = shapeText(preset.b.shape);
    if (stage === 0) {
      narr.set('Step 1 · meet the tensors', `${aS} ${opWord} ${bS}`, `Two tensors with <b>different shapes</b>: <code>a</code> is ${aS} (${count(preset.a.shape)} ${count(preset.a.shape) === 1 ? 'number' : 'numbers'}) and <code>b</code> is ${bS} (${count(preset.b.shape)}). Cell-by-cell maths needs the shapes to match. Can PyTorch make them match? It follows one rule, and never guesses.`);
    } else if (stage === 1) {
      narr.set('Step 2 · line up the shapes', 'Start from the right', `Write the two shapes one above the other, <b>lined up at the right-hand end</b>, like adding numbers on paper. ${preset.a.shape.length === preset.b.shape.length ? 'These two have the same number of dimensions, so nothing is missing.' : 'The shorter shape has nothing in the left-hand column(s). That gap is marked with a dot.'}`);
    } else if (stage === 2) {
      const lines = [...b.dims].reverse().map((d, i) => `${i === 0 ? 'Rightmost' : 'Next'} column: ${verdictLine(d)}`);
      const verdict = b.ok
        ? `Every column passes, so the result has shape <code>${shapeText(b.shape)}</code>.`
        : 'One column fails, so there is no result. The rule is strict: sizes must be equal, or one of them must be 1.';
      narr.set('Step 3 · compare each column', b.ok ? 'Equal, or one of them is 1' : 'A clash', `${lines.join('<br>')}<br>${verdict}`);
    } else if (!b.ok) {
      narr.set('Error', 'PyTorch refuses', `<code>RuntimeError: ${b.error}</code><br>"Non-singleton" means "not 1". The sizes ${b.dims[b.clashAt].a} and ${b.dims[b.clashAt].b} differ and neither is 1, so there is no sensible way to stretch one onto the other. The fix is to make your intention explicit: give <code>b</code> the shape (2, 1) if you meant "one number per row".`);
    } else if (stage === 3) {
      const who = [
        count(preset.a.shape) !== count(b.shape) ? `<code>a</code> from ${aS} to ${shapeText(b.shape)}` : '',
        count(preset.b.shape) !== count(b.shape) ? `<code>b</code> from ${bS} to ${shapeText(b.shape)}` : '',
      ].filter(Boolean);
      narr.set('Step 4 · stretch', who.length === 2 ? 'Both stretch' : 'The smaller one stretches', `PyTorch stretches ${who.join(' and ')}, by <b>reusing</b> the values it already has along every dimension of size 1. Nothing is copied: the faded cells are ghosts that point back at the real ones. Now both sides have the same shape.`);
    } else {
      const i = R * C - 1;
      const extra =
        preset.id === 'trap'
          ? ` <b>But look at what happened.</b> You had 3 numbers and 3 numbers, and probably wanted 3 differences. You got ${R * C}: every <code>a</code> against every <code>b</code>. No error, no warning. If this were a loss, its mean would now be wrong.`
          : '';
      narr.set('Step 5 · combine', 'Now it is plain cell-by-cell maths', `Same shapes, so each cell of the result is just <code>a ${opWord} b</code> for that cell. The highlighted one: ${num(fullOk!.a[i])} ${opWord} ${num(fullOk!.b[i])} = <b>${num(fullOk!.values[i])}</b>.${extra}`);
    }
    readout.innerHTML = `<span>a ${aS}</span><span>b ${bS}</span>` + (stage >= 2 ? `<span>result ${b.ok ? shapeText(b.shape) : '✕ shapes clash'}</span>` : '');
    return stages;
  }

  const stepper = new Stepper({
    root: part(root, 'stepper'),
    next: () => {
      const { stages } = info();
      stage = stage < stages - 1 ? stage + 1 : 0;
      render();
    },
    back: () => {
      stage--;
      render();
    },
    canBack: () => stage > 0,
    progress: () => `step ${stage + 1} of ${info().stages}`,
    nextLabel: () => (stage === info().stages - 1 ? '↺ Start again' : 'Next ▶︎'),
    autoMs: cfg.autoMs,
  });

  bindPresets(part(root, 'pairs'), presetsList, (p) => {
    stepper.stopAuto();
    preset = p;
    stage = 0;
    render();
    stepper.sync();
  });
  // Show which preset is active from the start.
  part(root, 'pairs').querySelectorAll('button')[presetsList.indexOf(preset)]?.setAttribute('aria-pressed', 'true');

  const unbindKeys = bindKeys(root, {
    toggle: () => stepper.toggleAuto(),
    next: () => stepper.next(),
    back: () => stepper.back(),
  });

  render();
  stepper.sync();
  return {
    destroy() {
      stepper.destroy();
      unbindKeys();
    },
  };
};
