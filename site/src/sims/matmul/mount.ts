/**
 * Row meets column: matrix multiplication, one result cell at a time.
 * Each cell takes two beats: pick a row of `a` and a column of `b`, then
 * multiply the pairs and add them up. The strip under the grids shows the sum.
 * Maths and error text checked against torch's `@` (matmul.test.ts).
 */
import cfg from './config.json';
import { cell, matmulShape, shapeText, terms, type Matrix } from './math';
import { bindPresets } from '../kit/controls';
import { wireRunControls } from '../kit/dom';
import { EventLog } from '../kit/eventLog';
import { Narrator } from '../kit/narrator';
import { part, type MountFn } from '../kit/types';

const NS = 'http://www.w3.org/2000/svg';
const CELL = 40;
const Y0 = 100;
const XS = [24, 222, 420];
const STRIP_Y = 300;

interface Preset {
  id: string;
  label: string;
  a: Matrix;
  b: Matrix;
}

const num = (v: number) => String(Math.round(v * 100) / 100);

export const mount: MountFn = (root) => {
  const svg = part<SVGSVGElement>(root, 'stage');
  const narr = new Narrator(part(root, 'narrator'));
  const log = new EventLog(part<HTMLUListElement>(root, 'log'));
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

  let preset = presetsList[0];
  /** Beats done so far: 2 per result cell (pick, then multiply-and-add). */
  let beats = 0;
  let refused = false;

  const check = () => matmulShape(preset.a.shape, preset.b.shape);
  const outShape = (): [number, number] => {
    const c = check();
    return c.ok ? c.shape : [0, 0];
  };
  const totalBeats = () => outShape()[0] * outShape()[1] * 2;
  /** Result cell being worked on (or last finished), and whether its value is in yet. */
  const cursor = () => {
    if (beats === 0) return null;
    const k = Math.floor((beats - 1) / 2);
    const cols = outShape()[1];
    return { i: Math.floor(k / cols), j: k % cols, filled: beats % 2 === 0 };
  };

  function grid(k: number, caption: string, m: { shape: number[]; values: (number | null)[] }, on: (r: number, c: number) => boolean) {
    const [rows, cols] = m.shape;
    const g = el('g', {});
    text(caption, { class: 'cap', x: XS[k], y: Y0 - 14 }, g);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        const v = m.values[r * cols + c];
        const cg = el('g', { class: `cell${on(r, c) ? ' on' : ''}${v === null ? ' empty' : ''}` }, g);
        el('rect', { x: XS[k] + c * CELL + 1, y: Y0 + r * CELL + 1, width: CELL - 2, height: CELL - 2, rx: 4 }, cg);
        text(v === null ? '?' : num(v), { class: 'num', x: XS[k] + c * CELL + CELL / 2, y: Y0 + r * CELL + CELL / 2 }, cg);
      }
  }

  function sumText(i: number, j: number, withAnswer: boolean): string {
    const parts = terms(preset.a, preset.b, i, j).map(([x, y]) => `${num(x)}×${num(y)}`);
    return `${parts.join(' + ')}${withAnswer ? ` = ${num(cell(preset.a, preset.b, i, j))}` : ' = ?'}`;
  }

  function render() {
    svg.replaceChildren();
    const c = check();
    const cur = cursor();
    const [aS, bS] = [shapeText(preset.a.shape), shapeText(preset.b.shape)];
    svg.classList.toggle('err', !c.ok);

    // The shape rule, on the canvas: inner sizes must match, outer sizes give the result.
    const inner = `inner sizes: ${preset.a.shape[1]} and ${preset.b.shape[0]}`;
    text(`${aS} @ ${bS}`, { class: 'rule', x: XS[0], y: 22 });
    text(c.ok ? `${inner} match ✓   →   outer sizes give the result: ${shapeText(c.shape)}` : `${inner} do not match ✕   →   no result`, { class: c.ok ? 'rule ok' : 'rule bad', x: XS[0], y: 44 });

    const rowsShown = Math.max(preset.a.shape[0], preset.b.shape[0]);
    grid(0, `a  ${aS}`, preset.a, (r) => cur !== null && r === cur.i);
    grid(1, `b  ${bS}`, preset.b, (_, col) => cur !== null && col === cur.j);
    text('@', { class: 'op', x: (XS[0] + preset.a.shape[1] * CELL + XS[1]) / 2, y: Y0 + (rowsShown * CELL) / 2 });
    if (c.ok) {
      const [R, C] = c.shape;
      const done = Math.floor(beats / 2);
      const values = Array.from({ length: R * C }, (_, k) => (k < done ? cell(preset.a, preset.b, Math.floor(k / C), k % C) : null));
      text('=', { class: 'op', x: (XS[1] + preset.b.shape[1] * CELL + XS[2]) / 2, y: Y0 + (rowsShown * CELL) / 2 });
      grid(2, `a @ b  ${shapeText(c.shape)}`, { shape: c.shape, values }, (r, col) => cur !== null && r === cur.i && col === cur.j);
      if (cur) {
        text(`row ${cur.i} of a  ·  column ${cur.j} of b`, { class: 'cap', x: XS[0], y: STRIP_Y - 22 });
        text(sumText(cur.i, cur.j, cur.filled), { class: 'strip', x: XS[0], y: STRIP_Y });
      }
    }
    readout.innerHTML =
      `<span>${aS} @ ${bS}</span>` +
      (c.ok ? `<span>result ${shapeText(c.shape)}</span><span>${Math.floor(beats / 2)} of ${c.shape[0] * c.shape[1]} cells filled</span>` : '<span>✕ shapes cannot be multiplied</span>');
  }

  function ready() {
    const c = check();
    const [aS, bS] = [shapeText(preset.a.shape), shapeText(preset.b.shape)];
    if (c.ok)
      narr.set('Ready', `${aS} @ ${bS}`, `First the shapes. The two <b>inner</b> sizes (${preset.a.shape[1]} and ${preset.b.shape[0]}) match, so this works, and the two <b>outer</b> sizes say the result will be <code>${shapeText(c.shape)}</code>. Each of its ${c.shape[0] * c.shape[1]} cells comes from one <b>row of a</b> and one <b>column of b</b>. ${preset.id === 'pizza' ? `Here each row of <code>a</code> is one delivery (its distance in km, then a 1), and <code>b</code> holds the two knobs: ${cfg.pizza.w} minutes per km and ${cfg.pizza.b} minutes of fixed time. ` : ''}Press <b>Step</b> to fill in the first one.`);
    else
      narr.set('Ready', `${aS} @ ${bS}`, `First the shapes. The two <b>inner</b> sizes are ${preset.a.shape[1]} and ${preset.b.shape[0]}. They are different. Press <b>Step</b> to see what PyTorch says.`);
  }

  function narrate() {
    const cur = cursor()!;
    const [R, C] = outShape();
    const k = cur.i * C + cur.j;
    const pairs = terms(preset.a, preset.b, cur.i, cur.j);
    const where = `Cell ${k + 1} of ${R * C}`;
    if (!cur.filled) {
      narr.set(`${where} · beat 1: pick`, `Row ${cur.i} of a, column ${cur.j} of b`, `Result cell <code>[${cur.i}, ${cur.j}]</code> uses <b>row ${cur.i}</b> of <code>a</code> and <b>column ${cur.j}</b> of <code>b</code>. Both have ${pairs.length} ${pairs.length === 1 ? 'number' : 'numbers'}: that is why the inner sizes had to match. Pair them up in order.`);
      return;
    }
    const value = cell(preset.a, preset.b, cur.i, cur.j);
    let extra = '';
    if (preset.id === 'pizza') extra = ` That is ${num(pairs[0][0])} km × ${cfg.pizza.w} minutes per km + ${cfg.pizza.b} minutes: lesson 1's line, for delivery ${cur.i}.`;
    narr.set(`${where} · beat 2: multiply and add`, `[${cur.i}, ${cur.j}] = ${num(value)}`, `Multiply each pair, then add them up: ${sumText(cur.i, cur.j, true).replace(/ = [^=]*$/, '')} = <b>${num(value)}</b>.${extra}`);
    if (beats === 2) log.add('cell 1', `First cell: row 0 of a times column 0 of b, added up, is <b>${num(value)}</b>.`);
    if (beats === totalBeats()) {
      const [aS, bS] = [shapeText(preset.a.shape), shapeText(preset.b.shape)];
      const recap: Record<string, string> = {
        pizza: `Each row of the result is one delivery's prediction: distance × ${cfg.pizza.w} + ${cfg.pizza.b}. That is lesson 1's line, for ${R} deliveries in one go.`,
        dot: 'One row @ one column gives a single number. This is called a <b>dot product</b>, and every cell of every matmul is one.',
        outer: 'A column @ a row gives a whole table: every pair multiplied.',
      };
      narr.set('Done', `${aS} @ ${bS} → ${shapeText([R, C])}`, `${R * C === 1 ? 'The one cell is filled. It' : `All ${R * C} cells are filled. Each one`} was a row of <code>a</code> times a column of <code>b</code>, added up. The inner sizes (${preset.a.shape[1]} and ${preset.b.shape[0]}) had to match; the outer sizes (${R} and ${C}) became the result's shape. ${recap[preset.id] ?? ''}`.trim());
      log.add(`cell ${R * C}`, `Done: <b>${aS} @ ${bS} → ${shapeText([R, C])}</b>.`);
    }
  }

  const { loop, cleanup } = wireRunControls(root, {
    rates: cfg.rates,
    speed: 'slow',
    step: () => {
      const c = check();
      if (!c.ok) {
        if (!refused) log.add('refused', `💥 <b>${shapeText(preset.a.shape)} @ ${shapeText(preset.b.shape)}</b>: inner sizes ${preset.a.shape[1]} and ${preset.b.shape[0]} differ.`);
        refused = true;
        narr.set('Error', 'PyTorch refuses', `<code>RuntimeError: ${c.error}</code><br>A row of <code>a</code> has ${preset.a.shape[1]} numbers and a column of <code>b</code> has ${preset.b.shape[0]}. They cannot be paired up, so there is nothing to compute. Note that <code>a * b</code> (plain cell-by-cell) <i>would</i> work here, because the shapes are equal. <code>@</code> is a different operation.`);
        return false;
      }
      beats++;
      narrate();
      return beats < totalBeats();
    },
    render: () => render(),
    beforePlay: () => {
      if (beats >= totalBeats()) beats = 0;
    },
    beforeStep: () => {
      if (beats >= totalBeats()) beats = 0;
    },
    onReset: () => {
      beats = 0;
      refused = false;
      log.clear();
      render();
      ready();
    },
  });

  bindPresets(part(root, 'pairs'), presetsList, (p) => {
    loop.pause();
    preset = p;
    beats = 0;
    refused = false;
    log.clear();
    render();
    ready();
  });
  part(root, 'pairs').querySelectorAll('button')[0]?.setAttribute('aria-pressed', 'true');

  render();
  ready();
  return {
    destroy() {
      cleanup();
    },
  };
};
