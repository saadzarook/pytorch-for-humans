/**
 * Same numbers, new shape: 12 numbers sit in one row of memory, and the grid
 * below shows them through a shape. Changing the shape slides the cells into a
 * new arrangement; the memory strip never changes. Step walks through memory
 * one number at a time and shows the index arithmetic.
 * Maths checked against torch.reshape (reshape.test.ts).
 */
import cfg from './config.json';
import { formula, MAX_DIMS, N, placement, product, resolveShape, shapeText, unravel } from './math';
import { bindPresets } from '../kit/controls';
import { wireRunControls } from '../kit/dom';
import { EventLog } from '../kit/eventLog';
import { Narrator } from '../kit/narrator';
import { part, type MountFn } from '../kit/types';

const NS = 'http://www.w3.org/2000/svg';
const STRIP = { x: 46, y: 28, cell: 44, h: 40 };
const VIEW = { x: 74, y: 150, w: 536, h: 262, maxCell: 44 };
const DIM_NAMES: Record<number, string[]> = { 1: ['position'], 2: ['row', 'column'], 3: ['block', 'row', 'column'] };

/** "3 rows of 4" / "2 blocks, each 2 rows of 3" / "one row of 12". */
function cutText(shape: number[]): string {
  const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
  if (shape.length === 1) return `one row of ${shape[0]}`;
  if (shape.length === 2) return `${plural(shape[0], 'row')} of ${shape[1]}`;
  return `${plural(shape[0], 'block')}, each ${plural(shape[1], 'row')} of ${shape[2]}`;
}

/** "row 1, column 3" */
function whereText(offset: number, shape: number[]): string {
  const idx = unravel(offset, shape);
  return DIM_NAMES[shape.length].map((name, k) => `${name} ${idx[k]}`).join(', ');
}

export const mount: MountFn = (root) => {
  const svg = part<SVGSVGElement>(root, 'stage');
  const narr = new Narrator(part(root, 'narrator'));
  const log = new EventLog(part<HTMLUListElement>(root, 'log'));
  const readout = part(root, 'readout');
  const custom = part<HTMLInputElement>(root, 'custom');

  const el = <K extends keyof SVGElementTagNameMap>(tag: K, at: Record<string, string | number>, parent: Element = svg) => {
    const e = document.createElementNS(NS, tag);
    for (const k in at) e.setAttribute(k, String(at[k]));
    parent.appendChild(e);
    return e;
  };

  // ---- static scene: the memory strip, then one movable cell per number.
  svg.replaceChildren();
  el('text', { class: 'cap', x: STRIP.x, y: 18 }).textContent = 'memory: one row of numbers (never changes)';
  const stripCells = Array.from({ length: N }, (_, i) => {
    const g = el('g', { class: 'cell' });
    el('rect', { x: STRIP.x + i * STRIP.cell + 1, y: STRIP.y, width: STRIP.cell - 2, height: STRIP.h, rx: 4 }, g);
    el('text', { class: 'num', x: STRIP.x + i * STRIP.cell + STRIP.cell / 2, y: STRIP.y + STRIP.h / 2 }, g).textContent = String(i);
    return g;
  });
  const viewCap = el('text', { class: 'cap', x: STRIP.x, y: 104 });
  const labels = el('g', { class: 'labels' });
  const viewCells = Array.from({ length: N }, (_, i) => {
    const g = el('g', { class: 'cell move' });
    const rect = el('rect', { x: 1, y: 1, rx: 4 }, g);
    const text = el('text', { class: 'num' }, g);
    text.textContent = String(i);
    return { g, rect, text };
  });

  let shape: number[] = cfg.start;
  let cursor = -1; // memory position being pointed at; -1 = none yet
  let rejected: { requested: number[]; needs: number | null } | null = null;
  let reshapes = 0;

  function layout() {
    const { blocks, rows, cols, cells } = placement(shape);
    const gap = 0.5; // between blocks, in cells
    const totalCols = blocks * cols + (blocks - 1) * gap;
    const s = Math.min(VIEW.maxCell, Math.floor(VIEW.w / totalCols), Math.floor(VIEW.h / rows));
    labels.replaceChildren();
    cells.forEach((c, o) => {
      const x = VIEW.x + (c.block * (cols + gap) + c.col) * s;
      const y = VIEW.y + c.row * s;
      const v = viewCells[o];
      v.g.style.transform = `translate(${x}px, ${y}px)`;
      v.rect.setAttribute('width', String(s - 2));
      v.rect.setAttribute('height', String(s - 2));
      v.text.setAttribute('x', String(s / 2));
      v.text.setAttribute('y', String(s / 2));
      v.text.classList.toggle('small', s < 30);
    });
    // Index labels: column numbers over every block, row numbers down the left, block names on top.
    for (let b = 0; b < blocks; b++) {
      const bx = VIEW.x + b * (cols + gap) * s;
      if (shape.length === 3) el('text', { class: 'lab', x: bx + (cols * s) / 2, y: VIEW.y - 24 }, labels).textContent = `block ${b}`;
      for (let c = 0; c < cols; c++) el('text', { class: 'lab', x: bx + c * s + s / 2, y: VIEW.y - 8 }, labels).textContent = String(c);
    }
    if (shape.length > 1) for (let r = 0; r < rows; r++) el('text', { class: 'lab', x: VIEW.x - 14, y: VIEW.y + r * s + s / 2 + 1 }, labels).textContent = String(r);
  }

  function render() {
    const last = shape[shape.length - 1];
    for (let o = 0; o < N; o++) {
      const band = Math.floor(o / last) % 2 === 1; // every run along the last dimension, alternately tinted
      for (const g of [stripCells[o], viewCells[o].g]) {
        g.classList.toggle('alt', band);
        g.classList.toggle('on', o === cursor);
      }
    }
    viewCap.classList.toggle('bad', rejected !== null);
    viewCap.textContent = rejected
      ? `✕ ${shapeText(rejected.requested)} rejected${rejected.needs === null ? '' : `: it needs ${rejected.needs} numbers, there are ${N}`}. Still showing ${shapeText(shape)}`
      : `the same numbers, read as shape ${shapeText(shape)}: ${cutText(shape)}`;
    svg.classList.toggle('err', rejected !== null);
    readout.innerHTML =
      `<span>shape ${shapeText(shape)}</span><span>${shape.join(' × ')} = ${product(shape)} numbers</span>` +
      (cursor >= 0 ? `<span>memory position ${cursor} is at index [${unravel(cursor, shape).join(', ')}]</span>` : '');
  }

  function ready() {
    narr.set(
      'Ready',
      `${N} numbers, one shape`,
      `The top strip is the tensor's <b>memory</b>: ${N} numbers in one row. Below it are the <b>same</b> numbers, read as shape <code>${shapeText(shape)}</code>. Pick another shape and watch what moves (and what doesn't), or press <b>Step</b> to walk through memory one number at a time.`,
    );
  }

  function narrateCursor() {
    const idx = unravel(cursor, shape);
    const last = shape[shape.length - 1];
    let why: string;
    if (shape.length === 1) why = 'With one dimension, the index <i>is</i> the memory position.';
    else if (cursor > 0 && idx[idx.length - 1] === 0)
      why = `The previous ${DIM_NAMES[shape.length][shape.length - 2]} was full (${last} numbers), so we wrapped around to the start of the next one.`;
    else why = 'One step along memory is one step along the <b>last</b> dimension.';
    narr.set(
      `Memory position ${cursor} of ${N - 1}`,
      shape.length === 1 ? `Position ${cursor}` : whereText(cursor, shape).replace(/^./, (c) => c.toUpperCase()),
      `In shape <code>${shapeText(shape)}</code>, memory position <b>${cursor}</b> is index <code>[${idx.join(', ')}]</code>${shape.length > 1 ? `, because ${formula(cursor, shape)}` : ''}. ${why}`,
    );
  }

  /** Try to read memory through a new shape. Returns true if the view changed. */
  function request(req: number[]) {
    loop.pause();
    const r = resolveShape(req);
    if (!r.ok) {
      const needs = req.every((d) => d >= 0) ? product(req) : null;
      rejected = { requested: req, needs };
      const reason =
        needs !== null
          ? `${req.join(' × ')} = ${needs} boxes, but there are ${N} numbers. A reshape never adds or drops a number, so the sizes must multiply to exactly ${N}.`
          : r.error.startsWith('only one')
            ? 'One <code>-1</code> means "work this one out for me". With two, there is more than one possible answer.'
            : `With <code>-1</code>, the other sizes must divide ${N} exactly. These don't.`;
      narr.set('Error', "That shape doesn't fit", `<code>RuntimeError: ${r.error}</code><br>${reason} The view stays <code>${shapeText(shape)}</code>.`);
      log.add('rejected', `💥 <b>${shapeText(req)}</b>: ${needs !== null ? `needs ${needs} numbers, there are ${N}` : 'the -1 cannot be worked out'}.`);
      render();
      return false;
    }
    rejected = null;
    if (r.shape.length > MAX_DIMS) {
      narr.set('Too many dimensions to draw', shapeText(r.shape), `PyTorch is happy with <code>${shapeText(r.shape)}</code>: the sizes multiply to ${N}. This sim can only draw up to ${MAX_DIMS} dimensions, so the view stays <code>${shapeText(shape)}</code>.`);
      render();
      return false;
    }
    const before = shape;
    const same = before.join() === r.shape.join();
    shape = r.shape;
    reshapes++;
    const inferred = req.includes(-1)
      ? `PyTorch worked out the <code>-1</code> for you: ${N} ÷ ${product(req.filter((d) => d !== -1))} = ${r.shape[req.indexOf(-1)]}, so <code>${shapeText(req)}</code> means <code>${shapeText(r.shape)}</code>. `
      : '';
    const moved =
      cursor >= 0 ? ` The highlighted number went from index <code>[${unravel(cursor, before).join(', ')}]</code> to <code>[${unravel(cursor, shape).join(', ')}]</code>, but it is still memory position ${cursor}.` : '';
    narr.set(
      `Reshape ${reshapes}`,
      same ? `Still ${shapeText(shape)}` : `${shapeText(before)} → ${shapeText(shape)}`,
      `${inferred}Same ${N} numbers, in the same order in memory: look at the top strip, nothing moved. Only the reading changed: memory is now cut into <b>${cutText(shape)}</b>.${moved}`,
    );
    log.add(`reshape ${reshapes}`, `<b>${shapeText(before)} → ${shapeText(shape)}</b>: nothing moved in memory${req.includes(-1) ? ' (the -1 was worked out)' : ''}.`);
    layout();
    render();
    return true;
  }

  const presets = bindPresets(part(root, 'shapes'), cfg.presets, (p) => request(p.shape));

  const { loop, cleanup } = wireRunControls(root, {
    rates: cfg.rates,
    speed: 'slow',
    step: () => {
      rejected = null;
      cursor++;
      narrateCursor();
      if (cursor === N - 1) log.add(`position ${cursor}`, `Walked all ${N} numbers in memory order: that is reading order in shape <b>${shapeText(shape)}</b>.`);
      return cursor < N - 1;
    },
    render: () => render(),
    beforePlay: () => {
      if (cursor >= N - 1) cursor = -1;
    },
    beforeStep: () => {
      if (cursor >= N - 1) cursor = -1;
    },
    onReset: () => {
      shape = cfg.start;
      cursor = -1;
      rejected = null;
      reshapes = 0;
      log.clear();
      presets.clearPressed();
      custom.value = '';
      layout();
      render();
      ready();
    },
  });

  function applyCustom() {
    const parts = custom.value.trim().split(/[\s,x×]+/).filter(Boolean);
    const dims = parts.map(Number);
    presets.clearPressed();
    if (parts.length === 0 || dims.some((d) => !Number.isInteger(d))) {
      loop.pause();
      narr.set('Your own shape', 'Whole numbers, please', 'Type sizes separated by commas, like <code>4, 3</code> or <code>2, -1</code>. One of them may be <code>-1</code>, which means "work this one out for me".');
      return;
    }
    request(dims);
  }
  part(root, 'apply').addEventListener('click', applyCustom);
  custom.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') applyCustom();
  });

  layout();
  render();
  ready();
  return {
    destroy() {
      cleanup();
    },
  };
};
