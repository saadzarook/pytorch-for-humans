/**
 * Backprop as a chain of blame. Next walks through one training round: forward,
 * backward, update. The graph itself (nodes, narration, maths) is a Scene from
 * scenes.ts: "chain" is the one-neuron model, "shared" uses one knob twice.
 * Ported from reference/ml-sim-lab.html; numbers checked against torch autograd.
 */
import cfg from './config.json';
import { makeScene, type GraphName, type Step } from './scenes';
import { bindKeys } from '../kit/keyboard';
import { Narrator } from '../kit/narrator';
import { Stepper } from '../kit/stepper';
import { f2 } from '../kit/format';
import { part, type MountFn } from '../kit/types';

const NS = 'http://www.w3.org/2000/svg';

interface Drawn {
  g: SVGGElement;
  val: SVGTextElement;
  grd: SVGTextElement;
}

export const mount: MountFn<{ graph?: GraphName }> = (root, options) => {
  const svg = part<SVGSVGElement>(root, 'graph');
  const narr = new Narrator(part(root, 'narrator'));
  const codeLines = [...part(root, 'code').children] as HTMLElement[];
  const readout = part(root, 'readout');
  const scene = makeScene(options?.graph);
  const N = scene.nodes;

  const el = <K extends keyof SVGElementTagNameMap>(tag: K, at: Record<string, string | number>, parent: Element = svg) => {
    const e = document.createElementNS(NS, tag);
    for (const k in at) e.setAttribute(k, String(at[k]));
    parent.appendChild(e);
    return e;
  };
  svg.replaceChildren();
  const edgeEl: Record<string, SVGLineElement> = {};
  for (const [s, t] of scene.edges) edgeEl[s + t] = el('line', { class: 'edge', x1: N[s].x, y1: N[s].y, x2: N[t].x, y2: N[t].y });
  const D: Record<string, Drawn> = {};
  for (const k in N) {
    const n = N[k];
    const g = el('g', {});
    if (n.leaf) el('rect', { class: 'shape', x: n.x - 34, y: n.y - 20, width: 68, height: 40, rx: 6 }, g);
    else if (n.pill) el('rect', { class: 'shape', x: n.x - 50, y: n.y - 24, width: 100, height: 48, rx: 24 }, g);
    else el('circle', { class: 'shape', cx: n.x, cy: n.y, r: 28 }, g);
    el('text', { class: n.pill ? 'lbl lbl-sm' : 'lbl', x: n.x, y: n.y }, g).textContent = n.lbl;
    const below = n.leaf ? 40 : 48;
    D[k] = {
      g,
      val: el('text', { class: 'val', x: n.x, y: n.y + below }, g),
      grd: el('text', { class: 'grd', x: n.x, y: n.y + below + 20 }, g),
    };
  }
  const dirF = el('text', { class: 'dir', x: 20, y: 372 });

  let round = 1;
  let idx = 0;
  let steps: Step[] = [];
  let losses: number[] = [];
  let note = '';

  function build() {
    steps = scene.build({ round, note, lastLoss: losses[losses.length - 1] });
  }

  function render() {
    const s = steps[idx];
    for (const k in D) {
      D[k].val.textContent = '';
      D[k].grd.textContent = '';
      D[k].grd.classList.remove('nograd');
      D[k].g.classList.remove('focus');
    }
    for (const k in edgeEl) edgeEl[k].setAttribute('class', 'edge');
    const backward = idx >= scene.backwardFrom;
    for (let i = 0; i <= idx; i++) {
      const st = steps[i];
      (st.vals ?? []).forEach((k) => (D[k].val.textContent = (N[k].v ? `${N[k].v} = ` : '= ') + f2(scene.V[k])));
      (st.grads ?? []).forEach((k) => (D[k].grd.textContent = st.gradText?.[k] ?? `∂L/∂${N[k].v ?? N[k].lbl} = ${f2(scene.G[k])}`));
      if (!backward) (st.fe ?? []).forEach((e) => edgeEl[e].setAttribute('class', 'edge fwd'));
      else (st.be ?? []).forEach((e) => edgeEl[e].setAttribute('class', 'edge bwd'));
      if (st.nograd)
        scene.data.forEach((k) => {
          D[k].grd.textContent = 'data, no grad';
          D[k].grd.classList.add('nograd');
        });
    }
    (s.focus ?? []).forEach((k) => D[k].g.classList.add('focus'));
    dirF.textContent = idx === 0 ? '' : backward ? '◀ gradients flow right to left' : 'values flow left to right ▶';
    codeLines.forEach((d, j) => d.classList.toggle('hl', (s.code ?? []).includes(j)));
    narr.set(s.ph, s.t, s.b);
    const hist = losses.slice(-7).map(f2);
    readout.innerHTML =
      `<span>round ${round}</span><span>${scene.knobs()}</span>` +
      (hist.length ? `<span>loss by round: ${hist.join(' → ')}${idx >= scene.lossFrom ? ` → ${f2(scene.loss())}` : ''}</span>` : '');
  }

  /** Apply the current round's update and move to the next round's setup. */
  function finishRound() {
    losses.push(scene.loss());
    scene.advance();
    round++;
    idx = 0;
  }

  function next() {
    if (idx < steps.length - 1) {
      idx++;
      return render();
    }
    finishRound();
    note = scene.appliedNote;
    build();
    render();
  }

  const stepper = new Stepper({
    root: part(root, 'stepper'),
    next,
    back: () => {
      idx--;
      render();
    },
    canBack: () => idx > 0,
    progress: () => `step ${idx + 1} of ${steps.length}`,
    nextLabel: () => (idx === steps.length - 1 ? 'Apply update' : 'Next ▶︎'),
    autoMs: cfg.autoMs,
  });

  part(root, 'skip').addEventListener('click', () => {
    stepper.stopAuto();
    const from = scene.loss();
    for (let i = 0; i < cfg.skipRounds; i++) {
      build();
      finishRound();
    }
    note = scene.skipNote(from, losses[losses.length - 1]);
    build();
    render();
    stepper.sync();
  });
  part(root, 'reset').addEventListener('click', () => {
    stepper.stopAuto();
    scene.reset();
    round = 1;
    idx = 0;
    losses = [];
    note = '';
    build();
    render();
    stepper.sync();
  });
  const unbindKeys = bindKeys(root, {
    toggle: () => stepper.toggleAuto(),
    next: () => stepper.next(),
    back: () => stepper.back(),
  });

  build();
  render();
  stepper.sync();
  return {
    destroy() {
      stepper.destroy();
      unbindKeys();
    },
  };
};
