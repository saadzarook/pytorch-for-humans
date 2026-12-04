/**
 * The two graphs the backprop sim can show. A scene owns its knobs and builds the
 * narrated steps for the current round; mount.ts draws and steps through them.
 *
 * - chain:  p = w·x + b, L = (p − y)². One path from each knob to the loss.
 * - shared: p₁ = w·x₁, p₂ = w·x₂, L = (p₁ − y₁)² + (p₂ − y₂)². The knob w feeds two
 *           branches, so its gradient is the sum of what each branch sends back.
 */
import cfg from './config.json';
import { computeRound, computeSharedRound, LR, SHARED, START, X, Y } from './math';
import { f2 } from '../kit/format';

export interface GNode {
  x: number;
  y: number;
  lbl: string;
  /** A knob or a piece of data (drawn as a box). */
  leaf?: boolean;
  /** An operation with a long label (drawn as a pill instead of a circle). */
  pill?: boolean;
  /** Name of the value this node computes (z, p, e, L…). */
  v?: string;
}

export interface Step {
  ph: string;
  t: string;
  b: string;
  /** Nodes whose value appears at this step. */
  vals?: string[];
  /** Nodes whose gradient appears (or is replaced) at this step. */
  grads?: string[];
  /** Text to show instead of the default "∂L/∂name = value" for a node in `grads`. */
  gradText?: Record<string, string>;
  /** Edges lit by the forward / backward pass at this step ("fromto"). */
  fe?: string[];
  be?: string[];
  focus?: string[];
  /** From this step on, data nodes say "data, no grad". */
  nograd?: boolean;
  /** Lines of the code panel to highlight. */
  code?: number[];
}

export interface RoundContext {
  round: number;
  /** What happened just before this round (shown in the setup step from round 2 on). */
  note: string;
  lastLoss: number | undefined;
}

export interface Scene {
  nodes: Record<string, GNode>;
  edges: [string, string][];
  /** Nodes that are data: they never get a gradient. */
  data: string[];
  /** Index of the first backward step. */
  backwardFrom: number;
  /** Index of the step at which this round's loss becomes known. */
  lossFrom: number;
  /** Values and gradients by node, for the current round (filled by build()). */
  V: Record<string, number>;
  G: Record<string, number>;
  build(ctx: RoundContext): Step[];
  /** This round's loss. */
  loss(): number;
  /** Apply this round's update to the knobs. */
  advance(): void;
  reset(): void;
  /** "w = 1.00, b = 0.50" */
  knobs(): string;
  appliedNote: string;
  skipNote(from: number, to: number): string;
}

/** Negative numbers in brackets, so "a + (-b)" reads cleanly. */
const par = (v: number) => (v < 0 ? `(${f2(v)})` : f2(v));
/** A displayed number, as the reader sees it (two decimals). */
const r2 = (v: number) => Number(f2(v));
/**
 * "=" if redoing the sum with the rounded numbers on screen gives the rounded answer on
 * screen, otherwise "≈". Keeps lines like "0.40 × 2 ≈ 0.79" honest about rounding.
 */
const eq = (fromShown: number, actual: number) => (f2(fromShown) === f2(actual) ? '=' : '≈');

export function chainScene(): Scene {
  let w = START.w;
  let b = START.b;
  let R = computeRound(w, b);
  const scene: Scene = {
    nodes: {
      x: { x: 70, y: 62, leaf: true, lbl: 'x' },
      w: { x: 70, y: 178, leaf: true, lbl: 'w' },
      mul: { x: 220, y: 120, lbl: '×', v: 'z' },
      b: { x: 220, y: 250, leaf: true, lbl: 'b' },
      add: { x: 370, y: 182, lbl: '+', v: 'p' },
      y: { x: 370, y: 300, leaf: true, lbl: 'y' },
      sub: { x: 520, y: 240, lbl: '−', v: 'e' },
      sq: { x: 665, y: 240, lbl: '²', v: 'L' },
    },
    edges: [['x', 'mul'], ['w', 'mul'], ['mul', 'add'], ['b', 'add'], ['add', 'sub'], ['y', 'sub'], ['sub', 'sq']],
    data: ['x', 'y'],
    backwardFrom: 5,
    lossFrom: 4,
    V: {},
    G: {},
    build({ round, note, lastLoss }) {
      R = computeRound(w, b);
      const { z, p, e, L, g, gw, w2, b2 } = R;
      scene.V = { x: X, w, b, y: Y, mul: z, add: p, sub: e, sq: L };
      scene.G = { sq: 1, sub: g, add: g, mul: g, b: g, w: gw };
      const setupBody =
        round === 1
          ? `We want <code>w·x + b</code> to output <b>${Y}</b> when x = <b>${X}</b>. Right now w = ${f2(w)} and b = ${f2(b)}. <b>x</b> and <b>y</b> are data and never change. <b>w</b> and <b>b</b> are the knobs training is allowed to turn (they have <code>requires_grad=True</code>).`
          : `${note} Last round's loss was <b>${f2(lastLoss!)}</b>. The knobs are now w = ${f2(w)}, b = ${f2(b)}. Let's see whether the loss went down.`;
      return [
        { ph: `Round ${round} · setup`, t: round === 1 ? 'Meet the model' : 'New round, updated knobs', b: setupBody, vals: ['x', 'w', 'b', 'y'], focus: ['w', 'b'], code: round === 1 ? [] : [4] },
        { ph: 'Forward 1 of 4', t: 'Multiply', b: `The first node multiplies its two inputs: z = w × x = ${f2(w)} × ${X} = <b>${f2(z)}</b>. Values flow left to right (amber).`, vals: ['mul'], fe: ['xmul', 'wmul'], focus: ['mul'], code: [0] },
        { ph: 'Forward 2 of 4', t: 'Add the bias', b: `p = z + b = ${f2(z)} + ${f2(b)} = <b>${f2(p)}</b>. This is the model's <b>prediction</b>. The right answer is ${Y}.`, vals: ['add'], fe: ['muladd', 'badd'], focus: ['add'], code: [0] },
        { ph: 'Forward 3 of 4', t: 'How wrong are we?', b: `e = p − y = ${f2(p)} − ${Y} = <b>${f2(e)}</b>. ${e < 0 ? 'Negative means the prediction is too <b>low</b>.' : 'Positive means the prediction is too <b>high</b>.'}`, vals: ['sub'], fe: ['addsub', 'ysub'], focus: ['sub'], code: [0] },
        { ph: 'Forward 4 of 4', t: 'Turn the error into a loss', b: `L = e² = (${f2(e)})² = <b>${f2(L)}</b>. Squaring makes the error positive and punishes big misses much more than small ones. Training has one job: make this number small.`, vals: ['sq'], fe: ['subsq'], focus: ['sq'], code: [0] },
        { ph: 'Backward 1 of 5', t: 'Start at the end', b: 'Now we go right to left (plum, dashed). Each node answers one question: <i>"if my value wiggled up by a tiny bit, how much would L change?"</i> That is its gradient. L\'s answer about itself is simply <b>1</b>.', grads: ['sq'], focus: ['sq'], code: [1] },
        { ph: 'Backward 2 of 5', t: 'Square rule', b: `For L = e², the slope is 2e. So ∂L/∂e = 2 × ${f2(e)} = <b>${f2(g)}</b>. ${g < 0 ? 'Negative means that <i>increasing</i> e would <i>decrease</i> the loss. Makes sense, since e is too low.' : 'Positive means that decreasing e would decrease the loss.'}`, grads: ['sub'], be: ['subsq'], focus: ['sub'], code: [1] },
        { ph: 'Backward 3 of 5', t: 'Subtraction passes it straight through', b: `e = p − y, so raising p by 1 raises e by exactly 1. The gradient passes through unchanged: ∂L/∂p = <b>${f2(g)}</b>.`, grads: ['add'], be: ['addsub'], focus: ['add'], code: [1] },
        { ph: 'Backward 4 of 5', t: 'Addition copies it to both inputs', b: `p = z + b, and both inputs count equally, so both receive the same gradient: ∂L/∂z = ∂L/∂b = <b>${f2(g)}</b>. That's <code>b.grad</code> done.`, grads: ['mul', 'b'], be: ['muladd', 'badd'], focus: ['mul', 'b'], code: [1] },
        { ph: 'Backward 5 of 5', t: 'Multiplication uses the other input', b: `z = w × x, so raising w by 1 raises z by x (that is, ${X}). Chain rule: ∂L/∂w = ∂L/∂z × x = ${f2(g)} × ${X} = <b>${f2(gw)}</b>. That's <code>w.grad</code>. x and y are data, so they get no gradient.`, grads: ['w'], be: ['wmul'], focus: ['w'], nograd: true, code: [1] },
        { ph: `Round ${round} · update`, t: 'Nudge each knob against its gradient', b: `w ← w − lr × ∂L/∂w = ${f2(w)} − ${LR} × (${f2(gw)}) = <b>${f2(w2)}</b><br>b ← b − lr × ∂L/∂b = ${f2(b)} − ${LR} × (${f2(g)}) = <b>${f2(b2)}</b><br>${gw < 0 ? `The gradients are negative, so subtracting them <i>raises</i> w and b, which pushes the prediction up toward ${Y}.` : `The gradients are positive, so subtracting them lowers w and b, which pulls the prediction down toward ${Y}.`} Press Next to apply this and start round ${round + 1}.`, focus: ['w', 'b'], code: [2, 3] },
      ];
    },
    loss: () => R.L,
    advance() {
      [w, b] = [R.w2, R.b2];
    },
    reset() {
      w = START.w;
      b = START.b;
    },
    knobs: () => `w = ${f2(w)}, b = ${f2(b)}`,
    appliedNote: "Update applied, and both gradients were reset to zero (otherwise PyTorch would add the next round's gradients on top).",
    skipNote: (from, to) =>
      `Skipped ahead ${cfg.skipRounds} rounds of forward, backward and update. Loss went from ${f2(from)} to ${f2(to)}, and it keeps shrinking as the prediction closes in on ${Y}.`,
  };
  return scene;
}

export function sharedScene(): Scene {
  const [x1, x2] = SHARED.x;
  const [y1, y2] = SHARED.y;
  const lr = SHARED.lr;
  let w = SHARED.start.w;
  let R = computeSharedRound(w);
  const scene: Scene = {
    nodes: {
      x1: { x: 70, y: 45, leaf: true, lbl: 'x₁' },
      w: { x: 70, y: 172, leaf: true, lbl: 'w' },
      x2: { x: 70, y: 292, leaf: true, lbl: 'x₂' },
      mul1: { x: 240, y: 95, lbl: '×', v: 'p₁' },
      mul2: { x: 240, y: 250, lbl: '×', v: 'p₂' },
      l1: { x: 430, y: 95, pill: true, lbl: `(p₁−${y1})²`, v: 'L₁' },
      l2: { x: 430, y: 250, pill: true, lbl: `(p₂−${y2})²`, v: 'L₂' },
      add: { x: 630, y: 172, lbl: '+', v: 'L' },
    },
    edges: [['x1', 'mul1'], ['w', 'mul1'], ['x2', 'mul2'], ['w', 'mul2'], ['mul1', 'l1'], ['mul2', 'l2'], ['l1', 'add'], ['l2', 'add']],
    data: ['x1', 'x2'],
    backwardFrom: 4,
    lossFrom: 3,
    V: {},
    G: {},
    build({ round, note, lastLoss }) {
      R = computeSharedRound(w);
      const { p, e, l, L, gp, blame, gw, w2 } = R;
      scene.V = { x1, x2, w, mul1: p[0], mul2: p[1], l1: l[0], l2: l[1], add: L };
      scene.G = { add: 1, l1: 1, l2: 1, mul1: gp[0], mul2: gp[1], w: gw };
      const setupBody =
        round === 1
          ? `A smaller model, <code>p = w·x</code>, but <b>two</b> data points: when x₁ = <b>${x1}</b> the answer should be <b>${y1}</b>, and when x₂ = <b>${x2}</b> it should be <b>${y2}</b>. The same knob <b>w</b> (now ${f2(w)}) is used <b>twice</b>, once per point. Watch what that does to its gradient.`
          : `${note} Last round's loss was <b>${f2(lastLoss!)}</b>. The knob is now w = ${f2(w)}. Let's see whether the loss went down.`;
      const direction = (v: number) => (v < 0 ? 'higher' : 'lower');
      const verdict =
        blame[0] < 0 && blame[1] < 0
          ? 'Both branches agree that w is too <b>low</b>, so subtracting the negative gradient <i>raises</i> w.'
          : blame[0] > 0 && blame[1] > 0
            ? 'Both branches agree that w is too <b>high</b>, so subtracting the positive gradient <i>lowers</i> w.'
            : `The branches <b>disagree</b>: point 1 wants w ${direction(blame[0])}, point 2 wants it ${direction(blame[1])}. Adding the two blames is how they settle it, so w barely moves.`;
      return [
        { ph: `Round ${round} · setup`, t: round === 1 ? 'One knob, two jobs' : 'New round, updated knob', b: setupBody, vals: ['x1', 'x2', 'w'], focus: ['w'], code: round === 1 ? [] : [4] },
        { ph: 'Forward 1 of 3', t: 'Two predictions from one knob', b: `w goes into <b>both</b> multiply nodes: p₁ = w × x₁ = ${f2(w)} × ${x1} ${eq(r2(w) * x1, p[0])} <b>${f2(p[0])}</b>, and p₂ = w × x₂ = ${f2(w)} × ${x2} ${eq(r2(w) * x2, p[1])} <b>${f2(p[1])}</b>. Values flow left to right (amber).`, vals: ['mul1', 'mul2'], fe: ['x1mul1', 'wmul1', 'x2mul2', 'wmul2'], focus: ['mul1', 'mul2'], code: [0] },
        { ph: 'Forward 2 of 3', t: 'Score each prediction', b: `Subtract the right answer, then square: L₁ = (${f2(p[0])} − ${y1})² ${eq((r2(p[0]) - y1) ** 2, l[0])} <b>${f2(l[0])}</b>, and L₂ = (${f2(p[1])} − ${y2})² ${eq((r2(p[1]) - y2) ** 2, l[1])} <b>${f2(l[1])}</b>.`, vals: ['l1', 'l2'], fe: ['mul1l1', 'mul2l2'], focus: ['l1', 'l2'], code: [0] },
        { ph: 'Forward 3 of 3', t: 'Add them into one loss', b: `L = L₁ + L₂ = ${f2(l[0])} + ${f2(l[1])} ${eq(r2(l[0]) + r2(l[1]), L)} <b>${f2(L)}</b>. One number for how wrong the knob is on both points together.`, vals: ['add'], fe: ['l1add', 'l2add'], focus: ['add'], code: [0] },
        { ph: 'Backward 1 of 5', t: 'Start at the end', b: 'Now right to left (plum, dashed). Each node answers: <i>"if my value wiggled up by a tiny bit, how much would L change?"</i> L\'s answer about itself is <b>1</b>.', grads: ['add'], focus: ['add'], code: [1] },
        { ph: 'Backward 2 of 5', t: 'Addition copies it to both branches', b: 'L = L₁ + L₂, so raising either one by 1 raises L by exactly 1. Both branches receive the same gradient: ∂L/∂L₁ = ∂L/∂L₂ = <b>1.00</b>.', grads: ['l1', 'l2'], be: ['l1add', 'l2add'], focus: ['l1', 'l2'], code: [1] },
        { ph: 'Backward 3 of 5', t: 'Each branch works out its own blame', b: `For (p − y)², the slope is 2 × (p − y). So ∂L/∂p₁ = 2 × ${par(e[0])} ${eq(2 * r2(e[0]), gp[0])} <b>${f2(gp[0])}</b>, and ∂L/∂p₂ = 2 × ${par(e[1])} ${eq(2 * r2(e[1]), gp[1])} <b>${f2(gp[1])}</b>.`, grads: ['mul1', 'mul2'], be: ['mul1l1', 'mul2l2'], focus: ['mul1', 'mul2'], code: [1] },
        { ph: 'Backward 4 of 5', t: 'Branch 1 reaches w', b: `p₁ = w × x₁, so branch 1 sends back ∂L/∂p₁ × x₁ = ${f2(gp[0])} × ${x1} ${eq(r2(gp[0]) * x1, blame[0])} <b>${f2(blame[0])}</b>. That is w's gradient <b>so far</b>. But w was used in a second place, so we are not done.`, grads: ['w'], gradText: { w: `so far: ${f2(blame[0])}` }, be: ['wmul1'], focus: ['w'], code: [1] },
        { ph: 'Backward 5 of 5', t: 'Branch 2 reaches w, and the blame adds up', b: `Branch 2 sends back ∂L/∂p₂ × x₂ = ${f2(gp[1])} × ${x2} ${eq(r2(gp[1]) * x2, blame[1])} <b>${f2(blame[1])}</b>. It does not replace what branch 1 sent. The two are <b>added</b>: ∂L/∂w = ${par(blame[0])} + ${par(blame[1])} ${eq(r2(blame[0]) + r2(blame[1]), gw)} <b>${f2(gw)}</b>. A knob used twice gets blamed twice. That is why PyTorch <i>adds</i> into <code>.grad</code> instead of overwriting it. x₁ and x₂ are data, so they get no gradient.`, grads: ['w'], be: ['wmul2'], focus: ['w'], nograd: true, code: [1] },
        { ph: `Round ${round} · update`, t: 'Nudge the knob against its gradient', b: `w ← w − lr × ∂L/∂w = ${f2(w)} − ${lr} × (${f2(gw)}) ${eq(r2(w) - lr * r2(gw), w2)} <b>${f2(w2)}</b><br>${verdict} Press Next to apply this and start round ${round + 1}.`, focus: ['w'], code: [2, 3] },
      ];
    },
    loss: () => R.L,
    advance() {
      w = R.w2;
    },
    reset() {
      w = SHARED.start.w;
    },
    knobs: () => `w = ${f2(w)}`,
    appliedNote: "Update applied, and w.grad was reset to zero (otherwise the next round's blame would be added on top of this round's).",
    skipNote: (from, to) =>
      `Skipped ahead ${cfg.skipRounds} rounds of forward, backward and update. Loss went from ${f2(from)} to ${f2(to)}. It can't reach 0: one knob can't fit both points exactly. Step through this round and watch the blames: the two branches now pull in opposite directions and nearly cancel.`,
  };
  return scene;
}

export type GraphName = 'chain' | 'shared';

export function makeScene(graph: GraphName | undefined): Scene {
  return graph === 'shared' ? sharedScene() : chainScene();
}
