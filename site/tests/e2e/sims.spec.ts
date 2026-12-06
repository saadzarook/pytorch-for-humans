/**
 * Behaviour checks for every sim: presets reach their documented outcomes, the
 * narrator and key-moments log say the right things, step/keyboard/Back work.
 */
import { expect, test } from '@playwright/test';
import {
  button,
  speed,
  collectErrors,
  moments,
  narration,
  narrator,
  playButton,
  ready,
  sim,
  stepButton,
  waitForNarration,
} from './helpers';

const LESSON = '/foundations/gradient-descent/';
const AUTOGRAD = '/foundations/autograd/';
const TENSORS = '/foundations/tensors-shapes/';
const BROADCAST = '/foundations/broadcasting-matmul/';
const REGRESSION = '/foundations/linear-regression/';

test.describe('lesson page sims', () => {
  test('sims mount lazily: none is ready before it scrolls into view', async ({ page }) => {
    await page.goto(LESSON);
    const sims = page.getByRole('region', { name: /: interactive simulation$/ });
    await expect(sims).toHaveCount(4);
    for (const s of await sims.all()) await expect(s).not.toHaveAttribute('data-ready', '');
  });

  test('ball: starts Ready on Slow, nothing autoplays, narrator is a live region', async ({ page }) => {
    await page.goto(LESSON);
    const ball = await ready(sim(page, 'Roll the ball downhill'));
    expect(await narration(ball)).toMatch(/^Ready/);
    await expect(playButton(ball)).toHaveText(/Play/);
    await expect(narrator(ball)).toHaveAttribute('aria-live', 'polite');
    await expect(speed(ball, 'Slow')).toHaveAttribute('aria-pressed', 'true');
  });

  test('ball: just right settles at the bottom after 11 steps', async ({ page }) => {
    await page.goto(LESSON);
    const ball = await ready(sim(page, 'Roll the ball downhill'));
    await button(ball, 'Just right').click();
    await speed(ball, 'Fast').click();
    await playButton(ball).click();
    await waitForNarration(ball, /settled/);
    expect(await narration(ball)).toContain('Settled at the bottom after 11 steps');
    expect(await moments(ball)).toContain('Settled at the bottom');
  });

  test('ball: chaos mode logs overshoot, loss going up and the explosion', async ({ page }) => {
    await page.goto(LESSON);
    const ball = await ready(sim(page, 'Roll the ball downhill'));
    await button(ball, 'Chaos mode').click();
    await speed(ball, 'Fast').click();
    await playButton(ball).click();
    await waitForNarration(ball, /exploded/);
    const log = await moments(ball);
    expect(log).toMatch(/past the bottom/);
    expect(log).toMatch(/Loss went up/);
    expect(log).toMatch(/Exploded/);
    expect(await narration(ball)).toMatch(/above lr = 1\b/); // the bowl's chaos lr, from facts.json
  });

  test('ball: → steps and Space toggles play when the sim has focus', async ({ page }) => {
    await page.goto(LESSON);
    const ball = await ready(sim(page, 'Roll the ball downhill'));
    await ball.getByRole('img', { name: /A loss curve/ }).focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowRight');
    await expect(ball.getByText(/^step 2 ·/)).toBeVisible();
    await page.keyboard.press(' ');
    await expect(playButton(ball)).toHaveText(/Pause/);
    await page.keyboard.press(' ');
    await expect(playButton(ball)).toHaveText(/Play/);
  });

  test('bumpy: stuck in a dip ends in a local minimum', async ({ page }) => {
    await page.goto(LESSON);
    const bumpy = await ready(sim(page, 'Bumpy hills: local minima'));
    await button(bumpy, 'Stuck in a dip').click();
    await speed(bumpy, 'Fast').click();
    await playButton(bumpy).click();
    await waitForNarration(bumpy, /stuck/);
    expect(await narration(bumpy)).toMatch(/local minimum/);
    expect(await moments(bumpy)).toMatch(/local minimum/);
  });

  test('contour: just right converges in 230, zig-zag in 151, chaos explodes', async ({ page }) => {
    await page.goto(LESSON);
    const contour = await ready(sim(page, 'Fit the line, walk the bowl'));
    await speed(contour, 'Fast').click();

    await button(contour, 'Just right').click();
    await playButton(contour).click();
    await waitForNarration(contour, /converged/);
    expect(await narration(contour)).toContain('Converged after 230 steps');

    await button(contour, 'Zig-zag').click();
    await playButton(contour).click();
    await waitForNarration(contour, /converged/);
    expect(await narration(contour)).toContain('after 151 steps');
    expect(await moments(contour)).toMatch(/Zig-zagging/);

    await button(contour, 'Chaos mode').click();
    await playButton(contour).click();
    await waitForNarration(contour, /exploded/);
    const log = await moments(contour);
    expect(log).toMatch(/Exploded/);
    expect(log).toMatch(/Loss went up/);
  });

  test('optimizer race: phases, arrival order from facts, chaos threshold', async ({ page }) => {
    await page.goto(LESSON);
    const race = await ready(sim(page, 'The optimizer race'));
    expect(await narration(race)).toMatch(/^Ready/);
    await stepButton(race).click();
    expect(await narration(race)).toMatch(/Phase 1 of 3/);

    await speed(race, 'Fast').click();
    await playButton(race).click();
    await waitForNarration(race, /Phase 3 of 3/);
    expect(await narration(race)).toContain('at lr 0.1: Momentum, then Adam, then SGD');
    expect(await moments(race)).toContain('SGD reached the minimum (loss below 0.01) in 280 steps');

    const lr = race.getByRole('slider', { name: /Learning rate/ });
    await lr.focus();
    await page.keyboard.press('End');
    await expect(race.getByText(/chaos zone/)).toBeVisible();
    await button(race, /Reset/).click();
    await playButton(race).click();
    await expect(race.getByRole('list', { name: 'Key moments' })).toContainText('SGD blew up', { timeout: 30_000 });

    await lr.focus();
    for (let i = 0; i < 5; i++) await page.keyboard.press('ArrowLeft'); // below the facts.json threshold
    await expect(race.getByText(/chaos zone/)).toHaveCount(0);
  });
});

test.describe('autograd lesson sims', () => {
  test('both backprop graphs are on the page and step independently', async ({ page }) => {
    await page.goto(AUTOGRAD);
    await expect(page.getByRole('region', { name: /: interactive simulation$/ })).toHaveCount(2);
    const chain = await ready(sim(page, 'Backprop as a chain of blame'));
    const shared = await ready(sim(page, 'One knob, used twice'));
    await button(chain, /^Next/).click();
    expect(await narration(chain)).toMatch(/Forward 1 of 4/);
    expect(await narration(shared)).toMatch(/Round 1 · setup.*used twice/);
    await button(shared, /^Next/).click();
    expect(await narration(shared)).toMatch(/Forward 1 of 3/);
    expect(await narration(chain)).toMatch(/Forward 1 of 4/);
  });
});

test.describe('tensors lesson sims', () => {
  test('the reshape sim is on the page and works there', async ({ page }) => {
    await page.goto(TENSORS);
    await expect(page.getByRole('region', { name: /: interactive simulation$/ })).toHaveCount(1);
    const rs = await ready(sim(page, 'Same numbers, new shape'));
    await button(rs, '(4, 3)').click();
    expect(await narration(rs)).toMatch(/\(2, 6\) → \(4, 3\).*4 rows of 3/);
  });
});

test.describe('broadcasting lesson sims', () => {
  test('both sims are on the page and work independently', async ({ page }) => {
    await page.goto(BROADCAST);
    await expect(page.getByRole('region', { name: /: interactive simulation$/ })).toHaveCount(2);
    const bc = await ready(sim(page, 'Stretch to fit'));
    const mm = await ready(sim(page, 'Row meets column'));
    await button(bc, /^Next/).click();
    expect(await narration(bc)).toMatch(/Step 2 · line up the shapes/);
    await stepButton(mm).click();
    expect(await narration(mm)).toMatch(/Cell 1 of 4 · beat 1/);
    expect(await narration(bc)).toMatch(/Step 2 · line up the shapes/);
  });
});

test.describe('regression lesson sims', () => {
  test('before and after scaling: same learning rate, far fewer steps; one step at lr 0.5', async ({ page }) => {
    await page.goto(REGRESSION);
    await expect(page.getByRole('region', { name: /: interactive simulation$/ })).toHaveCount(3);

    const before = await ready(sim(page, "Before: lesson 1's valley"));
    await speed(before, 'Fast').click();
    await button(before, 'Just right').click();
    await playButton(before).click();
    await waitForNarration(before, /converged/);
    expect(await narration(before)).toContain('Converged after 230 steps'); // lesson 1 facts presetSteps.good

    const after = await ready(sim(page, 'After: the same data, rescaled'));
    await speed(after, 'Fast').click();
    await button(after, "Lesson 1's learning rate").click();
    await playButton(after).click();
    await waitForNarration(after, /converged/);
    const steps = Number((await narration(after)).match(/Converged after (\d+) steps/)![1]);
    expect(steps).toBeLessThan(230 / 4); // facts.json presetSteps.good, checked exactly by the lesson's sims.test.ts

    await button(after, 'One step').click();
    await playButton(after).click();
    await waitForNarration(after, /converged/);
    expect(await narration(after)).toContain('Converged after 2 steps');

    await button(after, 'Chaos mode').click();
    await playButton(after).click();
    await waitForNarration(after, /exploded/);
  });
});

test.describe('gallery sims', () => {
  test('backprop: Back/Next walk the round, keys work, numbers match autograd', async ({ page }) => {
    await page.goto('/gallery/backprop/');
    const bp = await ready(sim(page, 'Backprop as a chain of blame'));
    await expect(bp.getByText('step 1 of 11')).toBeVisible();
    await expect(button(bp, /Back/)).toBeDisabled();
    for (let i = 0; i < 9; i++) await button(bp, /^Next/).click();
    expect(await narration(bp)).toMatch(/Backward 5 of 5.*= -18\.00/);
    const graph = bp.getByRole('img', { name: /Computation graph/ });
    await expect(graph).toContainText('∂L/∂w = -18.00');

    await graph.focus();
    await page.keyboard.press('ArrowLeft');
    expect(await narration(bp)).toMatch(/Backward 4 of 5/);
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowRight');
    await expect(button(bp, 'Apply update')).toBeVisible();
    await page.keyboard.press('ArrowRight');
    expect(await narration(bp)).toMatch(/Round 2 · setup.*reset to zero/);

    await button(bp, /Skip 10 rounds/).click();
    expect(await narration(bp)).toMatch(/Skipped ahead 10 rounds/);
  });

  test('backprop (one knob, used twice): the two branches add into w.grad', async ({ page }) => {
    await page.goto('/gallery/backprop/');
    const bp = await ready(sim(page, 'One knob, used twice'));
    await expect(bp.getByText('step 1 of 10')).toBeVisible();
    const graph = bp.getByRole('img', { name: /Computation graph/ });
    for (let i = 0; i < 7; i++) await button(bp, /^Next/).click();
    expect(await narration(bp)).toMatch(/Backward 4 of 5.*so far/);
    await expect(graph).toContainText('so far: -4.00');
    await button(bp, /^Next/).click();
    expect(await narration(bp)).toMatch(/Backward 5 of 5.*\(-4\.00\) \+ \(-12\.00\) = -16\.00/); // facts.json shared.startBlames / startGrad
    await expect(graph).toContainText('∂L/∂w = -16.00');
    await expect(graph).not.toContainText('so far');

    await button(bp, /^Next/).click();
    await button(bp, 'Apply update').click();
    expect(await narration(bp)).toMatch(/Round 2 · setup.*reset to zero/);
    await button(bp, /Skip 10 rounds/).click();
    expect(await narration(bp)).toMatch(/can't reach 0/);
    for (let i = 0; i < 9; i++) await button(bp, /^(Next|Apply update)/).click();
    expect(await narration(bp)).toMatch(/branches disagree/);
  });

  test('reshape: memory never moves, the grid does, bad shapes get the real error', async ({ page }) => {
    await page.goto('/gallery/reshape/');
    const rs = await ready(sim(page, 'Same numbers, new shape'));
    expect(await narration(rs)).toMatch(/^Ready/);
    await expect(playButton(rs)).toHaveText(/Play/);
    await expect(speed(rs, 'Slow')).toHaveAttribute('aria-pressed', 'true');
    const stage = rs.getByRole('img', { name: /numbers in memory/ });
    await expect(stage).toContainText('read as shape (2, 6): 2 rows of 6');

    await button(rs, '(3, 4)').click();
    expect(await narration(rs)).toMatch(/\(2, 6\) → \(3, 4\).*nothing moved.*3 rows of 4/);
    await expect(stage).toContainText('read as shape (3, 4)');

    // → steps through memory when the diagram has focus; position 4 wraps to row 1.
    await stage.focus();
    for (let i = 0; i < 5; i++) await page.keyboard.press('ArrowRight');
    expect(await narration(rs)).toMatch(/Memory position 4 of 11Row 1, column 0.*4 = 1 × 4 \+ 0.*wrapped/);
    await expect(rs.getByText('memory position 4 is at index [1, 0]')).toBeVisible();

    await button(rs, '(3, -1)').click();
    expect(await narration(rs)).toMatch(/12 ÷ 3 = 4/);

    await button(rs, /5, 3/).click();
    expect(await narration(rs)).toContain("RuntimeError: shape '[5, 3]' is invalid for input of size 12"); // facts.json badErrorText
    await expect(stage).toContainText('(5, 3) rejected: it needs 15 numbers, there are 12');
    expect(await moments(rs)).toMatch(/\(5, 3\).*needs 15 numbers/);

    await rs.getByRole('textbox', { name: 'Your own shape' }).fill('2, -1, 3');
    await page.keyboard.press('Enter');
    await expect(stage).toContainText('read as shape (2, 2, 3): 2 blocks, each 2 rows of 3');

    await speed(rs, 'Fast').click();
    await playButton(rs).click();
    await waitForNarration(rs, /Memory position 11 of 11/);
    expect(await moments(rs)).toContain('Walked all 12 numbers in memory order');
  });

  test('broadcast: line up, compare, stretch, combine; the trap and the real error', async ({ page }) => {
    await page.goto('/gallery/broadcast/');
    const bc = await ready(sim(page, 'Stretch to fit'));
    const stage = bc.getByRole('img', { name: /Two tensors drawn as grids/ });
    await expect(bc.getByText('step 1 of 5')).toBeVisible();
    await expect(button(bc, /Back/)).toBeDisabled();
    expect(await narration(bc)).toMatch(/Step 1 · meet the tensors\(2, 3\) \+ \(3,\)/);

    await stage.focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowRight');
    expect(await narration(bc)).toMatch(/Step 3 · compare each column.*a missing size counts as 1.*shape \(2, 3\)/);
    await expect(stage).toContainText('✓ 1 → 2');
    await page.keyboard.press('ArrowRight');
    await expect(stage).toContainText('faded cells are ghosts');
    await page.keyboard.press('ArrowRight');
    expect(await narration(bc)).toMatch(/6 \+ 30 = 36/);
    await page.keyboard.press('ArrowLeft');
    expect(await narration(bc)).toMatch(/Step 4 · stretch/);

    await button(bc, /row − column/).click();
    for (let i = 0; i < 4; i++) await button(bc, /^Next/).click();
    expect(await narration(bc)).toMatch(/You got 9.*No error, no warning/); // facts.json trapGot.count
    await expect(stage).toContainText('result (3, 3)');

    await button(bc, /\(2, 3\) \+ \(2,\)/).click();
    await expect(bc.getByText('step 1 of 4')).toBeVisible();
    for (let i = 0; i < 3; i++) await button(bc, /^Next/).click();
    expect(await narration(bc)).toContain('RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1'); // facts.json badErrorText
  });

  test('matmul: two beats per cell, the pizza line, the real error', async ({ page }) => {
    await page.goto('/gallery/matmul/');
    const mm = await ready(sim(page, 'Row meets column'));
    const stage = mm.getByRole('img', { name: /Two grids of numbers/ });
    expect(await narration(mm)).toMatch(/^Ready/);
    await expect(playButton(mm)).toHaveText(/Play/);
    await expect(speed(mm, 'Slow')).toHaveAttribute('aria-pressed', 'true');
    await expect(stage).toContainText('inner sizes: 3 and 3 match');

    await stage.focus();
    await page.keyboard.press('ArrowRight');
    expect(await narration(mm)).toMatch(/Cell 1 of 4 · beat 1: pickRow 0 of a, column 0 of b/);
    await page.keyboard.press('ArrowRight');
    expect(await narration(mm)).toMatch(/1×7 \+ 2×9 \+ 3×11 = 58/);
    await expect(stage).toContainText('1×7 + 2×9 + 3×11 = 58');
    expect(await moments(mm)).toContain('First cell');

    await button(mm, /deliveries at once/).click();
    await speed(mm, 'Fast').click();
    await playButton(mm).click();
    await waitForNarration(mm, /^Done/);
    expect(await narration(mm)).toContain("lesson 1's line, for 4 deliveries in one go");
    await expect(stage).toContainText('0.5×5 + 1×8 = 10.5');

    await button(mm, /\(2, 3\) @ \(2, 3\)/).click();
    await stepButton(mm).click();
    expect(await narration(mm)).toContain('RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)'); // facts.json badErrorText
    expect(await moments(mm)).toMatch(/inner sizes 3 and 2 differ/);
  });

  test('squares: descent reaches the best line; one bad delivery dominates; points can be moved without a mouse', async ({ page }) => {
    await page.goto('/gallery/squares/');
    const sq = await ready(sim(page, 'The line that makes the squares smallest'));
    expect(await narration(sq)).toMatch(/^Ready/);
    await expect(playButton(sq)).toHaveText(/Play/);
    await expect(speed(sq, 'Slow')).toHaveAttribute('aria-pressed', 'true');

    await speed(sq, 'Fast').click();
    await playButton(sq).click();
    await waitForNarration(sq, /converged/);
    expect(await narration(sq)).toContain('On the best line after 197 steps'); // facts.json presets.normal.run.steps
    expect(await narration(sq)).toContain('9.4 min + 4.6 min per km');

    await button(sq, /Reset/).click();
    await button(sq, /One awful delivery/).click();
    expect(await narration(sq)).toMatch(/The 1\.9 km delivery now took 42\.0 minutes.*14\.0 min \+ 3\.9 min per km/);
    expect(await moments(sq)).toMatch(/One delivery dominates.*86% of the loss/); // facts.json presets.middle.largestSharePercent
    await playButton(sq).click();
    await waitForNarration(sq, /converged/);
    expect(await narration(sq)).toContain('after 209 steps'); // facts.json presets.middle.run.steps

    // Keyboard-friendly way to move a point: pick it, then nudge it.
    await button(sq, /Reset/).click();
    await button(sq, 'Pick next point').click();
    expect(await narration(sq)).toMatch(/The 1 km delivery \(13\.5 minutes\)/);
    await button(sq, /min later/).click();
    expect(await narration(sq)).toMatch(/The 1 km delivery now took 15\.5 minutes/);

    // Dragging a dot with the pointer changes the data too.
    const canvas = sq.getByRole('img', { name: /Scatter plot of delivery minutes/ });
    const box = (await canvas.boundingBox())!;
    const px = (v: number) => box.x + 40 + ((v - 0) / 4) * (box.width - 52);
    const py = (v: number) => box.y + box.height - 34 - (v / 50) * (box.height - 46);
    await page.mouse.move(px(3.6), py(24.7));
    await page.mouse.down();
    await page.mouse.move(px(3.6), py(40), { steps: 5 });
    await page.mouse.up();
    expect(await narration(sq)).toMatch(/The 3\.6 km delivery now took (39|40|41)\.\d minutes.*You dragged it/);
  });

  test('convolution: beats, Back, interesting window, done narration from facts', async ({ page }) => {
    await page.goto('/gallery/convolution/');
    const cv = await ready(sim(page, 'Convolution, one window at a time'));
    expect(await narration(cv)).toMatch(/^Ready/);
    for (let i = 0; i < 3; i++) await stepButton(cv).click();
    expect(await narration(cv)).toMatch(/Window 1 of 100 · beat 3: add up/);
    await button(cv, /Back/).click();
    expect(await narration(cv)).toMatch(/beat 2: multiply/);
    await button(cv, 'Next interesting window').click();
    expect(await narration(cv)).toMatch(/Add the products/);

    await speed(cv, 'Fast').click();
    await playButton(cv).click();
    await waitForNarration(cv, /Done/);
    const n = await narration(cv);
    expect(n).toContain('12 − 3 + 1 = 10');
    expect(n).toContain('middle of the crossbar stayed 0');
  });

  test('neural network: first epoch logged, trains, milestones logged', async ({ page }) => {
    await page.goto('/gallery/neural-network/');
    const nn = await ready(sim(page, 'Watch a network learn'));
    expect(await narration(nn)).toMatch(/^Epoch 0/);
    await stepButton(nn, '1 epoch').click();
    expect(await moments(nn)).toContain('First weight update');
    await speed(nn, 'Fast').click();
    await playButton(nn).click();
    await expect(nn.getByText(/^epoch (\d{3,})$/)).toBeVisible({ timeout: 30_000 });
    await playButton(nn).click();
    await expect(nn.getByText(/^accuracy \d+%$/)).toBeVisible();
    expect(await moments(nn)).toMatch(/Accuracy passed|100% accuracy/);
  });

  test('reduced motion: sims still step', async ({ browser }) => {
    const ctx = await browser.newContext({ reducedMotion: 'reduce' });
    const page = await ctx.newPage();
    await page.goto('/gallery/optimizer-race/');
    const race = await ready(sim(page, 'The optimizer race'));
    await stepButton(race).click();
    await expect(race.getByText('step 1', { exact: true })).toBeVisible();
    await ctx.close();
  });
});

test('no errors on any sim page', async ({ page }) => {
  const errors = collectErrors(page);
  for (const path of [LESSON, AUTOGRAD, TENSORS, BROADCAST, REGRESSION, '/gallery/reshape/', '/gallery/broadcast/', '/gallery/matmul/', '/gallery/squares/', '/gallery/optimizer-race/', '/gallery/backprop/', '/gallery/convolution/', '/gallery/neural-network/']) {
    await page.goto(path);
    for (const s of await page.getByRole('region', { name: /: interactive simulation$/ }).all()) await ready(s);
  }
  expect(errors).toEqual([]);
});
