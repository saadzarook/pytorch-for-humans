/**
 * Narration snapshots: the exact narrator strings (and key-moments log) for every
 * sim and every preset, walked through the same deterministic sequence:
 * starting state, after picking the preset, the first steps, and the end.
 *
 * Refactors must leave narration byte-identical; each test compares against its
 * committed file in tests/e2e/narration/. To change narration on purpose:
 *   UPDATE_NARRATION=1 npx playwright test narration
 * and review the JSON diff.
 */
import fs from 'node:fs';
import { expect, test, type Locator, type Page } from '@playwright/test';
import { button, moments, narration, playButton, ready, sim, speed, stepButton, waitForNarration } from './helpers';

type Snapshot = Record<string, string[]>;

function compare(name: string, actual: Snapshot) {
  const file = new URL(`./narration/${name}.json`, import.meta.url);
  if (process.env.UPDATE_NARRATION) {
    fs.mkdirSync(new URL('./narration/', import.meta.url), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(actual, null, 2) + '\n');
    return;
  }
  expect(actual).toEqual(JSON.parse(fs.readFileSync(file, 'utf8')));
}

async function playToEnd(s: Locator, end: RegExp) {
  await speed(s, 'Fast').click();
  await playButton(s).click();
  await waitForNarration(s, end, 120_000);
}

/** Continuous sims with a preset group: start, then per preset: picked, 3 steps, end state, log. */
async function walkPresets(page: Page, title: string, group: string, end: RegExp): Promise<Snapshot> {
  const s = await ready(sim(page, title));
  const rec: Snapshot = { start: [await narration(s)] };
  const presets = s.getByRole('group', { name: group });
  for (const name of (await presets.getByRole('button').allTextContents()).map((n) => n.trim())) {
    await presets.getByRole('button', { name, exact: true }).click();
    await speed(s, 'Slow').click();
    const seq = [await narration(s)];
    for (let i = 0; i < 3; i++) {
      await stepButton(s).click();
      seq.push(await narration(s));
    }
    await playToEnd(s, end);
    seq.push(await narration(s), `log: ${await moments(s)}`);
    rec[name] = seq;
  }
  return rec;
}

const LESSON = '/foundations/gradient-descent/';
test.describe.configure({ timeout: 300_000 });

test('narration: ball (smooth bowl)', async ({ page }) => {
  await page.goto(LESSON);
  compare('ball-bowl', await walkPresets(page, 'Roll the ball downhill', 'Presets', /settled|exploded|stuck|gave up/));
});

test('narration: ball (bumpy hills)', async ({ page }) => {
  await page.goto(LESSON);
  compare('ball-bumpy', await walkPresets(page, 'Bumpy hills: local minima', 'Presets', /settled|exploded|stuck|gave up/));
});

test('narration: contour', async ({ page }) => {
  await page.goto(LESSON);
  compare('contour', await walkPresets(page, 'Fit the line, walk the bowl', 'Learning-rate presets', /converged|exploded|out of time/));
});

test('narration: optimizer race (default lr, then lr 1)', async ({ page }) => {
  await page.goto('/gallery/optimizer-race/');
  const race = await ready(sim(page, 'The optimizer race'));
  const seq = [await narration(race)];
  for (let i = 0; i < 3; i++) {
    await stepButton(race).click();
    seq.push(await narration(race));
  }
  await playToEnd(race, /Phase 3 of 3|Game over/);
  seq.push(await narration(race), `log: ${await moments(race)}`);
  await race.getByRole('slider', { name: /Learning rate/ }).focus();
  await page.keyboard.press('End');
  await button(race, /Reset/).click();
  seq.push(await narration(race));
  await playButton(race).click();
  await waitForNarration(race, /Phase 3 of 3|Game over/);
  seq.push(await narration(race), `log: ${await moments(race)}`);
  compare('optimizer-race', { 'default lr, then lr 1': seq });
});

test('narration: backprop', async ({ page }) => {
  await page.goto('/gallery/backprop/');
  const bp = await ready(sim(page, 'Backprop as a chain of blame'));
  const seq = [await narration(bp)];
  for (let i = 0; i < 11; i++) {
    await button(bp, /^(Next|Apply update)/).click();
    seq.push(await narration(bp));
  }
  await button(bp, /Skip 10 rounds/).click();
  seq.push(await narration(bp));
  compare('backprop', { 'round 1, round 2 setup, skip': seq });
});

test('narration: backprop (one knob, used twice)', async ({ page }) => {
  await page.goto('/gallery/backprop/');
  const bp = await ready(sim(page, 'One knob, used twice'));
  const seq = [await narration(bp)];
  for (let i = 0; i < 10; i++) {
    await button(bp, /^(Next|Apply update)/).click();
    seq.push(await narration(bp));
  }
  await button(bp, /Skip 10 rounds/).click();
  seq.push(await narration(bp));
  // After skipping, the two branches disagree: walk to the step where their blames meet.
  for (let i = 0; i < 8; i++) await button(bp, /^(Next|Apply update)/).click();
  seq.push(await narration(bp));
  await button(bp, /^(Next|Apply update)/).click();
  seq.push(await narration(bp));
  compare('backprop-shared', { 'round 1, round 2 setup, skip, blames cancel': seq });
});

test('narration: reshape (every preset, a walk through memory, custom shapes)', async ({ page }) => {
  await page.goto('/gallery/reshape/');
  const rs = await ready(sim(page, 'Same numbers, new shape'));
  const rec: Snapshot = { start: [await narration(rs)] };
  const shapes = rs.getByRole('group', { name: 'Shapes' });
  const presets: string[] = [];
  for (const name of (await shapes.getByRole('button').allTextContents()).map((n) => n.trim())) {
    await shapes.getByRole('button', { name, exact: true }).click();
    presets.push(await narration(rs));
  }
  rec.presets = presets;

  await button(rs, /Reset/).click();
  await shapes.getByRole('button', { name: '(3, 4)', exact: true }).click();
  const walk = [await narration(rs)];
  for (let i = 0; i < 6; i++) {
    await stepButton(rs).click();
    walk.push(await narration(rs));
  }
  await shapes.getByRole('button', { name: '(2, 2, 3)', exact: true }).click();
  walk.push(await narration(rs));
  await stepButton(rs).click();
  walk.push(await narration(rs));
  await speed(rs, 'Fast').click();
  await playButton(rs).click();
  await waitForNarration(rs, /Memory position 11 of 11/);
  walk.push(await narration(rs), `log: ${await moments(rs)}`);
  rec['walk through (3, 4), then (2, 2, 3)'] = walk;

  const custom: string[] = [];
  for (const text of ['2, -1', '-1, -1', '5, -1', '1, 2, 2, 3', 'banana']) {
    await rs.getByRole('textbox', { name: 'Your own shape' }).fill(text);
    await button(rs, 'Reshape').click();
    custom.push(await narration(rs));
  }
  rec['custom shapes'] = custom;
  compare('reshape', rec);
});

test('narration: broadcast (every pair, every stage)', async ({ page }) => {
  await page.goto('/gallery/broadcast/');
  const bc = await ready(sim(page, 'Stretch to fit'));
  const rec: Snapshot = {};
  const pairs = bc.getByRole('group', { name: 'Pairs' });
  for (const name of (await pairs.getByRole('button').allTextContents()).map((n) => n.trim())) {
    await pairs.getByRole('button', { name, exact: true }).click();
    const seq = [await narration(bc)];
    while (!(await button(bc, /Start again/).count())) {
      await button(bc, /^Next/).click();
      seq.push(await narration(bc));
    }
    rec[name] = seq;
  }
  compare('broadcast', rec);
});

test('narration: matmul (every pair, first cell beat by beat, then the end)', async ({ page }) => {
  await page.goto('/gallery/matmul/');
  const mm = await ready(sim(page, 'Row meets column'));
  const rec: Snapshot = {};
  const pairs = mm.getByRole('group', { name: 'Pairs' });
  for (const name of (await pairs.getByRole('button').allTextContents()).map((n) => n.trim())) {
    await pairs.getByRole('button', { name, exact: true }).click();
    await speed(mm, 'Slow').click();
    const seq = [await narration(mm)];
    for (let i = 0; i < 2; i++) {
      await stepButton(mm).click();
      seq.push(await narration(mm));
    }
    // A one-cell result is already Done after two beats; pressing Play again would restart it.
    if (!/^(Error|Done)/.test(seq[seq.length - 1])) {
      await speed(mm, 'Fast').click();
      await playButton(mm).click();
      await waitForNarration(mm, /^Done/);
      seq.push(await narration(mm));
    }
    seq.push(`log: ${await moments(mm)}`);
    rec[name] = seq;
  }
  compare('matmul', rec);
});

test('narration: squares (each week: picked, first steps, converged)', async ({ page }) => {
  await page.goto('/gallery/squares/');
  const sq = await ready(sim(page, 'The line that makes the squares smallest'));
  const rec: Snapshot = { start: [await narration(sq)] };
  const weeks = sq.getByRole('group', { name: 'Weeks' });
  for (const name of (await weeks.getByRole('button').allTextContents()).map((n) => n.trim())) {
    await button(sq, /Reset/).click();
    await weeks.getByRole('button', { name, exact: true }).click();
    await speed(sq, 'Slow').click();
    const seq = [await narration(sq)];
    for (let i = 0; i < 2; i++) {
      await stepButton(sq).click();
      seq.push(await narration(sq));
    }
    await playToEnd(sq, /converged/);
    seq.push(await narration(sq), `log: ${await moments(sq)}`);
    rec[name] = seq;
  }
  await button(sq, /Reset/).click();
  await button(sq, 'Pick next point').click();
  const nudged = [await narration(sq)];
  for (let i = 0; i < 3; i++) await button(sq, /min later/).click();
  nudged.push(await narration(sq));
  rec['pick point 2, three nudges later'] = nudged;
  compare('squares', rec);
});

test('narration: convolution (every preset kernel)', async ({ page }) => {
  await page.goto('/gallery/convolution/');
  const cv = await ready(sim(page, 'Convolution, one window at a time'));
  const kernel = cv.getByRole('combobox', { name: 'Kernel' });
  const rec: Snapshot = {};
  for (const option of (await kernel.getByRole('option').allTextContents()).map((o) => o.trim())) {
    if (option === 'custom') continue;
    await kernel.selectOption({ label: option });
    await button(cv, /Restart/).click();
    await speed(cv, 'Slow').click();
    const seq = [await narration(cv)];
    for (let i = 0; i < 3; i++) {
      await stepButton(cv).click();
      seq.push(await narration(cv));
    }
    await button(cv, 'Next interesting window').click();
    seq.push(await narration(cv));
    await playToEnd(cv, /Done/);
    seq.push(await narration(cv));
    rec[option] = seq;
  }
  compare('convolution', rec);
});

test('narration: neural network (epochs 0-12)', async ({ page }) => {
  await page.goto('/gallery/neural-network/');
  const nn = await ready(sim(page, 'Watch a network learn'));
  const seq = [await narration(nn)];
  for (let i = 0; i < 12; i++) {
    await stepButton(nn, '1 epoch').click();
    seq.push(await narration(nn));
  }
  seq.push(`log: ${await moments(nn)}`);
  compare('neural-network', { 'epochs 0-12': seq });
});
