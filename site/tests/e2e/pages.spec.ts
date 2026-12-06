/**
 * Page-level checks: in-browser Python (Pyodide), the quiz, facts-driven lesson
 * text, offline-after-load, and phone layout in both themes.
 */
import { expect, test } from '@playwright/test';
import { collectErrors, pyCell, ready, runCell } from './helpers';

const LESSON = '/foundations/gradient-descent/';
const AUTOGRAD = '/foundations/autograd/';
const TENSORS = '/foundations/tensors-shapes/';
const BROADCAST = '/foundations/broadcasting-matmul/';
const REGRESSION = '/foundations/linear-regression/';
const NL = String.fromCharCode(10);

test('lesson loads nothing from other sites (works offline after load, except Pyodide)', async ({ page }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (!r.url().startsWith('http://127.0.0.1')) external.push(r.url());
  });
  await page.goto(LESSON, { waitUntil: 'networkidle' });
  expect(external).toEqual([]);
});

test('Pyodide: from-scratch cell prints loss, w and b at the same moment', async ({ page }) => {
  await page.goto(LESSON);
  const out = await runCell(pyCell(page, 'Gradient descent from scratch'));
  expect(out).toMatch(/step\s+0\s+loss\s+353\.565\s+w\s+0\.000\s+b\s+0\.000/);
});

test('Pyodide: challenge fails as written, passes when solved', async ({ page }) => {
  await page.goto(LESSON);
  const cell = pyCell(page, 'Challenge: rainy-day chai');
  expect(await runCell(cell)).toContain('❌');
  const editor = cell.getByRole('textbox', { name: 'Python code, editable' });
  const code = (await editor.inputValue())
    .replace('grad_w = 0.0', 'grad_w = np.mean(2 * error * rain_hours)')
    .replace('grad_b = 0.0', 'grad_b = np.mean(2 * error)')
    .replace('w = w\n', 'w = w - lr * grad_w\n')
    .replace('b = b\n', 'b = b - lr * grad_b\n');
  await editor.fill(code);
  expect(await runCell(cell)).toContain('✅');
});

test('Pyodide: the valley nerd note runs and matches facts', async ({ page }) => {
  await page.goto(LESSON);
  await page.getByText('Nerd corner: exactly how lopsided is this valley?').click();
  const out = await runCell(pyCell(page, 'Measure the valley'));
  expect(out).toContain('36x steeper');
  expect(out).toContain('= 0.168');
});

test('Pyodide: Stop kills an infinite loop and Python restarts', async ({ page }) => {
  await page.goto(LESSON);
  const cell = pyCell(page, 'Score a guess');
  await cell.scrollIntoViewIfNeeded();
  await cell.getByRole('textbox', { name: 'Python code, editable' }).fill('while True:\n    pass\n');
  await cell.getByRole('button', { name: /Run$/ }).click();
  const stop = cell.getByRole('button', { name: /Stop/ });
  await expect(stop).toBeVisible({ timeout: 120_000 });
  await page.waitForTimeout(1000);
  await stop.click();
  await expect(cell.getByRole('status')).toHaveText(/Stopped/);
  await cell.getByRole('button', { name: /Reset code/ }).click();
  expect(await runCell(cell)).toContain('Loss (mean squared error) = 54.12');
});

test('autograd: lesson loads nothing from other sites', async ({ page }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (!r.url().startsWith('http://127.0.0.1')) external.push(r.url());
  });
  await page.goto(AUTOGRAD, { waitUntil: 'networkidle' });
  expect(external).toEqual([]);
});

test('autograd Pyodide: the Value class reproduces both sims', async ({ page }) => {
  await page.goto(AUTOGRAD);
  const out = await runCell(pyCell(page, 'Autograd in about 60 lines'));
  expect(out).toContain('one neuron:  loss = 20.25,  w.grad = -18.0,  b.grad = -9.0');
  expect(out).toContain('used twice:  loss = 13.0,  w.grad = -16.0');
});

test('autograd Pyodide: training on Values prints lesson 1\'s numbers', async ({ page }) => {
  await page.goto(AUTOGRAD);
  const out = await runCell(pyCell(page, "Lesson 1's training loop, no slope formulas"));
  expect(out).toMatch(/step\s+0\s+loss\s+353\.565\s+w\s+0\.000\s+b\s+0\.000/);
  expect(out).toContain('Learned: delivery takes 8.33 min + 4.84 min per km');
});

test('autograd Pyodide: challenge fails as written, passes when solved', async ({ page }) => {
  await page.goto(AUTOGRAD);
  const cell = pyCell(page, 'Challenge: add tanh');
  expect(await runCell(cell)).toContain('❌');
  const editor = cell.getByRole('textbox', { name: 'Python code, editable' });
  const code = (await editor.inputValue())
    .replace('out = Value(0.0, (self,))', 'out = Value(math.tanh(self.data), (self,))')
    .replace('self.grad += 0.0', 'self.grad += (1 - out.data**2) * out.grad');
  await editor.fill(code);
  expect(await runCell(cell)).toContain('✅');
});

test('autograd: lesson text renders numbers from facts', async ({ page }) => {
  await page.goto(AUTOGRAD);
  const main = (await page.getByRole('main').textContent())!.replace(/\s+/g, ' ');
  expect(main).toContain('3 knobs, 6 loss computations');
  expect(main).toContain('w holds -18 and b holds -9');
  expect(main).toMatch(/They.re added: -16\./); // the page typesets a curly apostrophe
  expect(main).toContain('8.33 minutes + 4.84 minutes per km');
  expect(main).toMatch(/after loss2\.backward\(\):\s+w\.grad = -16\.0/);
});

test('tensors: lesson loads nothing from other sites', async ({ page }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (!r.url().startsWith('http://127.0.0.1')) external.push(r.url());
  });
  await page.goto(TENSORS, { waitUntil: 'networkidle' });
  expect(external).toEqual([]);
});

test('tensors Pyodide: MiniTensor finds 7 three ways and shares memory', async ({ page }) => {
  await page.goto(TENSORS);
  const out = await runCell(pyCell(page, 'A tensor is a list plus a shape'));
  expect(out).toContain('t is (3, 4) with strides [4, 1] -> t[1, 3] = 7');
  expect(out).toContain('cube is (2, 2, 3) with strides [6, 3, 1] -> cube[1, 0, 1] = 7');
  expect(out).toContain("ValueError: shape '[5, 3]' is invalid for input of size 12");
});

test('tensors Pyodide: NumPy indexing cell runs', async ({ page }) => {
  await page.goto(TENSORS);
  const out = await runCell(pyCell(page, 'Picking things out'));
  expect(out).toMatch(/t\[:, 0\]\s+a whole column\s+-> \[0 4 8\]\s+shape \(3,\)/);
});

test('tensors Pyodide: challenge fails as written, passes when solved', async ({ page }) => {
  await page.goto(TENSORS);
  const cell = pyCell(page, 'Challenge: un-squash the photos');
  expect(await runCell(cell)).toContain('❌');
  const editor = cell.getByRole('textbox', { name: 'Python code, editable' });
  const code = (await editor.inputValue())
    .replace('photos = flat' + NL, 'photos = flat.reshape(2, 3, 4)' + NL)
    .replace('corner = None', 'corner = photos[1, 2, 3]')
    .replace('left_edges = None' + NL, 'left_edges = photos[:, :, 0]' + NL);
  await editor.fill(code);
  expect(await runCell(cell)).toContain('✅');
});

test('tensors: lesson text renders numbers from facts', async ({ page }) => {
  await page.goto(TENSORS);
  const main = (await page.getByRole('main').textContent())!.replace(/\s+/g, ' ');
  expect(main).toContain('Row 1, column 3 is position 1 × 4 + 3 = 7');
  expect(main).toContain('12 numbers in 3 rows must be 4 per row');
  expect(main).toContain('That box needs 15 numbers');
  expect(main).toContain('so the strides are [4, 1]');
  expect(main).toContain('a single number, 0.922');
});

test('broadcasting: lesson loads nothing from other sites', async ({ page }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (!r.url().startsWith('http://127.0.0.1')) external.push(r.url());
  });
  await page.goto(BROADCAST, { waitUntil: 'networkidle' });
  expect(external).toEqual([]);
});

test('broadcasting Pyodide: our rule agrees with NumPy on every pair', async ({ page }) => {
  await page.goto(BROADCAST);
  const out = await runCell(pyCell(page, 'The whole rule'));
  expect(out).toMatch(/\(3,\)\s+with \(3, 1\) -> \(3, 3\)\s+NumPy says: \(3, 3\)/);
  expect(out).toMatch(/no: 3 and 2 differ, and neither is 1\s+NumPy says: refused/);
});

test('broadcasting Pyodide: three loops equal @, and the bill is a matmul', async ({ page }) => {
  await page.goto(BROADCAST);
  expect(await runCell(pyCell(page, 'Every row meets every column'))).toContain('three loops: [[58, 64], [139, 154]]');
  const bill = await runCell(pyCell(page, 'One @ instead of all the loops'));
  expect(bill).toContain('totals: [18. 22. 30. 50.]');
  expect(bill).toContain('same as w * distance + b? True');
});

test('broadcasting Pyodide: challenge fails as written, passes when solved', async ({ page }) => {
  await page.goto(BROADCAST);
  const cell = pyCell(page, 'Challenge: fire the loops');
  expect(await runCell(cell)).toContain('❌');
  const editor = cell.getByRole('textbox', { name: 'Python code, editable' });
  const code = (await editor.inputValue())
    .replace('totals = None', 'totals = orders @ prices + fee')
    .replace('discounted = None', 'discounted = orders * prices * (1 - discount[:, np.newaxis])');
  await editor.fill(code);
  expect(await runCell(cell)).toContain('✅');
});

test('broadcasting: lesson text renders numbers from facts', async ({ page }) => {
  await page.goto(BROADCAST);
  const main = (await page.getByRole('main').textContent())!.replace(/\s+/g, ' ');
  expect(main).toContain('Two tensors with 3 numbers each give a result with 9');
  expect(main).toContain('The first cell is 58');
  expect(main).toContain('The totals are 18, 22, 30, 50');
  expect(main).toContain('The loss is 0.922');
  expect(main).toContain('The loss is 8.667 when it should be 0.667');
});

test('regression: lesson loads nothing from other sites', async ({ page }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (!r.url().startsWith('http://127.0.0.1')) external.push(r.url());
  });
  await page.goto(REGRESSION, { waitUntil: 'networkidle' });
  expect(external).toEqual([]);
});

test('regression Pyodide: unscaled data explodes, scaled data reaches the exact answer', async ({ page }) => {
  await page.goto(REGRESSION);
  const boom = await runCell(pyCell(page, "Lesson 1's loop, on this week's data"));
  expect(boom).toMatch(/step 5\s+loss 5\.13e\+62/);
  const scaled = await runCell(pyCell(page, 'Scale first, then train'));
  expect(scaled).toContain('Learned: 7.15 min + 5.01 min per km + 1.20 min per pizza');
  expect(scaled).toContain('Exact:   7.15 min + 5.01 min per km + 1.20 min per pizza');
});

test('regression Pyodide: challenge fails as written, passes when solved', async ({ page }) => {
  await page.goto(REGRESSION);
  const cell = pyCell(page, 'Challenge: when will it arrive?');
  expect(await runCell(cell)).toContain('❌');
  const editor = cell.getByRole('textbox', { name: 'Python code, editable' });
  const code = (await editor.inputValue())
    .replace('new_scaled = new_delivery', 'new_scaled = (new_delivery - mean) / spread')
    .replace('predicted = None', 'predicted = new_scaled @ w + b');
  await editor.fill(code);
  expect(await runCell(cell)).toContain('✅');
});

test('regression: lesson text renders numbers from facts', async ({ page }) => {
  await page.goto(REGRESSION);
  const main = (await page.getByRole('main').textContent())!.replace(/\s+/g, ' ');
  expect(main).toContain('After 5 steps the loss has 63 digits');
  expect(main).toContain('about 36 times steeper across than along');
  expect(main).toContain('7.15 minutes + 5.01 per km + 1.20 per pizza');
  expect(main).toContain('About 20.8 minutes');
  expect(main).toContain('every delivery is predicted to take 20.04 minutes');
});

test('quiz: wrong and right answers both explain themselves', async ({ page }) => {
  await page.goto(LESSON);
  const q1 = page.getByRole('region', { name: 'Quick quiz' }).getByRole('group', { name: /slope is negative/ });
  // Every option has its own explanation; only the picked one is shown.
  await q1.getByRole('radio', { name: 'Decreases it' }).check();
  await expect(q1.getByText(/That would walk uphill/)).toBeVisible();
  await expect(q1.getByText(/At the bottom the slope is/)).toBeHidden();
  await q1.getByRole('radio', { name: 'Increases it' }).check();
  await expect(q1.getByText(/A negative slope means the loss goes/)).toBeVisible();
  await expect(q1.getByText(/That would walk uphill/)).toBeHidden();
});

test('lesson text renders numbers from facts', async ({ page }) => {
  await page.goto(LESSON);
  const main = (await page.getByRole('main').textContent())!.replace(/\s+/g, ' ');
  expect(main).toContain('the arrival order is Momentum, then Adam, then SGD (46, 119 and 280 steps)');
  expect(main).toContain('why chaos starts at exactly 1 for this curve');
  expect(main).toContain('tune the learning rate right up to the edge');
  expect(main).toMatch(/lr 1\.0\s+SGD\s+blew up at step 9/);
});

const PAGES = ['/', LESSON, AUTOGRAD, TENSORS, BROADCAST, REGRESSION, '/gallery/', '/gallery/optimizer-race/', '/gallery/backprop/', '/gallery/reshape/', '/gallery/broadcast/', '/gallery/matmul/', '/gallery/squares/', '/gallery/convolution/', '/gallery/neural-network/'];
for (const theme of ['light', 'dark'] as const) {
  for (const path of PAGES) {
    test(`375px ${theme} ${path}: no horizontal page scroll, no errors`, async ({ browser }) => {
      const ctx = await browser.newContext({ viewport: { width: 375, height: 812 }, colorScheme: theme });
      const page = await ctx.newPage();
      const errors = collectErrors(page);
      await page.goto(path);
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
      for (const s of await page.getByRole('region', { name: /: interactive simulation$/ }).all()) await ready(s);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow).toBeLessThanOrEqual(0);
      expect(errors).toEqual([]);
      await ctx.close();
    });
  }
}
