# Lesson roadmap

What gets written next, in order, and what "done" means for each lesson. Foundations is planned
in detail; Intermediate and Advanced are outlines that will change.

Sim ideas come from the concept table in `reference/ml-sim-lab.html`. Folder numbers only control
ordering (URLs drop the `NN-` prefix), so reordering later is cheap.

## Where things stand

| # | Lesson | Tier | Status | Sims |
| --- | --- | --- | --- | --- |
| 1 | Gradient descent | Foundations | ✅ Published | ball, contour, optimizer race (all built) |
| 2 | Autograd | Foundations | ✅ Published | backprop, both graphs (built) |
| 3 | Tensors & shapes | Foundations | ✅ Published | reshape (built) |
| 4 | Broadcasting & matmul | Foundations | ✅ Published | broadcasting, matmul (built) |
| 5 | Linear regression | Foundations | ✅ Published | squares (built), contour before/after (reused) |
| 6 | Mini-batches & the training loop | Foundations | ⏭️ **Next** | contour with batch size (extend) |
| 7 | Your first neural network | Foundations | Planned | neural network (built) |
| 8 | Overfitting & validation | Foundations | Planned | polynomial degree (new) |

Two sims are already built, tested against PyTorch and sitting in the gallery waiting for their
lesson: **neural network** (lesson 7) and **convolution** (Intermediate, CNNs).

Publishing the notebooks on Kaggle is tracked separately: see **Kaggle pushes** below.

### Promises lesson 1 already made

Each of these has to be paid off, and lesson 1 should link to the lesson that does it.

| Lesson 1 says | Paid off in |
| --- | --- |
| "Later lessons fix [zig-zag] properly with **feature scaling**" / "normalizing your inputs" | 5 ✅ |
| "Later you'll make this automatic, with *epochs* and *early stopping*" | 6 (epochs), 8 (early stopping) |
| "Mini-batches get their own lesson" | 6 |
| `nn.Linear` sneak peek: "You'll meet this properly in a later lesson" | 4 and 5 ✅ |
| `zero_grad()`: "adding is genuinely useful" | 2 ✅ |

## Kaggle pushes (by hand, whenever convenient)

Not a blocker for writing lessons. Every notebook already runs top to bottom in CI and can be
downloaded from its lesson page; this is only about publishing them on Kaggle. None has been
pushed yet. The steps are in `docs/LAUNCH.md` section 3 (it is written for lesson 1; swap in each
lesson's slug). One `python scripts/build_notebooks.py --kaggle` builds all of them, and one
`python scripts/kaggle_push.py` pushes all of them, privately.

For each notebook: private push, wait for it to run, check the rendered page, make it public.

- [ ] Lesson 1: `pytorch-for-humans-01-gradient-descent`
- [ ] Lesson 2: `pytorch-for-humans-02-autograd`
- [ ] Lesson 3: `pytorch-for-humans-03-tensors-shapes`
- [ ] Lesson 4: `pytorch-for-humans-04-broadcasting-matmul`
- [ ] Lesson 5: `pytorch-for-humans-05-linear-regression`
- [ ] After the first one is public: set the `KAGGLE_USERNAME` repository variable and re-run
      "Deploy site", so every lesson's **Open in Kaggle** button appears.

## 0. Before starting lesson 2

- [x] **Fix the red CI on `main`.** The last "Test code & notebooks" run (commit `a93deca`) ended
      `26 passed, 2 failed`: `site/src/sims/neural-network/golden.py` and
      `site/src/sims/optimizer-race/golden.py` produce a `golden.json` on Linux that differs from
      the one committed from Windows. Fix: make the staleness check in `scripts/test_snippets.py`
      compare generated numeric files with a **tolerance** instead of byte-for-byte, because
      every new sim will hit the same thing.
- [x] Change the README's "Add a lesson" example from `foundations 2 "Tensors"` to match this
      roadmap.

## Definition of done (every lesson)

- [ ] Scaffold: `python scripts/new_lesson.py foundations <N> "<Title>"`.
- [ ] `lesson.mdx` has all eight sections, 3 to 5 memes (text/CSS, explained), 3 to 5 quiz
      questions with a `why` on every option, further reading.
- [ ] `data.json` holds the datasets and every prose claim as a `check`; `facts.py` derives every
      quoted number. No computed number is typed into prose.
- [ ] Every code cell is a file under `snippets/`; browser snippets import only NumPy + stdlib;
      outputs regenerated with `python scripts/test_snippets.py --update`.
- [ ] `notebook.py` includes the same snippets and runs top to bottom on Kaggle CPU, offline.
- [ ] Graded challenge: `challenge_starter.py`, `challenge_solution.py`, `challenge_check.py`.
- [ ] Each new sim passes the `docs/SIM_STANDARD.md` checklist: `config.json` with claims,
      `math.ts`, `mount.ts`, `golden.py`/`facts.py` against real PyTorch (add the reference to
      `scripts/simref.py`), Vitest file, gallery page, Playwright narration snapshot.
- [ ] Gallery: replace "(coming soon)" / "upcoming" with a link to the lesson, in both
      `course/gallery/index.mdx` and the sim's own page.
- [ ] Back-links: earlier lessons' "later you'll…" lines link here; `course/index.mdx` lists it.
- [ ] Green locally: `test_snippets.py`, `npm run check`, `npm test`, `npm run build`,
      `npm run test:e2e`, `build_notebooks.py --execute`.
- [ ] Update the expected counts quoted in `docs/LAUNCH.md` (`28 passed`, `58 passed`,
      `41 passed`, `11 page(s) built`).
- [ ] Add the lesson to the **Kaggle pushes** list below (the push itself is done separately, by hand).

## Foundations

### 2. Autograd (written)

**Question it answers:** lesson 1's slope formulas were worked out by hand for a straight line.
How does `loss.backward()` get them for *any* model? Scalars only; no tensor shapes yet.

- [x] §1 Why: change the pizza model slightly (say, add a squared term) and the hand-derived
      formulas are useless. Nobody does this by hand for a million knobs.
- [x] §2 Analogy: the chain of blame (matches the sim's name). Each step asks "if I wiggled up a
      bit, how much would the loss change?" and passes the answer back. Chain rule = multiplying
      the blame along the chain, introduced through nudging, as in lesson 1.
- [x] §3 Sim: embed the existing `Backprop` sim (forward, backward, update on one neuron).
- [x] §3 Extend the `Backprop` sim with a **value used twice** case, so gradients visibly
      *add*. This is the honest explanation for why `.grad` accumulates. Needs new narration,
      claims in `config.json`, golden values, a Vitest case and a narration snapshot.
- [x] §4 From scratch: a tiny `Value` class (micrograd style) in pure Python: `+`, `*`, `**`, a
      `backward()` that walks the graph in reverse. It reproduces both sims, then runs lesson 1's
      pizza training loop and prints the same numbers step for step.
- [x] §5 PyTorch: the graph is built as you compute (`grad_fn`), leaf vs non-leaf, `backward()`,
      `torch.no_grad()`, `.detach()`. Same numbers as the from-scratch class.
- [x] §6 Broken (real error text from generated outputs): calling `backward()` twice on the same
      graph; `.grad` is `None` on a non-leaf; "does not require grad"; calling `.numpy()` on a
      tracked tensor; forgetting `zero_grad()`, now explained properly; keeping loss tensors.
- [x] §7 Challenge: add `tanh` to the `Value` class; the checker compares its gradient with
      nudging.
- [x] Housekeeping: gallery page 02 and index point here; lesson 1 §5 links here from the
      autograd paragraph.

### 3. Tensors & shapes (written)

**Question it answers:** what is the thing PyTorch does all its maths on, and why does every bug
turn out to be a shape bug?

- [x] Content: creating tensors, `shape` / `dtype` / `device`, indexing and slicing, `reshape` /
      `view` / `flatten`, `squeeze` / `unsqueeze`, NumPy ↔ torch, shared memory and `.clone()`.
- [x] New sim **reshape**: 12 numbers in a memory strip, read through a shape. Presets, a custom
      shape box with `-1`, a Step-through with the index arithmetic, and rejected shapes shown
      with PyTorch's own error text. Checked against `torch.reshape`.
- [x] From scratch: `MiniTensor`, a flat list plus a shape and strides; `reshape` shares the list.
- [x] Broken: invalid reshape, the silent reshape-instead-of-transpose scramble, `view` after
      `.T`, integer dtype in `mean()`, index out of bounds, `backward()` on a non-scalar.
- [x] Challenge: reshape two flattened photos back to (photos, rows, columns) and slice them.

### 4. Broadcasting & matmul (written)

**Question it answers:** how one line of tensor code replaces a loop, and what a layer actually
computes.

- [x] New sim **broadcasting** ("Stretch to fit"): five narrated stages (meet, line the shapes up
      from the right, compare each column, stretch with ghost cells, combine), the silent
      `(3,) − (3, 1)` trap and a refused pair with the real error text.
- [x] New sim **matmul** ("Row meets column"): one result cell at a time, two beats per cell,
      with the sum written under the grids. Includes lesson 1's line as `(4, 2) @ (2, 1)`.
- [x] From scratch: the broadcasting rule in ten lines (checked against NumPy), matmul as three
      loops, the bill as one `@`, and lesson 1's model as `table @ knobs`.
- [x] PyTorch: broadcasting, `[:, None]`, `keepdim`, standardising columns, `@`, batch
      dimensions, lesson 1 as one matmul, and `nn.Linear` is `x @ W.T + b`.
- [x] Broken: "mat1 and mat2 shapes cannot be multiplied", the broadcasting size error, the
      silent `(N,)` minus `(N, 1)` loss, `*` instead of `@`, and a missing `keepdim`.
- [x] Challenge: replace two nested loops with one `@` and one broadcast.

### 5. Linear regression (written)

**Question it answers:** lesson 1 with real-world mess: several features on different scales.

- [x] Content: two inputs (distance in metres, pizzas per order), prediction as `X @ w + b`,
      `nn.Linear(2, 1)`, `nn.MSELoss`, `model.parameters()`, feature scaling, predicting a new
      delivery, un-scaling the weights.
- [x] New sim **squares**: mean squared error drawn as real squares; gradient descent shrinks
      them; points can be dragged or nudged; two "one awful delivery" presets. Checked against
      `torch.linalg.lstsq` and `torch.optim.SGD`.
- [x] Reused `ContourSim` twice: lesson 1's valley (36× lopsided, 230 steps) and the same data
      rescaled (a round bowl; one step at lr 0.5). `ContourConfig` gained an optional `lrRange`.
- [x] From scratch: lesson 1's loop with `@`; lr 0.1 explodes on metres; a safe lr crawls;
      scaled inputs reach the exact least-squares answer.
- [x] Broken: `inf` from unscaled inputs; the `(N, 1)` vs `(N,)` target that makes the model
      predict the mean; predicting with an unscaled input; scaling with the new row's own
      statistics; integer dtype; reading scaled weights as real units.
- [x] Pays off: feature scaling, normalizing inputs, `nn.Linear` properly.

### 6. Mini-batches & the training loop

**Question it answers:** what "stochastic" in SGD means, and what the standard PyTorch training
loop looks like.

- [ ] Content: batch vs mini-batch vs single example, epochs vs steps, shuffling, `Dataset`,
      `DataLoader`.
- [ ] Extend `ContourSim` with a **batch size** control: full batch walks a smooth path, small
      batches wobble but each step is cheaper. Needs a seeded shuffle (`kit/random.ts`) so the
      narration numbers stay reproducible.
- [ ] From scratch: shuffle and slice batches in NumPy.
- [ ] PyTorch: `TensorDataset` + `DataLoader`, the epoch loop, loss per epoch.
- [ ] Broken: forgetting to shuffle, last-batch size surprises, averaging batch losses wrongly.
- [ ] Pays off: "mini-batches get their own lesson", epochs.

### 7. Your first neural network

**Question it answers:** what a straight line can't do, and how stacking layers with a bend in
between fixes it.

- [ ] Content: why linear models fail on circles and spirals, hidden layers, activations (ReLU,
      sigmoid), `nn.Module` with `forward`, `nn.Sequential`, `BCEWithLogitsLoss`, Adam.
- [ ] Sim: embed the existing `NeuralNetwork` sim (2 → N → N → 1, live decision boundary).
- [ ] From scratch: a two-layer network's forward and backward pass in NumPy, using matmul
      (lesson 4) and the chain rule (lesson 2).
- [ ] PyTorch: build "this exact network as an `nn.Module`" (what the gallery page promises).
- [ ] Broken: no activation between layers (still a straight line), sigmoid plus
      `BCEWithLogitsLoss` (double sigmoid), wrong target shape or dtype, too few neurons
      (underfitting, as in the sim's spiral preset).
- [ ] Housekeeping: gallery page 04 and index point here.

### 8. Overfitting & validation

**Question it answers:** when a falling training loss is lying to you.

- [ ] Content: train / validation / test split, underfitting vs overfitting, early stopping,
      `model.train()` / `model.eval()`, a first look at weight decay.
- [ ] New sim **polynomial degree**: a degree slider; training loss keeps falling while
      validation loss turns back up (Canvas).
- [ ] From scratch: polynomial fits of rising degree in NumPy, both losses plotted.
- [ ] PyTorch: a validation loop, early stopping with a patience counter, saving the best weights.
- [ ] Broken: tuning on the test set, data leakage (ties back to scaling in lesson 5), forgetting
      `eval()` / `no_grad()` during validation.
- [ ] Pays off: early stopping. Closes the Foundations tier; replace the Intermediate
      "coming soon" page with a real index when its first lesson lands.

## Intermediate (outline)

1. Activations & vanishing gradients: plot each activation and its slope; stack 10 sigmoid layers
   and watch the gradient fade.
2. Optimizers in depth: momentum, Adam, schedulers. The optimizer race sim is built.
3. Convolution & CNNs. The convolution sim is built.
4. A CNN on your own drawing: feature maps of a real trained model (ONNX in the browser).
5. Batch norm: activation histograms drifting, then snapping back.
6. Embeddings: a precomputed 3D word cloud with king − man + woman as arrows.
7. Loss landscapes in 3D: the optimizer race on a rotatable surface.

## Advanced (outline)

1. Tokenization (BPE) on your own text.
2. Self-attention: queries, keys and the softmax heatmap.
3. Live GPT-2: next-token probabilities and temperature.
4. Mixed precision: a bit-level float visualizer.
5. LoRA: one big matrix next to two skinny ones.
6. Diffusion: a noise slider and precomputed denoising frames.
7. Distributed training: four "GPUs" and an all-reduce.

## Decisions made

- **Autograd sim:** the backprop sim gains a "value used twice" case (lesson 2).
- **Cross-platform golden files:** compare with a tolerance, not rounding (section 0).
- **Lesson 6 sim:** extend `ContourSim` with a batch-size control; no separate sim.
