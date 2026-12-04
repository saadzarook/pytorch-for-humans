# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PyTorch for Humans 03: Tensors & shapes 🥚
#
# **Foundations · Lesson 3.** You need basic Python. Lessons 1 and 2 help, but this one mostly
# stands on its own.
#
# This notebook is the "real PyTorch" half of lesson 3 of **PyTorch for Humans**, a free course
# that explains the *why*. The [interactive web version]({{COURSE_URL}}foundations/tensors-shapes/)
# has a sim where you reshape {{facts.n}} numbers and watch what moves (and what doesn't).
#
# **How to use this notebook:** the chart below is interactive even on the read-only page. To
# *run* the code, click **Copy & Edit** in the top right. It runs top to bottom on Kaggle's free
# CPU, with no files to upload and no internet needed.

# %%
import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

print("torch", torch.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 1. 🤔 Why should I care?
#
# So far every knob in this course has been a single number, and the data a short list. Real
# models don't look like that. A photo is a grid of pixels, a batch of photos is a stack of
# grids, and a model's knobs come in blocks of millions.
#
# PyTorch has one container for all of it, the **tensor**:
#
# - **A tensor is a pile of numbers, all of the same kind, plus a shape.**
# - The **shape** says how the pile is arranged: how many rows, columns, layers.
#
# Four of them, from zero dimensions up to three (NumPy calls them arrays; same idea):

# %%
# include: snippets/browser/01_shapes.py

# %% [markdown]
# Read each shape as "how many, along each direction": `()` is one number, `(12,)` a row of 12,
# `(12, 2)` a table of 12 rows and 2 columns, `(2, 3, 4)` two photos of 3 rows by 4 pixels.
#
# The honest reason to care: **for your first months of PyTorch, most of your errors will be
# shape errors.** People who can read shapes fix them in seconds.
#
# ## 2. 🥚 The analogy: a dozen eggs
#
# Twelve eggs come off a conveyor belt in a line. You can pack that line into a 2 × 6 carton, a
# 3 × 4 tray, or two stacked 2 × 3 boxes. Same eggs, same order, filled row by row. Only the
# packaging changes. And a 15-slot box can't be filled with 12 eggs.
#
# | On the farm | In PyTorch |
# | --- | --- |
# | The line of eggs | The tensor's **memory**: its numbers, in one row |
# | The carton layout | The **shape** |
# | Repacking the same line | `reshape` |
# | "Second row, fourth egg" | An **index**, like `[1, 3]` |
# | A 15-slot box for 12 eggs | A shape error |
#
# If the eggs are really a line, how does `[1, 3]` find anything? Counting from 0, in a box that
# is 4 wide: `position = row × 4 + column`. So `[1, 3]` is position {{facts.position}}.

# %%
# include: snippets/browser/02_index_math.py

# %% [markdown]
# `memory` was never touched. Here is the same idea as a picture: one row of {{facts.n}} numbers,
# read through three shapes. Hover a cell to see its index. Number {{facts.position}} is outlined
# in each.

# %%
memory = np.arange(12)
views = [(3, 4), (2, 6), (2, 2, 3)]
titles = ["shape (3, 4)", "shape (2, 6)", "shape (2, 2, 3): block 0, then block 1"]
fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.06)
for col, shape in enumerate(views, start=1):
    grid = memory.reshape(shape)
    where = np.moveaxis(np.indices(shape), 0, -1)  # where[i, j] is the index [i, j] itself
    if grid.ndim == 3:  # draw the blocks side by side, with a blank column between them
        gap = np.full((shape[1], 1), np.nan)
        cells = np.hstack([grid[0], gap, grid[1]])
        index = np.hstack([where[0], np.full((shape[1], 1, 3), -1), where[1]])
    else:
        cells = grid.astype(float)
        index = where
    hover = [["" if np.isnan(v) else f"value {int(v)}<br>index {[int(i) for i in idx]}" for v, idx in zip(row, idx_row)]
             for row, idx_row in zip(cells, index)]
    text = [["" if np.isnan(v) else str(int(v)) for v in row] for row in cells]
    fig.add_trace(go.Heatmap(z=cells, text=text, texttemplate="%{text}", hovertext=hover, hoverinfo="text",
                             colorscale="Blues", showscale=False, xgap=3, ygap=3, zmin=-6, zmax=14), row=1, col=col)
    r, c = np.argwhere(cells == 7)[0]
    fig.add_shape(type="rect", x0=c - 0.5, x1=c + 0.5, y0=r - 0.5, y1=r + 0.5, line=dict(color="#c46200", width=4), row=1, col=col)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=col)
    fig.update_xaxes(showticklabels=False, row=1, col=col)
fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), title_text=None)
fig.show()

# %% [markdown]
# ## 3. 🛠️ Build it from scratch
#
# A tensor in about 25 lines of plain Python: a flat list, a shape, and the index arithmetic.
# The one new word is **strides**: for each dimension, how far to jump in memory when you take
# one step along it. In shape {{facts.example.grid.shape}} the strides are
# {{facts.example.grid.strides}}: down one row jumps 4 places, right one column jumps 1.

# %%
# include: snippets/browser/03_mini_tensor.py

# %% [markdown]
# - Three different indexes, all landing on {{facts.position}}: one spot in memory.
# - `reshape` copies nothing. It hands the **same list** to a new `MiniTensor`, so a change made
#   through one shows up in the others.
# - The error message is PyTorch's, word for word. Its check is the same as ours.
#
# ### The moves you'll actually use
#
# **Picking things out.** One index per dimension. A plain number picks one item and *removes*
# that dimension; a colon means "all of them"; `1:3` means "from 1 up to, not including, 3".

# %%
# include: snippets/browser/04_indexing.py

# %% [markdown]
# **Changing the shape.** `-1` means "work this one out for me".

# %%
# include: snippets/browser/05_reshape.py

# %% [markdown]
# ## 4. 🔥 The PyTorch way
#
# Everything above works the same in PyTorch. The names barely change.
#
# ### Making tensors

# %%
# include: snippets/pytorch/torch_create.py

# %% [markdown]
# Every tensor carries three labels:
#
# - **`shape`**: the arrangement.
# - **`dtype`**: the kind of number. `float32` is the default for decimals and what models train
#   on; `int64` is the default for whole numbers.
# - **`device`**: where the numbers live. `cpu` here; `cuda` on a graphics card. Same code,
#   different device.
#
# ### Picking things out

# %%
# include: snippets/pytorch/torch_index.py

# %% [markdown]
# Lesson 1 kept `distance` and `minutes` as two lists. Real datasets arrive as one table, and
# you slice the columns out: `deliveries[:, 0]` is "every row, column 0".
#
# The loss has shape `()`: a single number, {{facts.tableLoss}}, the loss lesson 1 ended on.
# `.mean()` squashed {{facts.deliveries}} numbers into one, and `backward()` needs exactly that.
#
# ### Changing the shape

# %%
# include: snippets/pytorch/torch_reshape.py

# %% [markdown]
# The two you'll use most: **`reshape`** with a `-1`, and **`unsqueeze(0)`**, which adds a
# dimension of size 1 at the front. Models expect a **batch**, even if it holds one photo.
#
# ### Shared memory: handy, and a trap

# %%
# include: snippets/pytorch/torch_shares_memory.py

# %% [markdown]
# A reshape is not a copy. If you need a separate one, say so with `.clone()`.
#
# ### Number types

# %%
# include: snippets/pytorch/torch_dtype.py

# %% [markdown]
# Rule of thumb: **knobs and inputs are `float32`.** Write `1.0`, not `1`, or call `.float()`.
#
# ## 5. 🔧 "Bro, why is it broken?"
#
# First aid for every shape bug: **`print(t.shape)`**.
#
# ### 📦 "shape '[5, 3]' is invalid for input of size 12"
#
# The sizes don't multiply to the number of numbers you have. Fifteen slots, twelve eggs.

# %%
# include: snippets/pytorch/bug_shape.py

# %% [markdown]
# ### 🔀 "My reshape ran fine, and my data is scrambled"
#
# No error at all. You wanted rows to become columns and reached for `reshape`:

# %%
# include: snippets/pytorch/bug_reshape_vs_transpose.py

# %% [markdown]
# Both are shape (3, 2). `reshape` kept the memory order and cut it differently. `.T` is what
# swaps rows and columns. **`reshape` regroups, `.T` swaps.**
#
# ### 👁️ "view size is not compatible with input tensor's size and stride"
#
# `view` insists on reading memory in its original order. After a `.T` it can't.

# %%
# include: snippets/pytorch/bug_view.py

# %% [markdown]
# ### 🔢 "mean(): could not infer output dtype"
#
# A tensor made from whole numbers is `int64`, and the mean of whole numbers usually isn't one.

# %%
# include: snippets/pytorch/bug_dtype.py

# %% [markdown]
# ### 📏 "index 3 is out of bounds for dimension 0 with size 3"

# %%
# include: snippets/pytorch/bug_index.py

# %% [markdown]
# ### 🎯 "grad can be implicitly created only for scalar outputs"
#
# `backward()` was called on something with more than one number in it. Blame has to start from
# a single number (lesson 2).

# %%
# include: snippets/pytorch/bug_scalar_backward.py

# %% [markdown]
# ## 6. 🏆 Mini challenge: un-squash the photos
#
# Two tiny photos arrived flattened, one row of numbers each. Give them their shape back, then
# pick things out (after Copy & Edit). Every pixel's value spells out where it belongs. As
# written, the checker says ❌:

# %%
# include: snippets/browser/challenge_starter.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# <details><summary>💡 Hint</summary>TODO 1 is one <code>reshape</code> with three sizes: photos,
# rows, columns. TODO 2 needs three indexes, counting from 0. For TODO 3, a colon means "all of
# them": all photos, all rows, column 0.</details>
#
# Here's a reference solution, and the checker again:

# %%
# include: snippets/browser/challenge_solution.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# ## 🧠 Quick quiz
#
# **1. A tensor has shape `(4, 5)`. Which fails: `reshape(6, 3)`, `reshape(2, 10)`, `reshape(2, 2, 5)` or `reshape(-1)`?**
# <details><summary>Answer</summary><code>reshape(6, 3)</code>: 4 × 5 = 20 numbers, and 6 × 3 = 18.</details>
#
# **2. You reshape from `(3, 4)` to `(2, 6)`. What happens to the numbers in memory?**
# <details><summary>Answer</summary>Nothing. Same numbers, same order, read differently.</details>
#
# **3. `t` has shape `(3, 4)`. What is the shape of `t[:, 0]`?**
# <details><summary>Answer</summary><code>(3,)</code>. The colon keeps all 3 rows; the plain 0 picks one column and removes that dimension.</details>
#
# **4. You have one photo of shape `(28, 28)` and a model that wants a batch. What do you do?**
# <details><summary>Answer</summary><code>photo.unsqueeze(0)</code>, giving <code>(1, 28, 28)</code>: a batch of one.</details>
#
# **5. You wanted rows to become columns, used `reshape`, and got no error. What should worry you?**
# <details><summary>Answer</summary>The shape is right but the numbers are in the wrong places. Swapping rows and columns is <code>.T</code>.</details>

# %% [markdown]
# ## 😂 Meme recap
#
# **Nope / yep** (the two-panel meme where you reject one thing and point approvingly at another):
#
# | 🙅 nope | 👉😎 yep |
# | --- | --- |
# | Reading the error message a fourth time | `print(t.shape)` |
#
# ## 📌 TL;DR
#
# - **A tensor is numbers of one kind, plus a shape.**
# - **In memory it's always one row.** The shape decides how it is read.
# - **`reshape` never moves a number.** The sizes must multiply to the same total; `-1` lets
#   PyTorch work one out.
# - **A reshape shares memory** with the original. `.clone()` makes a real copy.
# - **Indexing:** one index per dimension. A number drops the dimension; `:` keeps it.
# - **Three labels:** `shape`, `dtype` (`float32` for anything a model trains on), `device`.
# - **`reshape` regroups, `.T` swaps.**
# - **When in doubt, `print(t.shape)`.**
#
# ## 📚 Further reading
#
# - PyTorch: the [Tensors tutorial](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html), [`torch.reshape`](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html), [tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html)
# - NumPy: [the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html), [indexing](https://numpy.org/doc/stable/user/basics.indexing.html)
# - d2l.ai: [Data manipulation](https://d2l.ai/chapter_preliminaries/ndarray.html)
# - Edward Z. Yang: [PyTorch internals](https://blog.ezyang.com/2019/05/pytorch-internals/) (strides and storage, with pictures)
