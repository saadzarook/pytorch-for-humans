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
# # PyTorch for Humans 04: Broadcasting & matmul 🧾
#
# **Foundations · Lesson 4.** You need lesson 3 (shapes). Lesson 1 helps for the pizza examples.
#
# This notebook is the "real PyTorch" half of lesson 4 of **PyTorch for Humans**, a free course
# that explains the *why*. The [interactive web version]({{COURSE_URL}}foundations/broadcasting-matmul/)
# has two sims: one steps through the broadcasting rule, the other fills in a matrix
# multiplication one cell at a time.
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
# Lesson 1's whole model was one line: `predicted = w * distance + b`. `w` is **one** number,
# `distance` is **twelve**, and that line made twelve predictions with no loop.

# %%
# include: snippets/browser/01_one_line.py

# %% [markdown]
# Two shapes that don't match, combined without complaint. PyTorch followed a precise rule
# called **broadcasting**. When it works for you, it deletes loops. When it works against you,
# it gives a wrong answer and says nothing.
#
# The second half of this lesson is the other loop-killer: **matrix multiplication**, `@`. A
# neural network layer is one `@` and one broadcast.
#
# ## 2. 🧾 The analogies
#
# **Broadcasting: a pinch of salt on every dish.** One instruction, forty dishes. The one
# instruction is simply reused. "Salt for dishes 1 to 7" at a table of forty would be a problem.
#
# **Matmul: the bill.** 2 margheritas, 0 pepperonis, 1 cola; prices 8, 10, 2. Go down both lists
# together, multiply each pair, add up. Do that for every customer against every price list, and
# you have a matrix multiplication.
#
# ### The two rules
#
# **Broadcasting:** write the two shapes one above the other, **lined up at the right**. In each
# column the sizes must be **equal**, or **one of them must be 1** (a missing size counts as 1).
# Wherever there's a 1, that tensor is stretched.
#
# **Matmul:** `(n, k) @ (k, m) → (n, m)`. The **inner** sizes must match; the **outer** sizes
# become the result's shape.
#
# ## 3. 🛠️ Build it from scratch
#
# ### The broadcasting rule in ten lines

# %%
# include: snippets/browser/02_rule.py

# %% [markdown]
# Our ten lines and NumPy agree on every pair, including the one that's refused. PyTorch uses
# this exact rule.
#
# ### Broadcasting at work
#
# The pizza shop: {{facts.customers}} customers, {{facts.items}} menu items.

# %%
# include: snippets/browser/03_menu.py

# %% [markdown]
# - `orders * prices`: lined up from the right, {{facts.items}} meets {{facts.items}}. Every
#   customer's row is multiplied by the same price row.
# - `cost + tip`: {{facts.items}} meets {{facts.customers}}. Refused. Turning the tip into a
#   **column** of shape ({{facts.customers}}, 1) is how you say "one per customer".
#
# `[:, np.newaxis]` (or `[:, None]`) is the single most useful broadcasting trick.
#
# ### Matmul is three loops

# %%
# include: snippets/browser/04_matmul_loops.py

# %% [markdown]
# For every row of `a`, for every column of `b`: pair them up, multiply, add. Here is that
# same multiplication as a picture. Hover a cell of the result to see the sum that made it.

# %%
a = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([[7, 8], [9, 10], [11, 12]])
product = a @ b

fig = make_subplots(rows=1, cols=3, subplot_titles=["a  (2, 3)", "b  (3, 2)", "a @ b  (2, 2)"], horizontal_spacing=0.08)
for col, grid in enumerate([a, b, product], start=1):
    if col == 3:
        hover = [[" + ".join(f"{a[i, k]}×{b[k, j]}" for k in range(a.shape[1])) + f" = {product[i, j]}"
                  for j in range(product.shape[1])] for i in range(product.shape[0])]
    else:
        hover = [[f"[{i}, {j}] = {grid[i, j]}" for j in range(grid.shape[1])] for i in range(grid.shape[0])]
    fig.add_trace(go.Heatmap(z=grid, text=grid, texttemplate="%{text}", hovertext=hover, hoverinfo="text",
                             colorscale="Blues", showscale=False, xgap=3, ygap=3,
                             zmin=-grid.max() * 0.6, zmax=grid.max() * 1.6), row=1, col=col)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=col)
    fig.update_xaxes(showticklabels=False, row=1, col=col)
fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
fig.show()

# %% [markdown]
# ### The bill, and lesson 1 again

# %%
# include: snippets/browser/05_bill.py

# %% [markdown]
# The totals are {{facts.totals}}, the same numbers `cost.sum(axis=1)` gave above.
#
# The last lines are the important ones. Glue a column of ones onto the distances, and
# `table @ knobs` computes `distance × w + 1 × b` for every delivery. **Lesson 1's entire model
# is a single matrix multiplication.** The bias is just the weight on an input that is always 1.
#
# ## 4. 🔥 The PyTorch way
#
# ### Broadcasting

# %%
# include: snippets/pytorch/torch_broadcast.py

# %% [markdown]
# - **`[:, None]`** (or `.unsqueeze(1)`) turns a row of numbers into a column.
# - **`keepdim=True`** stops `sum` / `mean` from dropping the dimension they worked along, which
#   is exactly what broadcasting needs to stretch the result back.
#
# Lesson 1 promised a cure for its zig-zagging valley called **feature scaling**: shift and
# squeeze every column until they're all a similar size. With broadcasting, that's one line:

# %%
# include: snippets/pytorch/torch_standardise.py

# %% [markdown]
# ### Matrix multiplication

# %%
# include: snippets/pytorch/torch_matmul.py

# %% [markdown]
# - **Order matters.** `a @ b` is (2, 2); `b @ a` is (3, 3).
# - **`*` is not `@`.** Cell-by-cell versus rows-meet-columns.
# - **Extra dimensions in front are a batch.**
#
# ### Lesson 1 as one `@`

# %%
# include: snippets/pytorch/torch_pizza.py

# %% [markdown]
# The loss is {{facts.pizzaLoss}}, the number lesson 1 ended on.
#
# ### What a layer actually is

# %%
# include: snippets/pytorch/torch_linear.py

# %% [markdown]
# `nn.Linear(3, 2)` holds a weight of shape (2, 3) and a bias of shape (2,). Calling it does
# **`x @ W.T + b`**: a matmul, `(4, 3) @ (3, 2) → (4, 2)`, then a broadcast of the two biases
# over every row of the batch. Every fully connected layer in every network is this line.
#
# ## 5. 🔧 "Bro, why is it broken?"
#
# ### ✖️ "mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)"
#
# The inner sizes don't match.

# %%
# include: snippets/pytorch/bug_matmul_shapes.py

# %% [markdown]
# ### ↔️ "The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 1"
#
# Lined up from the right, two sizes differ and neither is 1. ("Non-singleton" means "not 1".)

# %%
# include: snippets/pytorch/bug_broadcast_shapes.py

# %% [markdown]
# ### 🪤 "No error, but my loss is wrong"
#
# The one that costs people days. Predictions of shape (3,), targets that came out of a table as
# a column of shape (3, 1):

# %%
# include: snippets/pytorch/bug_silent_loss.py

# %% [markdown]
# Every prediction against every target: {{facts.silent.numbers}} numbers. The loss is
# {{facts.silent.wrong}} when it should be {{facts.silent.right}}. **Before any loss, make the
# two shapes identical, and print them once to be sure.**
#
# ### ✳️ "I used `*` and it ran, so it's fine"

# %%
# include: snippets/pytorch/bug_star_vs_at.py

# %% [markdown]
# ### ➗ "My rows don't add up to 1"
#
# `table.sum(dim=1)` has shape (3,), which lines up with the **columns** of a square table.

# %%
# include: snippets/pytorch/bug_keepdim.py

# %% [markdown]
# ## 6. 🏆 Mini challenge: fire the loops
#
# The pizza shop's billing code works, but it's two nested loops. Replace it (after Copy & Edit):
# one line for the totals, one line for a table of discounted prices. As written, the checker
# says ❌:

# %%
# include: snippets/browser/challenge_starter.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# <details><summary>💡 Hint</summary>TODO 1: <code>orders @ prices</code>, plus the fee. TODO 2:
# <code>orders * prices</code> is (4, 3); the discount is (4,), so make it a column:
# <code>(1 - discount[:, np.newaxis])</code>.</details>
#
# Here's a reference solution, and the checker again:

# %%
# include: snippets/browser/challenge_solution.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# ## 🧠 Quick quiz
#
# **1. Shape `(4, 3)` plus shape `(3,)`. What happens?**
# <details><summary>Answer</summary>It works, giving <code>(4, 3)</code>. Lined up from the right, 3 meets 3, and the missing size counts as 1.</details>
#
# **2. Predictions `(100,)`, targets `(100, 1)`. What is the shape of `predictions - targets`?**
# <details><summary>Answer</summary><code>(100, 100)</code>. Both stretch. Ten thousand numbers, and no error.</details>
#
# **3. `a` has shape `(5, 3)`. Which `b` makes `a @ b` work: `(3, 2)`, `(5, 3)` or `(2, 3)`?**
# <details><summary>Answer</summary><code>(3, 2)</code>: inner sizes 3 and 3. The result is <code>(5, 2)</code>.</details>
#
# **4. What does `nn.Linear(3, 2)` do to a batch of shape `(4, 3)`?**
# <details><summary>Answer</summary><code>x @ W.T + b</code>, giving <code>(4, 2)</code>: one matmul, then the bias is broadcast over the rows.</details>
#
# **5. Each row of a `(3, 3)` table divided by its own total?**
# <details><summary>Answer</summary><code>table / table.sum(dim=1, keepdim=True)</code>. Without <code>keepdim</code> the totals line up with the columns.</details>

# %% [markdown]
# ## 😂 Meme recap
#
# **Nope / yep** (the two-panel meme where you reject one thing and point approvingly at another):
#
# | 🙅 nope | 👉😎 yep |
# | --- | --- |
# | Three nested `for` loops | `a @ b` |
#
# ## 📌 TL;DR
#
# - **Broadcasting rule:** line the shapes up from the **right**; sizes must be equal, or one
#   must be 1 (missing counts as 1). The 1s stretch, and nothing is copied.
# - **"One number per row" needs a column:** `[:, None]`, or `keepdim=True` after a `sum`/`mean`.
# - **Matmul rule:** `(n, k) @ (k, m) → (n, m)`. Each cell is a row times a column, added up.
# - **`*` is cell-by-cell; `@` is rows-meet-columns.**
# - **A linear layer is `x @ W.T + b`:** one matmul, one broadcast.
# - **The silent bug:** `(N,)` with `(N, 1)` broadcasts to `(N, N)`. Make shapes match before a loss.
#
# ## 📚 Further reading
#
# - PyTorch: [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html), [`torch.matmul`](https://docs.pytorch.org/docs/stable/generated/torch.matmul.html), [`nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
# - NumPy: [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
# - 3Blue1Brown: [Matrix multiplication as composition](https://www.3blue1brown.com/lessons/matrix-multiplication)
# - d2l.ai: [Linear algebra](https://d2l.ai/chapter_preliminaries/linear-algebra.html)
