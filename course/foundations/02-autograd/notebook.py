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
# # PyTorch for Humans 02: Autograd 🔗
#
# **Foundations · Lesson 2.** You need lesson 1 (gradient descent). You still don't need calculus.
#
# This notebook is the "real PyTorch" half of lesson 2 of **PyTorch for Humans**, a free course
# that explains the *why*. The [interactive web version]({{COURSE_URL}}foundations/autograd/)
# has two step-through sims of the backward pass, and Python you can edit right on the page.
#
# **How to use this notebook:** the chart below is interactive even on the read-only page. To
# *run* the code, click **Copy & Edit** in the top right. It runs top to bottom on Kaggle's free
# CPU, with no files to upload and no internet needed.
#
# **The plan:** see why we need it → build autograd from scratch → read PyTorch's.

# %%
import numpy as np
import torch
import plotly.graph_objects as go

print("torch", torch.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 1. 🤔 Why should I care?
#
# In lesson 1, gradient descent needed the **slope** of the loss for each knob, at every step.
# We got it from two formulas that came out of some calculus on a straight line:
#
# ```python
# grad_w = np.mean(2 * error * distance)
# grad_b = np.mean(2 * error)
# ```
#
# Then you typed `loss.backward()` and the same numbers appeared with no formulas at all. That
# line trains every neural network you've heard of. Today we open it up.
#
# **Why not just write the formulas?** They only fit one model. Say long deliveries take more
# than their fair share of time, so you add a curve to the line:
#
# ```
# delivery time = a × distance² + w × distance + b
# ```
#
# Both formulas are now wrong, and you'd have to redo the calculus. And again for the next idea.
#
# **Why not just nudge?** Lesson 1's nudging trick needs no calculus and works on any model:

# %%
# include: snippets/browser/01_nudging_cost.py

# %% [markdown]
# The slopes are right. The bill is the problem: nudging computes the loss **twice per knob**.
# {{facts.nudging.knobs}} knobs, {{facts.nudging.calls}} loss computations. A billion knobs, two
# billion loss computations, for one step.
#
# We want slopes that are **exact** (like the formulas), work on **any model** (like nudging),
# and are **cheap**: every slope at once, for roughly the cost of computing the loss one extra
# time. That idea is called **backpropagation**. PyTorch's version of it is **autograd**.
#
# ## 2. 🔗 The analogy: a chain of blame
#
# A pizza arrives 9 minutes late. The driver says the box reached them late. The packer says it
# left the oven late. The oven says the dough arrived late. Nobody knows the whole story. Each
# only knows their own handoff: *"if what I received had been one minute later, what I handed
# on would have been this much later."*
#
# That's enough. Start at the end and pass the blame backwards, one handoff at a time.
#
# | In the pizza shop | In machine learning |
# | --- | --- |
# | The late pizza | The **loss** |
# | Each person in the chain | One tiny operation: `×`, `+`, `−`, square |
# | "If my input changes by 1, my output changes by…" | That operation's **local slope** |
# | Passing blame back along the chain | The **backward pass** |
# | The people who can change something | The **knobs**, `w` and `b` |
# | The customer's address | The **data**: nobody blames it |
#
# ### One rule: multiply along the path
#
# Break `prediction = w × x + b` with a squared-error loss into single steps. Each has an easy
# local slope:
#
# | Step | If its input goes up by 1… |
# | --- | --- |
# | **Add** | the output goes up by 1 |
# | **Subtract** | the output goes up by 1 |
# | **Multiply** | the output goes up by *the other input* |
# | **Square** | the output goes up by 2 × the input |
#
# To blame a knob, **multiply the local slopes along the path** from the loss back to it. That
# is the **chain rule**. Check it against nudging:

# %%
# include: snippets/browser/02_chain_rule.py

# %% [markdown]
# Same answer both ways: {{facts.sim.wGrad}} for `w` and {{facts.sim.bGrad}} for `b`. The chain
# rule needed one walk forward and one walk back. It never recomputed the loss.
#
# (The web lesson has a sim that walks through exactly these numbers, one node at a time, and a
# second one where a knob is used twice. Worth five minutes.)
#
# ## 3. 🛠️ Build autograd from scratch
#
# One small class, `Value`: a number that remembers how it was made.
#
# 1. Every `Value` keeps its **parents** (the Values it was computed from).
# 2. Every operation leaves behind a little function, `_pass_blame`, holding its row of the table.
# 3. `backward()` lines the Values up so each comes after everything it was made from, then walks
#    that line in reverse, calling each `_pass_blame`.

# %%
# include: snippets/browser/03_value.py

# %% [markdown]
# {{facts.sim.wGrad}} and {{facts.sim.bGrad}} for one neuron, with no slope formula in sight.
#
# The second line is the important one. There, the same knob `w` is used **twice**. One use
# sends back a blame of {{facts.sim.blame1}}, the other {{facts.sim.blame2}}, and the two are
# **added**: {{facts.sim.sharedGrad}}. That's what every `+=` inside the class is for.
#
# **Try this** (after Copy & Edit): inside `__mul__`, change both `+=` to `=` and re-run. The
# one-neuron answer survives, but "used twice" now says {{facts.overwriteGrad}}. One branch
# overwrote the other.
#
# ### Train with it
#
# Lesson 1's whole pizza problem, with `Value` doing the slopes. `w` and `b` are each used
# {{facts.deliveries}} times per step, once per delivery.

# %%
# include: snippets/browser/04_train.py

# %% [markdown]
# Step for step, these are lesson 1's numbers, ending at the same line:
# **{{facts.bestFit.b}} minutes + {{facts.bestFit.w}} minutes per km**. But `grad_w` and `grad_b`
# appear nowhere in the code. Want the curved model? Change the line that makes the prediction.

# %%
fig = go.Figure(go.Scatter(y=losses, mode="lines", line=dict(width=3), name="loss"))
fig.update_layout(
    title="Training on our own autograd: loss after each step",
    xaxis_title="step",
    yaxis_title="loss (log scale)",
    yaxis_type="log",
    height=380,
    margin=dict(l=50, r=20, t=50, b=40),
)
fig.show()

# %% [markdown]
# ## 4. 🔥 The PyTorch way
#
# You already know how PyTorch's autograd works, because you just wrote it:
#
# | Our `Value` class | PyTorch |
# | --- | --- |
# | `Value(1.0)` | `torch.tensor(1.0, requires_grad=True)` |
# | `.data` | the tensor's value (`.item()` gives a plain number) |
# | `._parents` and `._pass_blame` | `.grad_fn` |
# | `.grad` | `.grad` |
# | `loss.backward()` | `loss.backward()` |
# | `w.grad = 0.0` | `optimizer.zero_grad()` |

# %%
# include: snippets/pytorch/torch_same_numbers.py

# %% [markdown]
# Line for line what our class printed.
#
# ### Looking at PyTorch's graph
#
# PyTorch builds the graph as your code runs. Every result remembers the operation that made it,
# in `.grad_fn`, and you can follow the trail yourself:

# %%
# include: snippets/pytorch/torch_graph.py

# %% [markdown]
# Square, subtract, add, multiply: the backward pass, in order. The last one, `AccumulateGrad`,
# is the knob itself, where arriving blame is *accumulated* into `.grad`. It's our `+=`.
#
# A **leaf** is a tensor you made yourself, not the result of an operation. Knobs are leaves.
#
# ### The payoff: any model
#
# The curved pizza model that broke our formulas in section 1:

# %%
# include: snippets/pytorch/torch_any_model.py

# %% [markdown]
# The same three slopes nudging needed {{facts.nudging.calls}} loss computations for, from one
# backward pass. (If the last digit of one differs, that's PyTorch's 32-bit numbers.)
#
# ### Why PyTorch adds instead of overwriting
#
# Take the two branches of "one knob, used twice" and call `backward()` on each separately:

# %%
# include: snippets/pytorch/torch_accumulate.py

# %% [markdown]
# {{facts.sim.blame1}}, then {{facts.sim.sharedGrad}}: the same total as one big graph. Because
# `.grad` accumulates, you can feed a model its data in pieces and still get the gradient for
# all of it. The price is the rule from lesson 1: PyTorch can't know when you're done adding, so
# **you** say so, with `zero_grad()`, once per step.
#
# ### Switching the recording off

# %%
# include: snippets/pytorch/torch_no_grad.py

# %% [markdown]
# - **`with torch.no_grad():`** for a whole block (like the knob update in lesson 1).
# - **`.detach()`** for one tensor: same value, cut loose from the graph.
# - **`.item()`** for one number you want to print or log.
#
# ## 5. 🔧 "Bro, why is it broken?"
#
# ### 🔁 "Trying to backward through the graph a second time"
#
# You called `backward()` twice on the same loss. PyTorch throws the graph's in-between values
# away as soon as the backward pass has used them.

# %%
# include: snippets/pytorch/bug_backward_twice.py

# %% [markdown]
# **Fix:** compute the loss again. In a training loop, this usually means the loss line ended up
# above the loop instead of inside it. (`retain_graph=True` is almost never what you want.)
#
# ### 🚫 "element 0 of tensors does not require grad and does not have a grad_fn"
#
# Nothing in your loss leads back to a knob, so there is nobody to blame.

# %%
# include: snippets/pytorch/bug_no_grad_fn.py

# %% [markdown]
# **Fix:** find where the trail was cut: a knob without `requires_grad=True`, a loss computed
# inside `torch.no_grad()`, or an `.item()` / `.detach()` / NumPy call in the middle.
#
# ### 🔢 "Can't call numpy() on Tensor that requires grad"

# %%
# include: snippets/pytorch/bug_numpy.py

# %% [markdown]
# ### 👻 "My `.grad` is `None`"
#
# PyTorch only keeps `.grad` for leaves (your knobs). In-between values don't keep theirs.

# %%
# include: snippets/pytorch/bug_nonleaf_grad.py

# %% [markdown]
# Two more, no code needed:
#
# - 🧺 **"My gradients keep growing."** You forgot `zero_grad()`. `.grad` is a running total, by design.
# - 🐌 **"Memory creeps up every step."** You kept a tracked tensor, e.g. `total_loss += loss`,
#   which keeps every step's graph alive. Keep the number instead: `total_loss += loss.item()`.
#
# ## 6. 🏆 Mini challenge: teach `Value` a new trick
#
# Neural networks need a "squashing" function. A classic one is **tanh**, which squeezes any
# number into the range −1 to 1. Fill in the two TODOs (after Copy & Edit): the forward value,
# and the local slope, which for tanh is `1 − tanh²`. As written, the checker says ❌:

# %%
# include: snippets/browser/challenge_starter.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# <details><summary>💡 Hint</summary>Copy the shape of <code>__pow__</code>. TODO 1:
# <code>out = Value(math.tanh(self.data), (self,))</code>. TODO 2:
# <code>self.grad += (1 - out.data**2) * out.grad</code>.</details>
#
# Here's a reference solution, and the checker again:

# %%
# include: snippets/browser/challenge_solution.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# ## 🧠 Quick quiz
#
# **1. Blame of −9 arrives at a multiply node `z = w × x`, where `x = 2`. How much does `w` get?**
# <details><summary>Answer</summary><b>−18</b>. Multiply passes back the blame times the <i>other</i> input.</details>
#
# **2. A knob is used in two places. One branch sends back −4, the other −12. What is in its `.grad`?**
# <details><summary>Answer</summary><b>−16</b>. Blame from every branch is added.</details>
#
# **3. Nudging works on any model. Why isn't it used to train big ones?**
# <details><summary>Answer</summary>It computes the loss twice for every knob, on every step. Backprop gets every slope from one forward and one backward pass.</details>
#
# **4. You call `loss.backward()` twice in a row without recomputing `loss`. What happens?**
# <details><summary>Answer</summary>A <code>RuntimeError</code>: the graph was freed after the first call.</details>
#
# **5. After `loss.backward()`, which has a gradient in `.grad`: a knob, the prediction, or the data?**
# <details><summary>Answer</summary>Only the <b>knob</b> (a leaf with <code>requires_grad=True</code>). The prediction's is <code>None</code> unless you called <code>.retain_grad()</code>; data isn't tracked.</details>

# %% [markdown]
# ## 😂 Meme recap
#
# **Expanding brain** (each level supposedly more enlightened than the last):
#
# 1. 🧠 Work out a slope formula by hand for every new model
# 2. 🧠✨ Nudge every knob and recompute the loss, a billion times
# 3. 🧠💡 One trip forward, one trip back, blame multiplied along the way
# 4. 🌌🧠🌌 `loss.backward()`
#
# ## 📌 TL;DR
#
# - **A model is a chain of tiny operations.** Each one knows only its own local slope.
# - **Forward pass:** compute the loss, remembering every value. That's the **computation graph**.
# - **Backward pass:** start at the loss and pass blame back, **multiplying** by each local slope.
# - **A knob used more than once gets the blame from every use, added up.** That's why `.grad`
#   accumulates, and why you call `zero_grad()` every step.
# - **One forward and one backward pass give every slope**, however many knobs there are.
# - **In PyTorch:** `requires_grad=True` marks a knob, `.grad_fn` is the graph, `backward()` fills
#   `.grad`, and `no_grad()` / `.detach()` / `.item()` step outside the graph.
#
# ## 📚 Further reading
#
# - PyTorch: [A Gentle Introduction to `torch.autograd`](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html), [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
# - Andrej Karpathy: [Building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) ([code](https://github.com/karpathy/micrograd)). Our `Value` class is a cut-down version of it.
# - 3Blue1Brown: [Backpropagation, intuitively](https://www.3blue1brown.com/lessons/backpropagation) and [Backpropagation calculus](https://www.3blue1brown.com/lessons/backpropagation-calculus)
# - Chris Olah: [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/)
# - d2l.ai: [Automatic differentiation](https://d2l.ai/chapter_preliminaries/autograd.html)
