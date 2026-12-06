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
# # PyTorch for Humans 05: Linear regression 🚕
#
# **Foundations · Lesson 5.** You need lessons 1 (gradient descent) and 4 (broadcasting & matmul).
#
# This notebook is the "real PyTorch" half of lesson 5 of **PyTorch for Humans**, a free course
# that explains the *why*. The [interactive web version]({{COURSE_URL}}foundations/linear-regression/)
# has three sims: mean squared error drawn as real squares (with points you can drag), and the
# loss valley before and after feature scaling.
#
# **How to use this notebook:** the chart below is interactive even on the read-only page. To
# *run* the code, click **Copy & Edit** in the top right. It runs top to bottom on Kaggle's free
# CPU, with no files to upload and no internet needed.

# %%
import numpy as np
import torch
import plotly.graph_objects as go

print("torch", torch.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 1. 🤔 Why should I care?
#
# Lesson 1 predicted delivery time from one thing: distance. Real predictions use several things
# at once. The model for that has a name, **linear regression**:
#
# > prediction = (a weight for each input × that input), all added up, plus a bias
#
# That's lesson 4's `@`. Here are this week's {{facts.deliveries}} deliveries: lesson 1's
# distances, now in **metres**, plus how many pizzas were in each order.

# %%
# include: snippets/browser/01_two_inputs.py

# %% [markdown]
# A decent guess. Now let gradient descent find the knobs, with lesson 1's loop and lesson 1's
# learning rate:

# %%
# include: snippets/browser/02_explodes.py

# %% [markdown]
# After {{facts.explode.steps}} steps the loss has {{facts.explode.digits}} digits. Same
# algorithm, same learning rate. The only change: one column is measured in thousands.
#
# ## 2. 🚕 The analogies
#
# **The taxi meter.** A fare is a base charge, plus so much per kilometre, plus so much per
# minute of waiting. The rates are the **weights**, the base charge is the **bias**, and a pile
# of old receipts is the training data.
#
# **Everyone on the same ruler.** Measure distance in millimetres and waiting in days, and the
# right rates differ by a factor of billions. Gradient descent turns every knob with the same
# learning rate, so a nudge that barely moves one rate throws the other off a cliff. The fix is
# a better ruler: measure every feature in "how far from typical, in typical-sized steps".
#
# ## 3. 🛠️ Build it from scratch
#
# The loop is lesson 1's, with lesson 4's `@` so it works for any number of columns.
# `X.T @ error` is lesson 1's `np.mean(2 * error * distance)` for every column at once.
#
# ### Attempt 1: a tiny learning rate
#
# The biggest learning rate that doesn't explode on this data is about {{facts.maxSafeLr}}.

# %%
# include: snippets/browser/03_crawls.py

# %%
crawl_losses = losses  # keep these for the chart below

# %% [markdown]
# It doesn't explode, and it doesn't learn: {{facts.crawl.after10}} after ten steps,
# {{facts.crawl.final}} after {{facts.crawl.steps}}. The best possible loss is
# {{facts.exact.loss}}. A step small enough for a column in the thousands is far too small for
# a column of 1s, 2s and 3s.
#
# ### Attempt 2: change the ruler

# %%
# include: snippets/browser/04_scaled.py

# %% [markdown]
# Two lines of broadcasting, and lesson 1's learning rate works: {{facts.scaledLoss.final}}
# after 200 steps, the best possible. Un-scaled, the knobs read
# **{{facts.exact.base}} minutes + {{facts.exact.perKm}} per km + {{facts.exact.perPizza}} per pizza**,
# the same as the exact answer.
#
# The two runs side by side (both axes are logarithmic, so the flat line really is flat):

# %%
fig = go.Figure()
fig.add_trace(go.Scatter(y=crawl_losses, mode="lines", name="raw inputs, tiny learning rate", line=dict(width=3, color="#eb6834")))
fig.add_trace(go.Scatter(y=losses, mode="lines", name="scaled inputs, lr = 0.1", line=dict(width=3, color="#2a78d6")))
fig.update_layout(
    title="Same data, same algorithm, different ruler",
    xaxis=dict(title="step (log scale)", type="log"),
    yaxis=dict(title="loss (log scale)", type="log"),
    height=400,
    margin=dict(l=50, r=20, t=50, b=40),
    legend=dict(x=0.02, y=0.05),
)
fig.show()

# %% [markdown]
# **Why it works** (the web lesson shows this as a picture): with unscaled features the loss
# valley is long and narrow, lesson 1's was about {{facts.valley.before}} times steeper across
# than along. After scaling it is a perfectly round bowl, so the downhill direction points
# straight at the bottom.
#
# ## 4. 🔥 The PyTorch way
#
# | By hand | PyTorch |
# | --- | --- |
# | `w = np.zeros(2)`, `b = 0.0` | `model = torch.nn.Linear(2, 1)` |
# | `np.mean(error ** 2)` | `loss_fn = torch.nn.MSELoss()` |
# | the two update lines | `optimizer = torch.optim.SGD(model.parameters(), lr=0.1)` |

# %%
# include: snippets/pytorch/torch_train.py

# %% [markdown]
# The loss ends at {{facts.torchFinalLoss}}: the best possible, again.
#
# - **`nn.Linear(2, 1)`** is lesson 4's `x @ W.T + b`: a (1, 2) weight and a (1,) bias.
# - **`model.parameters()`** hands the optimizer every knob in the model.
# - **`minutes` is a column**, shape ({{facts.deliveries}}, 1), to match the model's output exactly.
#
# ### Using the model

# %%
# include: snippets/pytorch/torch_predict.py

# %% [markdown]
# About {{facts.prediction}} minutes. The new input is scaled with the **training** mean and
# spread, and the prediction runs under `torch.no_grad()`.
#
# ## 5. 🔧 "Bro, why is it broken?"
#
# ### 💥 "My loss goes to `inf` on the first few steps"
#
# Unscaled inputs.

# %%
# include: snippets/pytorch/bug_unscaled.py

# %% [markdown]
# ### 🪤 "It trains, the loss goes down, and every prediction is the same number"
#
# The model outputs ({{facts.deliveries}}, 1); the targets are a plain row, ({{facts.deliveries}},).

# %%
# include: snippets/pytorch/bug_target_shape.py

# %% [markdown]
# The mismatched loss compares every prediction with every target, and the only way to do well
# at that is to predict the average ({{facts.meanMinutes}} minutes) for everybody. PyTorch warns
# once, and carries on. **Fix:** `minutes.reshape(-1, 1)`.
#
# ### 🛰️ "My prediction is ten thousand minutes"

# %%
# include: snippets/pytorch/bug_predict_unscaled.py

# %% [markdown]
# ### 🪞 "I scaled the new input and got `nan`"
#
# Scaled with its *own* mean and spread. One row has no spread.

# %%
# include: snippets/pytorch/bug_own_stats.py

# %% [markdown]
# ### 🔢 "mat1 and mat2 must have the same dtype, but got Long and Float"

# %%
# include: snippets/pytorch/bug_dtype.py

# %% [markdown]
# ## 6. 🏆 Mini challenge: when will it arrive?
#
# The model below is already trained, on scaled inputs. Predict the new order's delivery time
# (after Copy & Edit). As written, the checker says ❌:

# %%
# include: snippets/browser/challenge_starter.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# <details><summary>💡 Hint</summary>TODO 1: <code>(new_delivery - mean) / spread</code>.
# TODO 2: <code>new_scaled @ w + b</code>.</details>
#
# Here's a reference solution, and the checker again:

# %%
# include: snippets/browser/challenge_solution.py

# %%
# include: snippets/browser/challenge_check.py

# %% [markdown]
# ## 🧠 Quick quiz
#
# **1. How many knobs does `nn.Linear(3, 1)` have?**
# <details><summary>Answer</summary><b>4</b>: one weight per feature, plus a bias.</details>
#
# **2. Features in metres (thousands) and pizzas (1 to 5); training explodes. The real fix?**
# <details><summary>Answer</summary>Scale each feature: subtract its mean, divide by its spread. A smaller learning rate stops the explosion and then crawls.</details>
#
# **3. You trained on scaled inputs. How do you scale a new input?**
# <details><summary>Answer</summary>With the mean and spread of the <b>training</b> data.</details>
#
# **4. Why does one very late delivery move the best-fit line so much?**
# <details><summary>Answer</summary>Errors are squared, so one big miss outweighs many small ones.</details>
#
# **5. Model output `(12, 1)`, targets `(12,)`. What does `nn.MSELoss` do?**
# <details><summary>Answer</summary>Warns once, broadcasts to <code>(12, 12)</code> and returns a number. The model then learns to predict the mean.</details>

# %% [markdown]
# ## 😂 Meme recap
#
# **Nope / yep** (the two-panel meme where you reject one thing and point approvingly at another):
#
# | 🙅 nope | 👉😎 yep |
# | --- | --- |
# | Trying 40 learning rates until one doesn't explode | Subtracting the mean and dividing by the spread |
#
# ## 📌 TL;DR
#
# - **Linear regression:** prediction = each input × its weight, added up, plus a bias. One `@`.
# - **"Best" means smallest mean squared error.** One big miss can dominate it.
# - **Features on different scales make the valley lopsided:** too big a step explodes, a safe one crawls.
# - **Feature scaling fixes the valley:** `(X - mean) / spread`, per column.
# - **Scale every input the same way, forever**, with the *training* mean and spread.
# - **In PyTorch:** `nn.Linear(n, 1)`, `nn.MSELoss()`, `optim.SGD(model.parameters(), lr)`.
# - **Targets must match the model's output shape exactly:** a column, `(N, 1)`.
#
# ## 📚 Further reading
#
# - PyTorch: [`nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html), [`nn.MSELoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html), [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
# - d2l.ai: [Linear regression](https://d2l.ai/chapter_linear-regression/linear-regression.html) and its [concise implementation](https://d2l.ai/chapter_linear-regression/linear-regression-concise.html)
# - scikit-learn: [Importance of feature scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html)
