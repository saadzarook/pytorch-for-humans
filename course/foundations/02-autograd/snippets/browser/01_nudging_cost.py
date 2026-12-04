import numpy as np

distance = np.array([0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6])
minutes = np.array([11.7, 11.2, 13.5, 13.0, 16.4, 17.8, 18.4, 21.9, 20.9, 23.2, 25.3, 24.7])

calls = 0  # how many times we had to compute the loss


def loss_fn(knobs):
    global calls
    calls += 1
    a, w, b = knobs
    predicted = a * distance**2 + w * distance + b  # lesson 1's line, plus a new curve term
    return np.mean((predicted - minutes) ** 2)


knobs = [0.5, 3.0, 5.0]
nudge = 0.001

# The nudging trick from lesson 1 still works here. No new formulas needed...
for i, name in enumerate(["a", "w", "b"]):
    up, down = knobs.copy(), knobs.copy()
    up[i] += nudge
    down[i] -= nudge
    slope = (loss_fn(up) - loss_fn(down)) / (2 * nudge)
    print(f"slope for {name} = {slope:8.3f}")

# ...but look at the bill.
print(f"\n{len(knobs)} knobs cost {calls} loss computations. For ONE step of gradient descent.")
print(f"A model with 1,000,000,000 knobs would cost {2 * 1_000_000_000:,} of them. Per step.")
