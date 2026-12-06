import numpy as np

# One row per delivery: (distance in METRES, number of pizzas in the order)
deliveries = np.array([
    [500.0, 1.0],
    [800.0, 2.0],
    [1000.0, 1.0],
    [1300.0, 3.0],
    [1500.0, 1.0],
    [1900.0, 2.0],
    [2200.0, 4.0],
    [2500.0, 1.0],
    [2800.0, 3.0],
    [3000.0, 2.0],
    [3300.0, 5.0],
    [3600.0, 2.0],
])
minutes = np.array([11.7, 12.7, 13.5, 16.0, 16.4, 19.3, 22.9, 21.9, 23.9, 24.7, 31.3, 26.2])


def train(X, y, lr, steps):
    """Lesson 1's loop, for any number of columns. Returns the knobs and the loss after each step."""
    w = np.zeros(X.shape[1])  # one knob per column
    b = 0.0
    losses = []
    for step in range(steps):
        error = X @ w + b - y  # all 12 predictions at once (lesson 4)
        losses.append(np.mean(error**2))
        w = w - lr * (2 * X.T @ error / len(y))  # slope for every column's knob, in one go
        b = b - lr * (2 * error.mean())
    return w, b, losses


# Put both columns on the same ruler: subtract each column's mean, divide by its spread.
mean = deliveries.mean(axis=0)  # shape (2,): one per column
spread = deliveries.std(axis=0)
scaled = (deliveries - mean) / spread  # broadcasting, lesson 4

w, b, losses = train(scaled, minutes, lr=0.1, steps=200)  # lesson 1's learning rate again
print(f"loss: {losses[0]:.1f} at the start, {losses[10]:.2f} after 10 steps, {losses[-1]:.2f} after 200")
print("knobs on the scaled data:", w.round(2), " bias:", round(b, 2))

# Those knobs are "minutes per one spread". Divide by the spread to read them in real units.
per_metre, per_pizza = w / spread
base = b - np.sum(w * mean / spread)
print(f"\nLearned: {base:.2f} min + {per_metre * 1000:.2f} min per km + {per_pizza:.2f} min per pizza")

# Sanity check against NumPy's exact least-squares answer
table = np.column_stack([deliveries, np.ones(len(minutes))])
exact = np.linalg.lstsq(table, minutes, rcond=None)[0]
print(f"Exact:   {exact[2]:.2f} min + {exact[0] * 1000:.2f} min per km + {exact[1]:.2f} min per pizza")
