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

# A guess: 0.005 minutes per metre, 1 minute per pizza, plus 8 minutes for everything else.
w = np.array([0.005, 1.0])  # one knob per column
b = 8.0

predicted = deliveries @ w + b  # (12, 2) @ (2,) -> (12,), then + b broadcasts
print("deliveries", deliveries.shape, "@ w", w.shape, "->", predicted.shape)
for row, guess, actual in list(zip(deliveries, predicted, minutes))[:3]:
    print(f"  {row[0]:5.0f} m, {row[1]:.0f} pizza(s): predicted {guess:5.1f} min, actually {actual} min")
print("loss (mean squared error):", round(np.mean((predicted - minutes) ** 2), 2))
