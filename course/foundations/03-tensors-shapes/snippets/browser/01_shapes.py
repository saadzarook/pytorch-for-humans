import numpy as np

oven = np.array(240.0)  # one number: the oven temperature
distance = np.array([0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6])  # a row of numbers
deliveries = np.array([
    [0.5, 11.7],
    [0.8, 11.2],
    [1.0, 13.5],
    [1.3, 13.0],
    [1.5, 16.4],
    [1.9, 17.8],
    [2.2, 18.4],
    [2.5, 21.9],
    [2.8, 20.9],
    [3.0, 23.2],
    [3.3, 25.3],
    [3.6, 24.7],
])  # a table: one row per delivery, columns = (distance, minutes)
photos = np.zeros((2, 3, 4))  # 2 tiny photos, each 3 pixels tall and 4 pixels wide

for name, t in [("oven", oven), ("distance", distance), ("deliveries", deliveries), ("photos", photos)]:
    print(f"{name:10s}  shape {str(t.shape):9s}  dimensions: {t.ndim}   numbers inside: {t.size}")
