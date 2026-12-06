import numpy as np

# 4 customers (rows) x 3 menu items (columns): margherita, pepperoni, cola
orders = np.array([[2, 0, 1], [1, 1, 2], [0, 3, 0], [4, 1, 4]])
prices = np.array([8.0, 10.0, 2.0])  # one price per item: shape (3,)

# (4, 3) * (3,): the row of prices is reused for every customer.
cost = orders * prices
print("cost per item:")
print(cost)
print("each customer's total:", cost.sum(axis=1))

# One tip per CUSTOMER: shape (4,). Adding it to a (4, 3) table lines 4 up against 3...
tip = np.array([0.0, 2.0, 1.0, 5.0])
try:
    cost + tip
except ValueError as e:
    print("\nValueError:", e)

# ...so say what you mean: make it a column, shape (4, 1). Now it stretches across the items.
print("tip as a column:", tip[:, np.newaxis].shape, "-> cost + tip column:", (cost + tip[:, np.newaxis]).shape)
