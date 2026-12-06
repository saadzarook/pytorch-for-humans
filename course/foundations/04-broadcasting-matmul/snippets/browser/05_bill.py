import numpy as np

orders = np.array([[2, 0, 1], [1, 1, 2], [0, 3, 0], [4, 1, 4]])  # 4 customers x 3 items
prices = np.array([8.0, 10.0, 2.0])  # 3 prices

# "Multiply each count by its price and add them up" is exactly what @ does.
print("totals:", orders @ prices)

# Two price lists side by side (columns: eat-in, delivery) give two totals per customer.
price_lists = np.array([[8.0, 9.5], [10.0, 12.0], [2.0, 2.5]])  # 3 items x 2 lists
print("shapes:", orders.shape, "@", price_lists.shape, "->", (orders @ price_lists).shape)
print(orders @ price_lists)

# Lesson 1's line is one too. Put a column of ones next to the distances...
distance = np.array([0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6])
table = np.column_stack([distance, np.ones(len(distance))])  # 12 rows: (distance, 1)
knobs = np.array([4.84, 8.33])  # (w, b)
# ...and every row becomes distance * w + 1 * b.
print("same as w * distance + b?", np.allclose(table @ knobs, 4.84 * distance + 8.33))
