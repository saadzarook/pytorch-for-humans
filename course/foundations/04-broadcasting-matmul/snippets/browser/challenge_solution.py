import numpy as np

orders = np.array([[2, 0, 1], [1, 1, 2], [0, 3, 0], [4, 1, 4]])  # 4 customers x 3 items
prices = np.array([8.0, 10.0, 2.0])  # one price per item
fee = 3.0  # delivery fee, the same for everyone
discount = np.array([0.0, 0.1, 0.5, 0.2])  # one discount per CUSTOMER (0.1 means 10% off)

# The slow way. It works, and it is what we want to replace.
totals_loop = []
for customer in orders:
    total = fee
    for count, price in zip(customer, prices):
        total += count * price
    totals_loop.append(float(total))

# TODO 1: the same four totals in ONE line, with no loop. (Hint: @, then add the fee.)
totals = orders @ prices + fee

# TODO 2: a (4, 3) table of what each customer pays for each item, after THEIR discount.
# orders * prices is the cost before discount. The discount needs to become a column.
discounted = orders * prices * (1 - discount[:, np.newaxis])

print("loop:  ", totals_loop)
print("totals:", totals)
print("discounted:", None if discounted is None else discounted.shape)
