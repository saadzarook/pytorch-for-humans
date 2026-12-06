# Runs after your code, in the same namespace. Peeking is allowed. ;)
import numpy as _np

_orders = _np.array([[2, 0, 1], [1, 1, 2], [0, 3, 0], [4, 1, 4]])
_prices = _np.array([8.0, 10.0, 2.0])
_disc = _np.array([0.0, 0.1, 0.5, 0.2])
_want_totals = [sum(c * p for c, p in zip(row, _prices)) + 3.0 for row in _orders]
_want_table = _np.array([[c * p * (1 - d) for c, p in zip(row, _prices)] for row, d in zip(_orders, _disc)])

challenge_passed = False
if totals is None:
    print("❌ TODO 1 is still None. Counts times prices, added up per customer, is one @. Then add the fee.")
elif _np.shape(totals) != (4,):
    print(f"❌ totals has shape {_np.shape(totals)}, but we want (4,): one number per customer.")
elif not _np.allclose(totals, _want_totals):
    print(f"❌ totals is {_np.round(totals, 2).tolist()}, but the loop says {_want_totals}. Did the fee go in?")
elif discounted is None:
    print("❌ TODO 1 is right! TODO 2 is still None. Start from orders * prices.")
elif _np.shape(discounted) != (4, 3):
    print(f"❌ discounted has shape {_np.shape(discounted)}, but we want (4, 3). If you got an error-free (4, 4) or a crash, the discount is lining up with the wrong dimension.")
elif not _np.allclose(discounted, _want_table):
    print("❌ Right shape, wrong numbers. Each ROW (customer) should be scaled by (1 - that customer's discount).")
    print("   discount has shape (4,). To stretch across the 3 items it must be (4, 1): discount[:, np.newaxis].")
else:
    challenge_passed = True
    print("✅ Nailed it! One @ for the totals, and a column that broadcasts across the items for the discount.")
