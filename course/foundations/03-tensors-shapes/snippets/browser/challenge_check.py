# Runs after your code, in the same namespace. Peeking is allowed. ;)
import numpy as _np

challenge_passed = False
_shape = getattr(photos, "shape", None)
if _shape != (2, 3, 4):
    print(f"❌ photos has shape {_shape}, but we want (2, 3, 4). TODO 1: flat.reshape(2, 3, 4), or let -1 work one out.")
elif int(photos[1, 2, 3]) != 123 or int(photos[0, 1, 2]) != 12:
    print("❌ The shape is right, but the pixels are in the wrong places. Use reshape on `flat` as it is: no sorting, no swapping.")
elif corner is None or int(corner) != 123:
    print(f"❌ corner is {corner}, but it should be 123. TODO 2: photos[photo, row, column], counting from 0.")
elif left_edges is None or getattr(left_edges, "shape", None) != (2, 3):
    print(f"❌ left_edges should have shape (2, 3): every photo, every row, column 0. A colon means \"all of them\".")
elif not _np.array_equal(left_edges, [[0, 10, 20], [100, 110, 120]]):
    print(f"❌ left_edges has the right shape but the wrong numbers: {left_edges.tolist()}. You want column 0.")
else:
    challenge_passed = True
    print("✅ Nailed it! Three dimensions, read back in the right order: photo, then row, then column.")
