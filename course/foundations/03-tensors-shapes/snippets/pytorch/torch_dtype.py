import numpy as np
import torch

whole = torch.tensor([1, 2, 3])  # whole numbers in...
decimal = torch.tensor([1.0, 2.0, 3.0])  # ...decimal numbers in
print("whole  ", whole.dtype)
print("decimal", decimal.dtype)

# Convert when you need to:
print("whole.float()  ", whole.float().dtype)
print("decimal.long() ", decimal.long().dtype, " <- chops off the decimals")

# NumPy's default decimal is 64-bit; PyTorch's is 32-bit. from_numpy keeps NumPy's.
from_numpy = torch.from_numpy(np.array([1.5, 2.5]))
print("from_numpy     ", from_numpy.dtype, "->", from_numpy.float().dtype, "after .float()")
