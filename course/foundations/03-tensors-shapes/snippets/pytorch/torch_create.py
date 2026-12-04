import numpy as np
import torch

torch.manual_seed(0)

from_list = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # from your own numbers
zeros = torch.zeros(2, 3)  # filled with 0
ones = torch.ones(4)  # filled with 1
counting = torch.arange(12)  # 0, 1, 2, ... 11
random = torch.rand(2, 3, 4)  # random numbers between 0 and 1
from_numpy = torch.from_numpy(np.array([1.5, 2.5]))  # from a NumPy array

for name, t in [("from_list", from_list), ("zeros", zeros), ("ones", ones),
                ("counting", counting), ("random", random), ("from_numpy", from_numpy)]:
    print(f"{name:10s}  shape {str(tuple(t.shape)):9s}  dtype {str(t.dtype):13s}  device {t.device}")
