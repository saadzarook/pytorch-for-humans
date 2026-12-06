import torch

table = torch.ones(4, 3)
per_row = torch.tensor([1.0, 2.0, 3.0, 4.0])  # shape (4,): one number per row

try:
    table + per_row
except RuntimeError as e:
    print("RuntimeError:", e)

print("fix: table + per_row[:, None] has shape", tuple((table + per_row[:, None]).shape))
