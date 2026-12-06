import torch

a = torch.ones(2, 3)
b = torch.ones(2, 3)

try:
    a @ b
except RuntimeError as e:
    print("RuntimeError:", e)

print("inner sizes:", a.shape[1], "and", b.shape[0])
print("fix (if b was meant the other way round): a @ b.T has shape", tuple((a @ b.T).shape))
