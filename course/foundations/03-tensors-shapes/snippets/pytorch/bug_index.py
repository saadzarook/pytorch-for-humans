import torch

t = torch.arange(12).reshape(3, 4)

try:
    t[3]
except IndexError as e:
    print("IndexError:", e)

print("3 rows means rows 0, 1 and 2. The last one is t[2] or t[-1]:", t[-1].tolist())
