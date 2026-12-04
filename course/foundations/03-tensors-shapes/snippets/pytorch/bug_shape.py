import torch

t = torch.arange(12)

try:
    t.reshape(5, 3)
except RuntimeError as e:
    print("RuntimeError:", e)

print("t has", t.numel(), "numbers, and 5 * 3 =", 5 * 3)
print("Fix: sizes that multiply to 12, like", tuple(t.reshape(4, 3).shape), "or let -1 work it out:", tuple(t.reshape(-1, 3).shape))
