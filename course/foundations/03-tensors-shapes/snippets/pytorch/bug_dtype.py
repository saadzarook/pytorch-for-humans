import torch

scores = torch.tensor([1, 2, 4])  # whole numbers, so dtype is int64

try:
    scores.mean()
except RuntimeError as e:
    print("RuntimeError:", e)

print("fix: scores.float().mean() =", round(scores.float().mean().item(), 3))
