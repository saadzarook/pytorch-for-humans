import torch

t = torch.arange(6).reshape(2, 3)
flipped = t.T  # swap rows and columns: this does NOT move memory either

try:
    flipped.view(6)
except RuntimeError as e:
    print("RuntimeError:", e)

print("fix: flipped.reshape(6) =", flipped.reshape(6).tolist())
