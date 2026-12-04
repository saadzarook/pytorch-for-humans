import torch

w = torch.tensor(3.0)  # forgot requires_grad=True
loss = (w - 2) ** 2

try:
    loss.backward()
except RuntimeError as e:
    print("RuntimeError:", e)

print("w.requires_grad =", w.requires_grad, "| loss.grad_fn =", loss.grad_fn)
