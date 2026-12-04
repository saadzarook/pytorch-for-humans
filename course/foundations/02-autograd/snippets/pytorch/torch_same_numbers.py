import torch

# The one-neuron model from the first sim.
x, y = 2.0, 7.0
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
loss = (w * x + b - y) ** 2
loss.backward()
print(f"one neuron:  loss = {loss.item()},  w.grad = {w.grad.item()},  b.grad = {b.grad.item()}")

# One knob, used twice (the second sim).
w = torch.tensor(1.0, requires_grad=True)
loss = (w * 1.0 - 3.0) ** 2 + (w * 2.0 - 5.0) ** 2
loss.backward()
print(f"used twice:  loss = {loss.item()},  w.grad = {w.grad.item()}")
