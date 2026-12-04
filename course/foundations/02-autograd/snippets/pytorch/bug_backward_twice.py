import torch

w = torch.tensor(3.0, requires_grad=True)
loss = (w - 2) ** 2
loss.backward()  # fine

try:
    loss.backward()  # the same graph, a second time
except RuntimeError as e:
    print("RuntimeError:", e)

# The fix: build the loss again. Every forward pass makes a fresh graph.
loss = (w - 2) ** 2
loss.backward()
print("\nRecomputed the loss first, and it works.")
