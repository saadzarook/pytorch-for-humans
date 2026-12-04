import torch

x, y = 2.0, 7.0
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
loss = (w * x + b - y) ** 2

# Every result remembers the operation that made it, in .grad_fn.
# Follow the trail backwards from the loss, always taking the first input:
node = loss.grad_fn
while node is not None:
    print(type(node).__name__)
    node = node.next_functions[0][0] if node.next_functions else None

print()
print("w is a leaf (a knob we made ourselves):", w.is_leaf, "| w.grad_fn =", w.grad_fn)
print("loss is a leaf:", loss.is_leaf)
