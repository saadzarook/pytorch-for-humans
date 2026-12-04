import torch

distance = torch.tensor([0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6])
minutes = torch.tensor([11.7, 11.2, 13.5, 13.0, 16.4, 17.8, 18.4, 21.9, 20.9, 23.2, 25.3, 24.7])

# The curved model from section 1: three knobs now.
a = torch.tensor(0.5, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(5.0, requires_grad=True)

predicted = a * distance**2 + w * distance + b
loss = ((predicted - minutes) ** 2).mean()
loss.backward()  # ONE backward pass fills in all three slopes

for name, knob in [("a", a), ("w", w), ("b", b)]:
    print(f"slope for {name} = {knob.grad.item():8.3f}")
