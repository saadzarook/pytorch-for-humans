import torch

w = torch.tensor(3.0, requires_grad=True)
loss = (w - 2) ** 2

try:
    loss.numpy()
except RuntimeError as e:
    print("RuntimeError:", e)

print("fix for one number: loss.item() =", loss.item())
print("fix for arrays:     loss.detach().numpy() =", loss.detach().numpy())
