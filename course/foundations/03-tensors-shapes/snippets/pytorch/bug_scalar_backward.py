import torch

w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
errors = (w * 2 - 5) ** 2  # three numbers, shape (3,)

try:
    errors.backward()
except RuntimeError as e:
    print("RuntimeError:", e)

loss = errors.sum()  # one number, shape ()
loss.backward()
print("fix: reduce to one number first. loss has shape", tuple(loss.shape), "and w.grad =", w.grad.tolist())
