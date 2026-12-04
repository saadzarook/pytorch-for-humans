import torch

a = torch.arange(12)
b = a.reshape(3, 4)  # a new shape over the SAME memory

b[0, 0] = 99
print("changed b[0, 0], and a[0] is now", a[0].item())

c = a.reshape(3, 4).clone()  # .clone() makes a real, separate copy
c[0, 1] = -5
print("changed c[0, 1], and a[1] is still", a[1].item())
