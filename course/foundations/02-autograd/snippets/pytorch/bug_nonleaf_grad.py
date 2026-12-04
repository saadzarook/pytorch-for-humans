import warnings

import torch

w = torch.tensor(1.0, requires_grad=True)
p = w * 2.0  # an in-between value, not a knob
loss = (p - 5.0) ** 2
loss.backward()

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print("w.grad =", w.grad)
    print("p.grad =", p.grad)
print("UserWarning:", str(caught[0].message).split(". ")[0] + ".")

# The fix, if you really want it: ask for it BEFORE calling backward().
p = w * 2.0
p.retain_grad()
loss = (p - 5.0) ** 2
loss.backward()
print("\nwith p.retain_grad():  p.grad =", p.grad)
