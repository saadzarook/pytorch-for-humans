import torch

w = torch.tensor(1.0, requires_grad=True)

# The two branches of "one knob, used twice", as two separate losses.
loss1 = (w * 1.0 - 3.0) ** 2
loss2 = (w * 2.0 - 5.0) ** 2

loss1.backward()
print("after loss1.backward():  w.grad =", w.grad.item())
loss2.backward()  # ADDS to what is already there
print("after loss2.backward():  w.grad =", w.grad.item())

w.grad.zero_()  # what optimizer.zero_grad() does for every knob
print("after w.grad.zero_():    w.grad =", w.grad.item())
