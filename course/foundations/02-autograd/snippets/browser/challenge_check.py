# Runs after your code, in the same namespace. Peeking is allowed. ;)
import math as _math


def _true_loss(_w, _b):
    return (_math.tanh(_w * x + _b) - target) ** 2


_h = 1e-5
_slope_w = (_true_loss(1.2 + _h, -0.3) - _true_loss(1.2 - _h, -0.3)) / (2 * _h)  # the nudging trick
_slope_b = (_true_loss(1.2, -0.3 + _h) - _true_loss(1.2, -0.3 - _h)) / (2 * _h)

# A second test on its own: tanh by itself, at a different spot.
_v = Value(-1.3)
_t = _v.tanh()
_t.backward()

challenge_passed = False
if abs(loss.data - _true_loss(1.2, -0.3)) > 1e-9 or abs(_t.data - _math.tanh(-1.3)) > 1e-9:
    print("❌ The forward value is off. TODO 1: out should hold math.tanh(self.data).")
elif w.grad == 0 and b.grad == 0:
    print("❌ The forward pass is right, but no blame reaches w and b. TODO 2 is still passing back 0.")
elif abs(w.grad - _slope_w) < 1e-6 and abs(b.grad - _slope_b) < 1e-6 and abs(_v.grad - (1 - _math.tanh(-1.3) ** 2)) < 1e-9:
    challenge_passed = True
    print(f"✅ Nailed it! Nudging gives w: {_slope_w:.4f}, b: {_slope_b:.4f}. Your tanh passes back exactly that.")
else:
    print(f"❌ Close: you got w.grad = {w.grad:.4f}, but nudging says {_slope_w:.4f}.")
    print("   Check TODO 2: (1 - out.data**2) * out.grad, and it must be ADDED with +=.")
