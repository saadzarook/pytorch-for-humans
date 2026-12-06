# Runs after your code, in the same namespace. Peeking is allowed. ;)
import numpy as _np

_table = _np.column_stack([deliveries, _np.ones(len(minutes))])
_exact = _np.linalg.lstsq(_table, minutes, rcond=None)[0]
_want = float(_exact[0] * 2000.0 + _exact[1] * 3.0 + _exact[2])
_want_scaled = (_np.array([2000.0, 3.0]) - deliveries.mean(axis=0)) / deliveries.std(axis=0)

challenge_passed = False
if _np.allclose(new_scaled, [2000.0, 3.0]):
    print("❌ TODO 1: new_scaled is still the raw input. Subtract the training mean, divide by the training spread.")
elif not _np.allclose(new_scaled, _want_scaled, atol=1e-6):
    print(f"❌ TODO 1: new_scaled is {_np.round(new_scaled, 3).tolist()}, expected about {_np.round(_want_scaled, 3).tolist()}.")
    print("   Use `mean` and `spread` from the training data, not anything computed from the new delivery.")
elif predicted is None:
    print("❌ TODO 1 is right! TODO 2 is still None: new_scaled @ w + b.")
elif abs(float(predicted) - _want) < 0.05:
    challenge_passed = True
    print(f"✅ Nailed it! About {_want:.1f} minutes, which is what the exact least-squares line says too.")
else:
    print(f"❌ predicted is {float(predicted):.2f}, but the answer is about {_want:.1f} minutes. It is new_scaled @ w + b.")
