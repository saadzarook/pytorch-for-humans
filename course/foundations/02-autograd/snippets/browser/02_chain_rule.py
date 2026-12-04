x, y = 2.0, 7.0  # data: when the input is 2, the answer should be 7
w, b = 1.0, 0.5  # knobs

# Forward: one tiny step at a time, keeping every value along the way.
z = w * x  # multiply
p = z + b  # add the bias: this is the prediction
e = p - y  # how wrong is it?
L = e**2  # the loss
print(f"forward:     z = {z}, p = {p}, e = {e}, L = {L}")

# Each tiny step has an easy slope of its own: "if my input goes up by 1, my output goes up by..."
dL_de = 2 * e  # square:   the slope of e² is 2e
de_dp = 1.0  # subtract: p up by 1 -> e up by 1
dp_dz = 1.0  # add:      z up by 1 -> p up by 1
dp_db = 1.0  #           b up by 1 -> p up by 1
dz_dw = x  # multiply: w up by 1 -> z up by x

# Chain rule: to blame a knob, MULTIPLY the slopes along the path from the loss back to it.
grad_w = dL_de * de_dp * dp_dz * dz_dw
grad_b = dL_de * de_dp * dp_db
print(f"chain rule:  slope for w = {grad_w:.3f},  slope for b = {grad_b:.3f}")


# Check with lesson 1's nudging trick.
def loss_fn(w, b):
    return (w * x + b - y) ** 2


nudge = 0.001
slope_w = (loss_fn(w + nudge, b) - loss_fn(w - nudge, b)) / (2 * nudge)
slope_b = (loss_fn(w, b + nudge) - loss_fn(w, b - nudge)) / (2 * nudge)
print(f"nudging:     slope for w = {slope_w:.3f},  slope for b = {slope_b:.3f}")
