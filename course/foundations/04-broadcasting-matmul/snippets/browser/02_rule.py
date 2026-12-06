import numpy as np


def broadcast_shape(a, b):
    """The whole rule: line the shapes up from the right, then compare each pair of sizes."""
    result = []
    for i in range(1, max(len(a), len(b)) + 1):
        size_a = a[-i] if i <= len(a) else 1  # a missing size counts as 1
        size_b = b[-i] if i <= len(b) else 1
        if size_a == size_b or size_b == 1:
            result.insert(0, size_a)
        elif size_a == 1:
            result.insert(0, size_b)
        else:
            return f"no: {size_a} and {size_b} differ, and neither is 1"
    return tuple(result)


pairs = [((2, 3), ()), ((2, 3), (3,)), ((2, 3), (2, 1)), ((3, 1), (1, 4)), ((3,), (3, 1)), ((2, 3), (2,))]
for a, b in pairs:
    ours = broadcast_shape(a, b)
    try:
        theirs = np.broadcast_shapes(a, b)
    except ValueError:
        theirs = "refused"
    print(f"{str(a):7s} with {str(b):6s} -> {str(ours):38s} NumPy says: {theirs}")
