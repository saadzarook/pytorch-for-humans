class MiniTensor:
    """A flat list of numbers, plus a shape that says how to read it."""

    def __init__(self, data, shape):
        self.data = data  # the memory: one flat list
        self.shape = shape
        # How far to jump in memory for one step along each dimension.
        self.strides = []
        jump = 1
        for size in reversed(shape):
            self.strides.insert(0, jump)
            jump *= size

    def __getitem__(self, index):  # t[1, 3]
        position = sum(i * jump for i, jump in zip(index, self.strides))
        return self.data[position]

    def reshape(self, shape):
        count = 1
        for size in shape:
            count *= size
        if count != len(self.data):
            raise ValueError(f"shape '{list(shape)}' is invalid for input of size {len(self.data)}")
        return MiniTensor(self.data, shape)  # the SAME list, a new way to read it


t = MiniTensor(list(range(12)), (3, 4))
print("t is", t.shape, "with strides", t.strides, "-> t[1, 3] =", t[1, 3])

u = t.reshape((2, 6))
print("u is", u.shape, "with strides", u.strides, "-> u[1, 1] =", u[1, 1])

cube = t.reshape((2, 2, 3))
print("cube is", cube.shape, "with strides", cube.strides, "-> cube[1, 0, 1] =", cube[1, 0, 1])

# All three read the same memory. Change it through one, and the others see it.
t.data[7] = 99
print("after t.data[7] = 99:  t[1, 3] =", t[1, 3], "  u[1, 1] =", u[1, 1], "  cube[1, 0, 1] =", cube[1, 0, 1])

try:
    t.reshape((5, 3))
except ValueError as e:
    print("ValueError:", e)
