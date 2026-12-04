class Value:
    """A number that remembers how it was made, so it can pass blame backwards."""

    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0  # "if I go up by 1, the loss goes up by this much"
        self._parents = parents
        self._pass_blame = lambda: None  # filled in by the operation that made this Value

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def pass_blame():  # add: both inputs get the output's blame, unchanged
            self.grad += out.grad
            other.grad += out.grad

        out._pass_blame = pass_blame
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def pass_blame():  # multiply: each input gets the blame times the OTHER input
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._pass_blame = pass_blame
        return out

    def __pow__(self, n):  # n is a plain number, like 2
        out = Value(self.data**n, (self,))

        def pass_blame():  # power: the slope of x**n is n * x**(n - 1)
            self.grad += n * self.data ** (n - 1) * out.grad

        out._pass_blame = pass_blame
        return out

    def __sub__(self, other):  # a - b is just a + (b * -1): no new rule needed
        return self + other * -1

    def backward(self):
        # Line the Values up so each one comes after everything it was made from...
        order, seen = [], set()

        def visit(v):
            if v not in seen:
                seen.add(v)
                for parent in v._parents:
                    visit(parent)
                order.append(v)

        visit(self)
        # ...then walk that line backwards, starting from the loss.
        self.grad = 1.0
        for v in reversed(order):
            v._pass_blame()


distance = [0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6]
minutes = [11.7, 11.2, 13.5, 13.0, 16.4, 17.8, 18.4, 21.9, 20.9, 23.2, 25.3, 24.7]

w, b = Value(0.0), Value(0.0)  # start with a terrible guess
lr = 0.1
losses = []

for step in range(200):
    # Forward: build the loss out of Values, one delivery at a time. w and b are used 12 times each.
    loss = Value(0.0)
    for d, m in zip(distance, minutes):
        loss = loss + (w * d + b - m) ** 2
    loss = loss * (1 / len(distance))  # the mean of the squared errors
    losses.append(loss.data)
    if step % 25 == 0:  # report BEFORE stepping, so loss, w and b all describe the same moment
        print(f"step {step:3d}   loss {loss.data:8.3f}   w {w.data:6.3f}   b {b.data:6.3f}")

    w.grad, b.grad = 0.0, 0.0  # wipe last step's blame (this is zero_grad)
    loss.backward()  # no slope formulas anywhere: the graph works them out

    w.data -= lr * w.grad  # step downhill
    b.data -= lr * b.grad

print(f"\nLearned: delivery takes {b.data:.2f} min + {w.data:.2f} min per km")
