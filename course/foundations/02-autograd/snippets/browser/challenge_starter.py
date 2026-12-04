import math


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

    def tanh(self):
        # TODO 1: the forward value. Replace 0.0 with math.tanh(self.data)
        out = Value(0.0, (self,))

        def pass_blame():
            # TODO 2: tanh's own slope is (1 - out.data**2). Replace 0.0 with that slope times out.grad
            self.grad += 0.0

        out._pass_blame = pass_blame
        return out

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


# A one-neuron "network": squash w * x + b through tanh, then score it.
x, target = 0.5, 0.8
w, b = Value(1.2), Value(-0.3)
loss = ((w * x + b).tanh() - target) ** 2
loss.backward()
print(f"loss = {loss.data:.4f},  w.grad = {w.grad:.4f},  b.grad = {b.grad:.4f}")
