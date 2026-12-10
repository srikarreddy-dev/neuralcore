"""Scalar reverse-mode automatic differentiation."""
import math

__version__ = "0.2.0"


class Value:
    """A scalar in a reverse-mode computation graph."""

    def __init__(self, data, parents=(), backward=None):
        self.data = float(data)
        if not math.isfinite(self.data):
            raise ValueError("non-finite value")
        self.grad = 0.0
        self._parents = tuple(parents)
        self._backward = backward or (lambda _: None)

    @staticmethod
    def wrap(value):
        return value if isinstance(value, Value) else Value(value)

    def __add__(self, other):
        other = self.wrap(other)
        def backward(g):
            self.grad += g
            other.grad += g
        return Value(self.data + other.data, (self, other), backward)

    __radd__ = __add__

    def __mul__(self, other):
        other = self.wrap(other)
        left, right = self.data, other.data
        def backward(g):
            self.grad += right * g
            other.grad += left * g
        return Value(left * right, (self, other), backward)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self.wrap(other)

    def __rsub__(self, other):
        return self.wrap(other) + -self

    def __truediv__(self, other):
        other = self.wrap(other)
        if other.data == 0:
            raise ZeroDivisionError("division by zero")
        left, right = self.data, other.data
        def backward(g):
            self.grad += g / right
            other.grad -= g * left / (right * right)
        return Value(left / right, (self, other), backward)

    def __rtruediv__(self, other):
        return self.wrap(other) / self

    def __pow__(self, exponent):
        exponent = float(exponent)
        output = self.data ** exponent
        if not math.isfinite(output):
            raise ValueError("non-finite power result")
        def backward(g):
            if exponent == 0:
                return
            self.grad += g * exponent * (self.data ** (exponent - 1))
        return Value(output, (self,), backward)

    def exp(self):
        output = math.exp(self.data)
        def backward(g):
            self.grad += output * g
        return Value(output, (self,), backward)

    def log(self):
        if self.data <= 0:
            raise ValueError("log requires a positive value")
        def backward(g):
            self.grad += g / self.data
        return Value(math.log(self.data), (self,), backward)

    def tanh(self):
        output = math.tanh(self.data)
        def backward(g):
            self.grad += (1 - output * output) * g
        return Value(output, (self,), backward)

    def relu(self):
        positive = self.data > 0
        def backward(g):
            self.grad += g if positive else 0.0
        return Value(max(0.0, self.data), (self,), backward)

    def zero_grad(self):
        self.grad = 0.0

    def backward(self, gradient=1.0):
        """Reset reachable gradients, then accumulate from the supplied seed."""
        gradient = float(gradient)
        if not math.isfinite(gradient):
            raise ValueError("backward gradient must be finite")
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in node._parents)
        for node in order:
            node.grad = 0.0
        self.grad = gradient
        for node in reversed(order):
            node._backward(node.grad)

    def __repr__(self):
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"
