"""NumPy-backed reverse-mode autodiff for a small, explicit operation set."""
import numpy as np


def _unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)


class Tensor:
    def __init__(self, data, parents=(), backward=None):
        self._data = np.array(data, dtype=np.float64, copy=True)
        if not np.isfinite(self._data).all():
            raise ValueError("tensor values must be finite")
        self._data.flags.writeable = False
        self.grad = np.zeros_like(self._data)
        self._parents = tuple(parents)
        self._backward = backward or (lambda _: None)

    @property
    def data(self):
        view = self._data.view()
        view.flags.writeable = False
        return view

    @staticmethod
    def wrap(value):
        return value if isinstance(value, Tensor) else Tensor(value)

    def __add__(self, other):
        other = self.wrap(other)
        def backward(g):
            self.grad += _unbroadcast(g, self._data.shape)
            other.grad += _unbroadcast(g, other._data.shape)
        return Tensor(self._data + other._data, (self, other), backward)

    __radd__ = __add__

    def __mul__(self, other):
        other = self.wrap(other)
        def backward(g):
            self.grad += _unbroadcast(g * other._data, self._data.shape)
            other.grad += _unbroadcast(g * self._data, other._data.shape)
        return Tensor(self._data * other._data, (self, other), backward)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self.wrap(other)

    def __rsub__(self, other):
        return self.wrap(other) + -self

    def __matmul__(self, other):
        other = self.wrap(other)
        if self._data.ndim != 2 or other._data.ndim != 2:
            raise ValueError("matmul requires two matrices")
        def backward(g):
            self.grad += g @ other._data.T
            other.grad += self._data.T @ g
        return Tensor(self._data @ other._data, (self, other), backward)

    def sum(self):
        def backward(g):
            self.grad += np.broadcast_to(g, self._data.shape)
        return Tensor(self._data.sum(), (self,), backward)

    def mean(self):
        if self._data.size == 0:
            raise ValueError("empty mean")
        return self.sum() * (1.0 / self._data.size)

    def tanh(self):
        output = np.tanh(self._data)
        def backward(g):
            self.grad += g * (1 - output * output)
        return Tensor(output, (self,), backward)

    def relu(self):
        def backward(g):
            self.grad += g * (self._data > 0)
        return Tensor(np.maximum(self._data, 0), (self,), backward)

    def backward(self, gradient=None):
        if gradient is None:
            if self._data.ndim != 0:
                raise ValueError("non-scalar output needs a gradient")
            gradient = np.array(1.)
        else:
            gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != self._data.shape or not np.isfinite(gradient).all():
            raise ValueError("invalid gradient")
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
            node.grad = np.zeros_like(node._data)
        self.grad = gradient.copy()
        for node in reversed(order):
            node._backward(node.grad)
