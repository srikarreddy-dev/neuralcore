import math
import pytest
from neuralcore import Value


def test_shared_nodes_and_reset():
    x = Value(3)
    y = x*x + 2*x
    y.backward()
    assert y.data == 15
    assert x.grad == 8
    y.backward()
    assert x.grad == 8


def test_finite_difference():
    for v in [-2., -.1, .7, 3.]:
        x = Value(v)
        y = (x*x + 2*x).tanh()
        y.backward()
        f = lambda t: math.tanh(t*t + 2*t)
        expected = (f(v+1e-5)-f(v-1e-5))/2e-5
        assert x.grad == pytest.approx(expected, abs=1e-8)


def test_relu_and_invalid():
    x = Value(-1)
    x.relu().backward()
    assert x.grad == 0
    with pytest.raises(ValueError):
        Value(float('nan'))


def test_deep_graph():
    x = Value(1)
    y = x
    for _ in range(3000):
        y = y + 1
    y.backward()
    assert x.grad == 1


def test_linear_regression():
    w, b = Value(0), Value(0)
    for _ in range(100):
        loss = Value(0)
        for x in [-2, -1, 0, 1, 2]:
            error = w*x + b - (3*x + 2)
            loss = loss + error*error * 0.2
        loss.backward()
        w.data -= .1*w.grad
        b.data -= .1*b.grad
    assert w.data == pytest.approx(3, abs=1e-6)
    assert b.data == pytest.approx(2, abs=1e-6)
