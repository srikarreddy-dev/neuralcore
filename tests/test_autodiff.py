import math
import pytest

from neuralcore import Value
from neuralcore.nn import Linear, SGD, Sequential, mse_loss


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


def test_linear_regression_scalar():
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


def test_division_power_and_log_gradients():
    x = Value(4)
    y = (x / 2).log() + x ** 2
    y.backward()
    assert y.data == pytest.approx(math.log(2) + 16)
    assert x.grad == pytest.approx(0.25 + 8)
    with pytest.raises(ZeroDivisionError):
        _ = x / 0
    with pytest.raises(ValueError):
        Value(-1).log()


def test_linear_layer_and_sgd_learn_line():
    layer = Linear(1, 1, activation=None, seed=7)
    optimizer = SGD(layer.parameters(), learning_rate=0.05)
    samples = [(-2.0, -3.0), (-1.0, -1.0), (0.0, 1.0), (1.0, 3.0), (2.0, 5.0)]
    initial = sum((layer([x])[0].data - target) ** 2 for x, target in samples)
    for _ in range(250):
        for x, target in samples:
            loss = mse_loss(layer([x]), [target])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    final = sum((layer([x])[0].data - target) ** 2 for x, target in samples)
    assert final < initial * 0.001
    assert layer([3.0])[0].data == pytest.approx(7.0, abs=0.05)


def test_sequential_parameter_deduplication_and_validation():
    first = Linear(1, 3, seed=1)
    second = Linear(3, 1, activation=None, seed=2)
    model = Sequential(first, second)
    assert len(model.parameters()) == 10
    assert len(model([0.5])) == 1
    with pytest.raises(ValueError):
        first([1, 2])
    with pytest.raises(ValueError):
        SGD(model.parameters(), learning_rate=0)
    with pytest.raises(ValueError):
        mse_loss([], [])
