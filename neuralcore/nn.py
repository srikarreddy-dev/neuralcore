"""Small neural-network layers and optimizers built on NeuralCore.Value."""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

from . import Value


class Linear:
    def __init__(self, in_features: int, out_features: int, *, activation: str | None = "tanh",
                 seed: int = 0):
        if in_features < 1 or out_features < 1:
            raise ValueError("layer dimensions must be positive")
        if activation not in (None, "tanh", "relu"):
            raise ValueError("activation must be None, tanh or relu")
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        rng = random.Random(seed)
        limit = math.sqrt(6.0 / (in_features + out_features))
        self.weights = [
            [Value(rng.uniform(-limit, limit)) for _ in range(in_features)]
            for _ in range(out_features)
        ]
        self.biases = [Value(0.0) for _ in range(out_features)]

    def __call__(self, inputs: Sequence[float | Value]) -> list[Value]:
        if len(inputs) != self.in_features:
            raise ValueError(f"expected {self.in_features} inputs, got {len(inputs)}")
        values = [Value.wrap(value) for value in inputs]
        outputs = []
        for weights, bias in zip(self.weights, self.biases):
            total = sum((weight * value for weight, value in zip(weights, values)), Value(0.0)) + bias
            if self.activation == "tanh":
                total = total.tanh()
            elif self.activation == "relu":
                total = total.relu()
            outputs.append(total)
        return outputs

    def parameters(self) -> list[Value]:
        return [*self.biases, *(weight for row in self.weights for weight in row)]


class Sequential:
    def __init__(self, *layers):
        if not layers:
            raise ValueError("Sequential requires at least one layer")
        self.layers = tuple(layers)

    def __call__(self, inputs):
        values = inputs
        for layer in self.layers:
            values = layer(values)
        return values

    def parameters(self) -> list[Value]:
        result = []
        seen = set()
        for layer in self.layers:
            for parameter in layer.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    result.append(parameter)
        return result


class SGD:
    def __init__(self, parameters: Iterable[Value], learning_rate: float = 0.01):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        self.parameters = tuple(parameters)
        self.learning_rate = learning_rate
        if len({id(parameter) for parameter in self.parameters}) != len(self.parameters):
            raise ValueError("optimizer parameters must be unique")

    def step(self):
        for parameter in self.parameters:
            parameter.data -= self.learning_rate * parameter.grad

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("learning rate must be finite and positive")
        self._learning_rate = value

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()


def mse_loss(predictions: Sequence[float | Value], targets: Sequence[float]) -> Value:
    if not predictions or len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same non-zero length")
    errors = [(Value.wrap(prediction) - target) ** 2 for prediction, target in zip(predictions, targets)]
    return sum(errors, Value(0.0)) * (1.0 / len(errors))
