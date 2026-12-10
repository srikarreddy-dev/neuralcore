# NeuralCore

**Python scalar reverse-mode automatic differentiation.**

Version 0.1.0 — AI-assisted educational starter, not a production system.

## Run

Requires Python 3.11+.

    python -m pip install -e ".[dev]"
    python -m pytest -q

## Implemented scope

Scalar graph operations, shared-node gradient accumulation, iterative traversal, tanh/ReLU and finite-difference gradient checks. A deterministic linear regression test trains two scalar parameters. Graph values are intended to remain unchanged between forward and backward passes. Gradients reset per backward pass. No tensor engine, GPU, neural network layers or NumPy integration yet.

## Roadmap to v1.0

NumPy tensors and broadcasting, neural network layers, optimizers, numerical gradient tests, serialization, training demo and measured benchmarks.

Milestones will be tested before being called complete. No paid services or credentials required.

MIT license.
