# NeuralCore

## v0.3.0 milestone

Run python -m neuralcore.xor for the seeded 2→4→1 XOR experiment. Full-batch MSE and scalar SGD are used; this is not a general tensor engine.

A tiny reverse-mode autodiff and neural-network learning framework built from scalar Python operations. No NumPy, PyTorch, GPU or model API is required.

## Run

    python -m pip install -e ".[dev]"
    python -m pytest -q

## v0.2.0

- Scalar reverse-mode autodiff with shared-node gradient accumulation.
- Addition, subtraction, multiplication, division, powers, exp, log, tanh and ReLU.
- Iterative graph traversal and repeatable gradient reset.
- Linear layers, Sequential composition, SGD and mean-squared error.
- Deterministic scalar linear-regression and layer-training tests.
- Python 3.11–3.13 CI.

This is an educational scalar framework, not a tensor library. It has no broadcasting, GPU, vectorized kernels, convolution, batching engine, automatic mixed precision or production numerical guarantees. Parameters are mutable scalar Values and the training loop is intentionally explicit.
