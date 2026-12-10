# NeuralCore

## v0.9.0 development preview

Vectorized MLP, stable cross entropy, Adam, bounded JSON weights and seeded XOR classification. See [milestones and limits](docs/v0.9.md). AI-assisted educational implementation.

## v0.4.0 milestone

NumPy-backed `neuralcore.tensor.Tensor` supports broadcast-aware add/multiply/subtract, 2D matrix multiplication, scalar sum/mean, tanh/ReLU and reverse-mode gradients. Finite-difference matrix tests and broadcasting tests cover shared graph edges. Tensor data is read-only by convention; this is not a full tensor framework, optimizer integration, GPU backend or batched matmul implementation.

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
