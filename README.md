# NeuralCore

[Product guide and edition roadmap](docs/product-guide.md) — usage, limits and planned commercial tiers.

**A small NumPy-backed autodiff and neural-network learning framework.**  
**Version:** 1.0.0-rc.1 · **Status:** Release candidate, not a production ML framework.

NeuralCore progresses from scalar reverse-mode automatic differentiation to a small vectorized tensor layer and a reproducible neural-network training example.

## Capabilities

- Scalar reverse-mode autodiff with iterative graph traversal.
- NumPy-backed tensors with broadcasting-aware arithmetic, matrix multiplication, reductions, tanh and ReLU.
- Dense layers and multi-layer perceptrons.
- Stable softmax cross-entropy and an Adam optimizer.
- Bounded JSON weight snapshots with shape validation and atomic replacement.
- Seeded XOR classification demo and numerical-gradient regression tests.

## Quick start

Requires Python 3.11+.

\`\`\`bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m neuralcore.tensor_demo
\`\`\`

## Architecture and limits

This is an educational framework, not a replacement for PyTorch, JAX or TensorFlow. It has no GPU backend, convolution layers, general tensor broadcasting reductions, batched matrix multiplication, mixed precision, distributed training or production model-serving layer. The XOR example is a tiny correctness demonstration, not evidence of generalization. Weight files do not contain optimizer state and must be loaded only from trusted local sources.

See [v0.9 implementation notes](docs/v0.9.md) and the [v1.0 release gate](docs/v1.0-release-checklist.md).

## License

MIT; see [LICENSE](LICENSE).
