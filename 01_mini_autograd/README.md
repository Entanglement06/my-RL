# 01 - Scalar Autograd Engine

A minimal scalar-valued automatic differentiation engine in pure Python (`math` and `random` only), modeled after micrograd.

## Overview

`Value` wraps a single float and tracks the computation graph dynamically as operations execute. Calling `.backward()` runs a reverse topological traversal over the graph and applies the chain rule to populate `.grad` on every upstream node.

Supported operations:
- Arithmetic: `+`, `-`, `*`, `/`, `**`
- Activations: `tanh`, `relu`

On top of `Value`, `nn.py` defines `Neuron`, `Layer`, and `MLP`, which are trained on the 2D XOR problem using mean squared error and vanilla gradient descent.

## Files

- `engine.py` / `1.py` — `Value` class and backward pass.
- `nn.py` / `2.py` — `Module`, `Neuron`, `Layer`, `MLP`, and XOR training loop.
- `train.py` — Standalone XOR training script.
- `test_engine.py` — Unit tests including finite-difference numerical gradient checks.
- `solutions/` — Reference implementations (`engine_ref.py`, `nn_ref.py`, `train_ref.py`).

## Usage

```powershell
cd 01_mini_autograd

# Run gradient checks and convergence tests
..\.venv\Scripts\python.exe test_engine.py --ref

# Train the 2-4-1 MLP on XOR
..\.venv\Scripts\python.exe 2.py
```

## Notes

- Gradients must accumulate with `+=` rather than `=` so variables used along multiple paths receive the sum of partial derivatives.
- `zero_grad()` must be called before each backward pass; otherwise gradients accumulate across iterations.
- Removing the hidden `tanh` activation collapses the network to a linear map, causing XOR loss to plateau at `0.25`.
