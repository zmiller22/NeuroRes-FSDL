# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research playground for brain-inspired reservoir computing with Echo State Networks (ESNs). Uses connectome-inspired principles including Dale's law, sparse connectivity, and excitatory/inhibitory balance.

## Environment

- Python 3.10.13 via pyenv (`NeuroRes_Toolbox_v1`)
- Dependencies: numpy, torch, matplotlib, einops, jaxtyping, beartype
- No formal package manager or build system — run scripts directly with `python`

## Running

```bash
python scripts/basic-esn-narma.py      # NARMA10 ESN demo
python tests/test_baseline.py          # Verify modules match reference output
python tests/test_batch_baseline.py    # Verify batched processing matches reference
```

## Project Structure

```
modules.py      — Context, LinearInput, ESNReservoir, LinearReadout, ESN
weights.py      — weight_initializer, spectral_radius, show_eigen
tasks.py        — narma_func, calc_nrmse
scripts/
  basic-esn-narma.py  — NARMA10 ESN experiment script
tests/
  baseline.json            — reference output values (seed=1234, N=1000)
  test_baseline.py         — verifies modules reproduce reference output
  test_batch_baseline.py   — verifies batched processing matches reference
docs/
  adr/                — architecture decision records
```

## Architecture

All modules are PyTorch `nn.Module` subclasses. A shared `Context` dataclass provides deterministic RNG, dtype, and device.

**Context** (`modules.py`): Dataclass holding `seed`, `dtype`, `device`, and a `torch.Generator`. All modules built from the same Context share a single RNG stream.

**Modules** (`modules.py`):
- `LinearInput(nn.Module)`: Input projection layer (W_in), maps external input into reservoir space. Bound specified as `[low, high]`.
- `ESNReservoir(nn.Module)`: Reservoir dynamics — holds W_res, applies leaky-integration update. Can accept a pre-built W or generate one internally. `forward()` is pure (takes and returns state); `step()` is stateful (mutates internal `self.x`). Use `forward()` for batched processing since `step()` only holds a single state buffer.
- `LinearReadout(nn.Module)`: Output projection trained via `torch.linalg.lstsq`. Method is `train_readout()` (not `train()`, to avoid shadowing `nn.Module.train`).
- `ESN(nn.Module)`: Composite class combining input, reservoir, and readout. `collect_states()` runs the full input sequence and returns reservoir states.

**Standalone functions** (`weights.py`, not class methods, by design — see ADR-002):
- `weight_initializer()`: Generates sparse W_res with Dale's law E/I structure using pure PyTorch RNG via Context.
- `spectral_radius()`: Scales W_res to desired spectral radius.

**Task functions** (`tasks.py`):
- `narma_func()`: Generates NARMA10 target sequences (numpy-based).
- `calc_nrmse()`: Normalized RMSE evaluation metric (numpy-based).

## Key Conventions

### Matrix convention (ADR-001)
- **W[i, j] = connection FROM neuron i TO neuron j** (rows = outgoing)
- The ESN update uses `x @ W.T` to compute total input to each neuron
- Dale's law is applied per-row via `einsum(W.abs(), ei_signs, "N M, N -> N M")`

### Type checking
- `jaxtyping` + `beartype` used for runtime tensor shape/type validation on forward methods
- Shape annotations: `Float[Tensor, "... N"]` for batched reservoir states, etc.

### Design decisions
- W_res generation is deliberately separate from the ESN class (ADR-002) — separation of concerns
- `Context` ensures all components share the same deterministic RNG stream, dtype, and device
- Weight matrices are stored as `nn.Parameter(requires_grad=False)` — no autograd, but compatible with `nn.Module` state_dict
