# NeuroRes-Playground
Hacking together some brain-inspired reservoirs April 2026

## Structure

- `modules.py` — Core ESN components (Context, LinearInput, ESNReservoir, LinearReadout, ESN)
- `weights.py` — Sparse weight generation with Dale's law, spectral radius scaling
- `tasks.py` — Task generators (NARMA10) and metrics (NRMSE)
- `scripts/basic-esn-narma.py` — NARMA10 ESN experiment script
- `tests/` — Baseline regression tests (single and batched)
- `docs/adr/` — Architecture decision records

## Quick Start

```bash
# Run the NARMA10 experiment
python scripts/basic-esn-narma.py

# Verify modules match reference output
python tests/test_baseline.py

# Verify batched processing matches reference
python tests/test_batch_baseline.py
```

## Usage

```python
from modules import Context, LinearInput, ESNReservoir, LinearReadout, ESN
from weights import weight_initializer, spectral_radius
from tasks import narma_func, calc_nrmse

# Shared RNG/dtype/device config
ctx = Context(seed=1234, dtype=torch.float64, device="cpu")

# Build reservoir weight matrix
W = weight_initializer(N=1000, p=0.1, ei=0.5, ctx=ctx)
W = spectral_radius(W, 0.95)

# Assemble ESN
input_layer = LinearInput(1, 1000, ctx, bound=[-0.05, 0.05], bias=0.1)
reservoir = ESNReservoir(1000, ctx, W=W, a=0.9, f=torch.tanh)
readout = LinearReadout(1000, 1, ctx)
esn = ESN(input_layer, reservoir, readout)
```
