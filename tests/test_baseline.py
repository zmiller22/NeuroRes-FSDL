"""Verify that the PyTorch ESN modules reproduce reference NARMA10 output.

Runs the full pipeline using modules.py, weights.py, and tasks.py,
then compares against reference values in baseline.json.
"""

import json
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import Context, LinearInput, ESNReservoir, LinearReadout, ESN
from weights import weight_initializer, spectral_radius
from tasks import narma_func, calc_nrmse

# Load reference values
with open(os.path.join(os.path.dirname(__file__), "baseline.json")) as f:
    ref = json.load(f)
tol = ref["tolerance"]

# Configuration — must match scripts/basic-esn-narma.py exactly
seed = 1234
ctx = Context(seed=seed, dtype=torch.float64, device="cpu")

N = 1000
sr = 0.95
a = 0.9
p = 0.1
ei = 0.5
W_in_bound = 0.05
W_in_bias = 0.1
output_dims = 1

# Build ESN
W_rec = weight_initializer(N, p, ei, ctx=ctx)
W_rec = spectral_radius(W_rec, sr)

input_layer = LinearInput(1, N, ctx, bound=[-W_in_bound, W_in_bound], bias=W_in_bias)
reservoir = ESNReservoir(N, ctx, W=W_rec, a=a, f=torch.tanh)
readout = LinearReadout(N, output_dims, ctx)

x_init = torch.empty(N, dtype=ctx.dtype, device=ctx.device).uniform_(-1, 1, generator=ctx.generator)
reservoir.reset_state(x_init)

esn = ESN(input_layer, reservoir, readout)

# NARMA10 data
t_washout = 100
t_train = 2000
t_eval = 1000
t_total = t_washout + t_train + t_eval

rng_np = np.random.default_rng(seed)
us_np = rng_np.uniform(-1, 1, (t_total, 1))
ys_np = narma_func(us_np, np.zeros((10, 1)), rnd=rng_np)

us = torch.from_numpy(us_np).to(dtype=ctx.dtype, device=ctx.device)
ys = torch.from_numpy(ys_np).to(dtype=ctx.dtype, device=ctx.device)

# Collect states, train, evaluate
xs = esn.collect_states(us)

x_train = xs[t_washout:t_washout + t_train]
y_train = ys[t_washout:t_washout + t_train]
x_eval = xs[-t_eval:]
y_eval = ys[-t_eval:]

esn.train_readout(x_train, y_train)
y_out = esn.predict(x_eval)

nrmse = calc_nrmse(y_eval.numpy(), y_out.numpy())

# Compare against reference
results = {
    "nrmse": nrmse[0],
    "y_out_mean": y_out.mean().item(),
    "y_out_std": y_out.std().item(),
    "xs_final_norm": torch.linalg.norm(xs[-1]).item(),
}

passed = True
for key, val in results.items():
    ref_val = ref[key]
    err = abs(val - ref_val)
    status = "PASS" if err < tol else "FAIL"
    if status == "FAIL":
        passed = False
    print(f"  {status}  {key}: {val:.10f} (ref={ref_val:.10f}, err={err:.2e})")

if passed:
    print("\nAll checks passed.")
else:
    print("\nSome checks FAILED.")
    sys.exit(1)
