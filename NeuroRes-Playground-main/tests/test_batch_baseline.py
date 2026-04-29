"""Verify that batched ESN processing reproduces the same reference output.

Demonstrates how PyTorch's broadcasting lets us run multiple input sequences
through the reservoir in parallel. Uses the pure (non-stateful) `forward`
method instead of `step`, since `step` stores state in a single buffer that
doesn't support batch dimensions.

The key idea: every operation in the ESN — matrix multiply, addition,
activation, leaky integration — broadcasts over leading dimensions
automatically. So (B, N) flows through the same code that handles (N,).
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

# Configuration — identical to test_baseline.py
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

# Build ESN — same as test_baseline.py
W_rec = weight_initializer(N, p, ei, ctx=ctx)
W_rec = spectral_radius(W_rec, sr)

input_layer = LinearInput(1, N, ctx, bound=[-W_in_bound, W_in_bound], bias=W_in_bias)
reservoir = ESNReservoir(N, ctx, W=W_rec, a=a, f=torch.tanh)
readout = LinearReadout(N, output_dims, ctx)

x_init = torch.empty(N, dtype=ctx.dtype, device=ctx.device).uniform_(
    -1, 1, generator=ctx.generator
)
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

# --- Batched processing ---
# We create a batch of B=3 sequences. Sequence 0 is the original input;
# sequences 1 and 2 are random, just to exercise the batch dimension.

B = 3

# us is (T, 1). We want (T, B, 1) — a batch of B input sequences over T timesteps.
# Sequence 0 is the real input; the others are noise.
rng_batch = np.random.default_rng(9999)
us_extra = torch.from_numpy(
    rng_batch.uniform(-1, 1, (t_total, B - 1, 1))
).to(dtype=ctx.dtype, device=ctx.device)

# us[:, None, :] reshapes (T, 1) -> (T, 1, 1), adding a batch dim in the middle.
# Then we cat with (T, 2, 1) to get (T, 3, 1).
us_batch = torch.cat([us[:, None, :], us_extra], dim=1)  # (T, B, 1)

# Initial state: same x_init for all batch elements.
# x_init is (N,). We expand to (B, N) — one state vector per sequence.
x_batch = x_init.unsqueeze(0).expand(B, -1).clone()  # (B, N)

# Collect states using the pure forward method (not step, which is stateful).
# We loop over timesteps manually, just like collect_states does internally,
# but now each timestep processes all B sequences at once.
T = us_batch.shape[0]
xs_batch = torch.zeros(T, B, N, dtype=ctx.dtype, device=ctx.device)  # (T, B, N)

with torch.no_grad():
    for t in range(T):
        # us_batch[t] is (B, 1) — B input scalars for this timestep
        # input_layer.forward does: x @ W.T + bias
        #   (B, 1) @ (1, N).T = (B, 1) @ (N, 1).T  ... wait, let's trace it:
        #   W is (N, 1), so W.T is (1, N)
        #   (B, 1) @ (1, N) -> (B, N)  ← each sequence gets its own N-dim projection
        #   + bias (N,) broadcasts to (B, N)
        v = input_layer(us_batch[t])  # (B, 1) -> (B, N)

        # reservoir.forward does: x @ W.T + v, then tanh, then leaky integration
        #   x_batch is (B, N), W.T is (N, N)
        #   (B, N) @ (N, N) -> (B, N)  ← matmul broadcasts over the batch dim
        #   + v (B, N) is elementwise
        #   tanh and leaky integration are all elementwise -> (B, N)
        x_batch = reservoir.forward(x_batch, v)  # (B, N) -> (B, N)

        xs_batch[t] = x_batch  # store all B states for timestep t

# Extract sequence 0 from the batch — this should match the unbatched baseline.
# xs_batch is (T, B, N). Slicing [:, 0, :] gives (T, N).
xs = xs_batch[:, 0, :]  # (T, N)

# Train and evaluate on sequence 0 only (same as test_baseline.py)
x_train = xs[t_washout:t_washout + t_train]
y_train = ys[t_washout:t_washout + t_train]
x_eval = xs[-t_eval:]
y_eval = ys[-t_eval:]

esn.train_readout(x_train, y_train)
y_out = esn.predict(x_eval)

nrmse = calc_nrmse(y_eval.numpy(), y_out.numpy())

# Compare against reference — should match exactly since sequence 0
# received identical inputs and the batch dimension doesn't affect
# the computation for independent sequences.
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
    print("\nAll checks passed — batched processing matches unbatched baseline.")
else:
    print("\nSome checks FAILED.")
    sys.exit(1)