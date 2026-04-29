"""Basic ESN on NARMA10 task using the PyTorch-native modules.

Parameters from 004-complete-pytorch-refactor.md:
N=1000, sr=0.95, a=0.9, p=0.1, ei=0.5, W_in_bound=0.05, W_in_bias=0.1,
t_train=2000, seed=1234
"""

import sys
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import Context, LinearInput, ESNReservoir, LinearReadout, ESN
from weights import weight_initializer, spectral_radius
from tasks import narma_func, calc_nrmse

### Configuration ###
seed = 1234
ctx = Context(seed=seed, dtype=torch.float64, device="cpu")

# Reservoir parameters
N = 1000
sr = 0.95
a = 0.9
p = 0.1
ei = 0.5

# Input parameters
data_dims = 1
W_in_bound = 0.05
W_in_bias = 0.1

# Output parameters
output_dims = 1

### Build ESN ###

# Generate reservoir weight matrix
W_rec = weight_initializer(N, p, ei, ctx=ctx)
W_rec = spectral_radius(W_rec, sr)

# Build layers
input_layer = LinearInput(data_dims, N, ctx, bound=[-W_in_bound, W_in_bound], bias=W_in_bias)
reservoir = ESNReservoir(N, ctx, W=W_rec, a=a, f=torch.tanh)
readout = LinearReadout(N, output_dims, ctx)

# Set initial reservoir state
x_init = torch.empty(N, dtype=ctx.dtype, device=ctx.device).uniform_(-1, 1, generator=ctx.generator)
reservoir.reset_state(x_init)

# Composite ESN
esn = ESN(input_layer, reservoir, readout)

### NARMA10 task ###
t_washout = 100
t_train = 2000
t_eval = 1000
t_total = t_washout + t_train + t_eval

# Generate data using numpy (narma_func uses numpy)
rng_np = np.random.default_rng(seed)
us_np = rng_np.uniform(-1, 1, (t_total, 1))
ys_np = narma_func(us_np, np.zeros((10, 1)), rnd=rng_np)

# Convert to tensors
us = torch.from_numpy(us_np).to(dtype=ctx.dtype, device=ctx.device)
ys = torch.from_numpy(ys_np).to(dtype=ctx.dtype, device=ctx.device)

### Run reservoir and collect states ###
print("Collecting reservoir states...")
xs = esn.collect_states(us)

### Train and evaluate ###
print("Training readout layer...")
x_train = xs[t_washout:t_washout + t_train]
y_train = ys[t_washout:t_washout + t_train]
x_eval = xs[-t_eval:]
y_eval = ys[-t_eval:]

esn.train_readout(x_train, y_train)
y_out = esn.predict(x_eval)

# Compute NRMSE (convert to numpy for calc_nrmse)
nrmse = calc_nrmse(y_eval.numpy(), y_out.numpy())
print(f"NRMSE: {nrmse[0]:.6f}")

### Plot ###
plot_length = 200
ts_plot = np.arange(t_total)

fig, ax = plt.subplots(3, 1, figsize=(12, 8), gridspec_kw={"hspace": 0.05})
ax[0].plot(ts_plot[-plot_length:], us_np[-plot_length:])
ax[0].set_xticklabels([])
ax[1].plot(ts_plot[-plot_length:], xs[-plot_length:, :10].numpy(), lw=1.0)
ax[1].set_xticklabels([])
ax[2].plot(ts_plot[-plot_length:], y_eval[-plot_length:].numpy(), color="k", ls=":", lw=1.5)
ax[2].plot(ts_plot[-plot_length:], y_out[-plot_length:].numpy(), lw=1.5, color="red")
ax[0].set_title(f"NRMSE={nrmse[0]:.3e}")
ax[0].set_ylabel(r"$u[k]$")
ax[1].set_ylabel(r"$x[k]$")
ax[2].set_ylabel(r"$y[k]$ & $\hat{y}[k]$")
ax[2].set_xlabel("time steps")

print("Plotting results...")
plt.show()
