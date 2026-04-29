import itertools
import sys
import os
import time
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt

# Add project root to path so we can import the modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import Context, LinearInput, ESNReservoir, LinearReadout, ESN
from weights import weight_initializer, spectral_radius
from tasks import narma_func, calc_nrmse


def run_narma_experiment(
    N=100, sr=0.9, a=1.0, p=0.1, ei=0.5,
    W_in_bound=0.1, W_in_bias=0.0,
    t_train=2000, seed=1234,
    t_washout=100, t_eval=1000,
):
    """Build an ESN, run NARMA10, return NRMSE (scalar)."""
    ctx = Context(seed=seed, dtype=torch.float64, device="cpu")
    t_total = t_washout + t_train + t_eval

    # Build reservoir
    W_rec = weight_initializer(N, p, ei, ctx=ctx)
    W_rec = spectral_radius(W_rec, sr)

    input_layer = LinearInput(1, N, ctx, bound=[-W_in_bound, W_in_bound], bias=W_in_bias)
    reservoir = ESNReservoir(N, ctx, W=W_rec, a=a, f=torch.tanh)
    readout = LinearReadout(N, 1, ctx)

    x_init = torch.empty(N, dtype=ctx.dtype, device=ctx.device).uniform_(
        -1, 1, generator=ctx.generator
    )
    reservoir.reset_state(x_init)

    esn = ESN(input_layer, reservoir, readout)

    # Generate NARMA10 data (numpy-based)
    rng_np = np.random.default_rng(seed)
    us_np = rng_np.uniform(-1, 1, (t_total, 1))
    ys_np = narma_func(us_np, np.zeros((10, 1)), rnd=rng_np)

    us = torch.from_numpy(us_np).to(dtype=ctx.dtype, device=ctx.device)
    ys = torch.from_numpy(ys_np).to(dtype=ctx.dtype, device=ctx.device)

    # Run reservoir and collect states
    xs = esn.collect_states(us)

    # Train and evaluate readout
    x_train = xs[t_washout:t_washout + t_train]
    y_train = ys[t_washout:t_washout + t_train]
    x_eval = xs[-t_eval:]
    y_eval = ys[-t_eval:]

    esn.train_readout(x_train, y_train)
    y_out = esn.predict(x_eval)

    nrmse = calc_nrmse(y_eval.numpy(), y_out.numpy())[0]

    if np.isnan(nrmse) or np.isinf(nrmse):
        return float("inf")
    return float(nrmse)


# ============================================================
# EXPERIMENT CONFIG — define parameter ranges and press go
# ============================================================
# Each key maps to a list of values to sweep.
# Single-element lists hold that parameter fixed.
# seed can also be swept to measure variance: "seed": [42, 123, 456]

param_grid = {
    "N":           [100, 500, 1000],
    "sr":          [0.8, 0.9, 0.95],
    "a":           [1.0, 0.9, 1.1],
    "p":           [0.1, 0.15, 0.2],
    "ei":          [0.5, 0.9],
    "W_in_bound":  [0.05, 0.1, 0.15, 0.2],
    "W_in_bias":   [0.0, 0.05, 0.1],
    "t_train":     [2000],
    "seed":        [1234],
}


# ============================================================
# GRID SEARCH RUNNER — no need to edit below
# ============================================================

def run_grid(param_grid):
    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    swept_keys = [k for k in keys if len(param_grid[k]) > 1]

    print(f"Running {len(combos)} experiments "
          f"(sweeping {', '.join(swept_keys) or 'nothing'})")
    print("-" * 72)

    results = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        label = ", ".join(f"{k}={params[k]}" for k in swept_keys)

        t0 = time.time()
        nrmse = run_narma_experiment(**params)
        elapsed = time.time() - t0

        results.append({**params, "nrmse": nrmse})
        print(f"  [{i+1:>{len(str(len(combos)))}}/{len(combos)}] "
              f"{label:40s}  NRMSE={nrmse:.4f}  ({elapsed:.1f}s)")

    return results


def print_results(results, param_grid):
    swept_keys = [k for k in param_grid if len(param_grid[k]) > 1]
    sorted_res = sorted(results, key=lambda r: r["nrmse"])

    cols = swept_keys + ["NRMSE"]
    widths = [max(len(c), 12) for c in cols]

    print("\n" + "=" * 72)
    print("RESULTS (sorted by NRMSE)")
    print("=" * 72)
    print("  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for r in sorted_res:
        vals = [f"{r[k]:g}" for k in swept_keys] + [f"{r['nrmse']:.6f}"]
        print("  ".join(v.rjust(w) for v, w in zip(vals, widths)))


def plot_heatmap(results, param_grid):
    swept = {k: v for k, v in param_grid.items() if len(v) > 1}
    if len(swept) != 2:
        return

    (k0, v0), (k1, v1) = list(swept.items())
    grid = np.full((len(v0), len(v1)), np.nan)
    for r in results:
        i, j = v0.index(r[k0]), v1.index(r[k1])
        grid[i, j] = r["nrmse"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, aspect="auto", origin="lower")
    ax.set_xticks(range(len(v1)), [str(v) for v in v1])
    ax.set_yticks(range(len(v0)), [str(v) for v in v0])
    ax.set_xlabel(k1)
    ax.set_ylabel(k0)
    ax.set_title("NARMA10 NRMSE Grid Search")
    fig.colorbar(im, ax=ax, label="NRMSE")
    for i in range(len(v0)):
        for j in range(len(v1)):
            ax.text(j, i, f"{grid[i, j]:.3f}",
                    ha="center", va="center", color="w", fontweight="bold")
    plt.tight_layout()
    plt.show()


def save_results(results, param_grid, elapsed):
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(proj_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    now = datetime.now()
    filename = f"narma_grid_{now.strftime('%Y%m%d_%H%M%S')}.csv"
    path = os.path.join(log_dir, filename)

    keys = list(param_grid.keys())
    sorted_res = sorted(results, key=lambda r: r["nrmse"])

    with open(path, "w") as f:
        f.write(f"# ESN-NARMA Grid Search Results\n")
        f.write(f"# Date: {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Total experiments: {len(results)}\n")
        f.write(f"# Elapsed: {elapsed:.1f}s\n")
        f.write(f"#\n")
        f.write(f"# Parameter grid:\n")
        for k, v in param_grid.items():
            f.write(f"#   {k}: {v}\n")
        f.write(f"#\n")
        f.write(",".join(keys + ["nrmse"]) + "\n")
        for r in sorted_res:
            vals = [str(r[k]) for k in keys] + [f"{r['nrmse']:.6f}"]
            f.write(",".join(vals) + "\n")

    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    t_start = time.time()
    results = run_grid(param_grid)
    elapsed = time.time() - t_start
    print_results(results, param_grid)
    save_results(results, param_grid, elapsed)
    plot_heatmap(results, param_grid)
