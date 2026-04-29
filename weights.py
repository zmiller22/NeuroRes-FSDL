"""Reservoir weight matrix generation and spectral scaling.

Standalone functions (not class methods) for generating sparse,
Dale's-law-compliant weight matrices and rescaling them to a target
spectral radius. Kept separate from the ESN class by design (ADR-002).
"""

import numpy as np
import torch
from torch import Tensor
import matplotlib.pyplot as plt

from einops import einsum
from jaxtyping import Float, jaxtyped
from beartype import beartype as typechecker


@jaxtyped(typechecker=typechecker)
def weight_initializer(
        N: int,
        p: float,
        ei: float,
        ctx=None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> Float[Tensor, "N N"]:
    """Generate a sparse, Dale's-law-compliant reservoir weight matrix.

    Creates an ``(N, N)`` weight matrix where each neuron is designated as
    either excitatory or inhibitory. Under Dale's law, **all** outgoing
    connections from a given neuron share the same sign.

    Uses pure PyTorch RNG via a ``Context`` object for full reproducibility.

    Parameters
    ----------
    N : int
        Number of reservoir neurons.
    p : float
        Connection density in [0, 1].
    ei : float
        Probability that a neuron is excitatory, in [0, 1].
    ctx : Context or None
        Shared RNG/dtype/device. If provided, overrides device/dtype args.
    device : torch.device or str
        Fallback device if ctx is None.
    dtype : torch.dtype
        Fallback dtype if ctx is None.

    Returns
    -------
    W : Tensor, shape (N, N)
        Weight matrix. Rows of excitatory neurons >= 0; inhibitory <= 0.
    """
    if ctx is not None:
        device = ctx.device
        dtype = ctx.dtype
        gen = ctx.generator
    
    #TODO this should probably throw and error
    else:
        gen = None

    # Sparse mask: each entry is non-zero with probability p
    mask = torch.rand(N, N, device=device, generator=gen) < p  # (N, N) bool

    # Random values from U(0, 1) for magnitudes
    values = torch.rand(N, N, dtype=dtype, device=device, generator=gen)  # (N, N)

    W = values * mask  # (N, N) sparse random magnitudes

    # Dale's law: assign E/I sign per neuron (per row)
    ei_draw = torch.rand(N, device=device, generator=gen)  # (N,)
    ei_signs = torch.where(ei_draw < ei,
                           torch.ones(N, dtype=dtype, device=device),
                           -torch.ones(N, dtype=dtype, device=device))  # (N,) +1 excitatory, -1 inhibitory

    W = einsum(W, ei_signs, "N M, N -> N M")  # (N, N) broadcast signs across columns

    assert ((W >= 0).all(dim=1) | (W <= 0).all(dim=1)).all(), \
        "Rows of W must be all non-negative or all non-positive to follow Dale's Law."

    return W


@jaxtyped(typechecker=typechecker)
def spectral_radius(
        W: Tensor,
        p: float,
    ) -> Float[Tensor, "N N"]:
    """Rescale a weight matrix to a target spectral radius.

    Parameters
    ----------
    W : Tensor, shape (N, N)
        Square weight matrix.
    p : float
        Target spectral radius.

    Returns
    -------
    W : Tensor, shape (N, N)
        Rescaled weight matrix with spectral radius equal to p.
    """
    max_eig = torch.linalg.eigvals(W).abs().max() # Get max eigen value
    W = W * (p / max_eig) # (N, N) Scale W to set spectral radius to p, 
    return W


@jaxtyped(typechecker=typechecker)
def show_eigen(mat: Tensor) -> None:
    """Plot eigenvalues of a square matrix on the complex plane."""
    assert mat.dim() == 2
    assert mat.shape[0] == mat.shape[1]

    ts = torch.linspace(0, 2 * np.pi, 100001)
    es = torch.linalg.eigvals(mat)
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.scatter(torch.real(es).numpy(), torch.imag(es).numpy(), s=3.0)
    ax.plot(np.cos(ts.numpy()), np.sin(ts.numpy()), lw=1.0, ls=":", color="k")
    ax.set_xlabel("real")
    ax.set_ylabel("imag")
