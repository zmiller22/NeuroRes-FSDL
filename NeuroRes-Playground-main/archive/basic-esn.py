"""Echo State Network (ESN) implementation for reservoir computing.

This module provides a minimal, NumPy-based implementation of Echo State
Networks following the reservoir computing paradigm. Key components:

- **weight_initializer**: Generates sparse, Dale's-law-compliant reservoir
  weight matrices where each neuron's outgoing connections share a single
  sign (excitatory or inhibitory).
- **spectral_radius**: Rescales a weight matrix to a target spectral radius,
  controlling the edge-of-chaos dynamics of the reservoir.
- **Module**: Base class supplying a shared RNG and dtype to all layers.
- **Linear**: Dense input projection layer (input -> reservoir).
- **ESN**: Leaky-integrator echo state network supporting batched simulation.

Weight matrix convention
------------------------
``W[i, j]`` is the connection weight **from** neuron *i* **to** neuron *j*.
Rows correspond to outgoing connections. The reservoir update therefore uses
``x @ W.T`` (equivalently ``W.T @ x`` for column vectors) so that each
neuron sums its incoming weights.

Both ``Linear`` and ``ESN`` precompute a contiguous transpose (``W_T``) to
ensure cache-friendly memory access patterns during matrix multiplication.

References
----------
.. [1] Jaeger, H. (2001). The "echo state" approach to analysing and training
   recurrent neural networks. GMD Report 148.
.. [2] Lukosevicius, M. (2012). A practical guide to applying echo state
   networks. *Neural Networks: Tricks of the Trade*, Springer.
"""

import math
import sys

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, eigs
from scipy.sparse import random as sparse_random
import matplotlib.pyplot as plt

rng = np.random.default_rng(1234) # Set global random seed for reproducibility

def weight_initializer(N, p, ei, distribution=None, rng=rng):
    """Generate a sparse, Dale's-law-compliant reservoir weight matrix.

    Creates an ``(N, N)`` weight matrix where each neuron is designated as
    either excitatory or inhibitory. Under Dale's law, **all** outgoing
    connections from a given neuron share the same sign: excitatory neurons
    have non-negative rows, inhibitory neurons have non-positive rows.

    The generation proceeds in three steps:

    1. Sample a sparse ``(N, N)`` matrix from *distribution* at density *p*.
    2. Take element-wise absolute values so all entries are non-negative.
    3. Multiply each **row** by +1 (excitatory) or -1 (inhibitory) according
       to a Bernoulli draw with ``P(excitatory) = ei``.

    Parameters
    ----------
    N : int
        Number of reservoir neurons. The returned matrix has shape ``(N, N)``.
    p : float
        Connection density (sparsity), in ``[0, 1]``. Fraction of non-zero
        entries in the weight matrix.
    ei : float
        Probability that a neuron is **excitatory**, in ``[0, 1]``.
        ``1 - ei`` is the probability of being inhibitory.
    distribution : callable or None, optional
        Function with signature ``f(size) -> ndarray`` that generates random
        weight values. Passed as ``data_rvs`` to
        :func:`scipy.sparse.random`. If ``None``, defaults to
        ``rng.uniform(-1, 1, size)``. Note that the absolute value is taken
        before applying Dale's law signs, so the sign of the raw distribution
        is discarded.
    rng : numpy.random.Generator, optional
        NumPy random number generator instance, by default the module-level
        ``rng`` (seeded at 42).

    Returns
    -------
    W : numpy.ndarray
        Dense weight matrix, shape ``(N, N)``. ``W[i, j]`` is the connection
        weight from neuron *i* to neuron *j*. Rows of excitatory neurons
        are >= 0; rows of inhibitory neurons are <= 0.

    Notes
    -----
    - The resulting matrix is **not** scaled to a particular spectral radius.
      Use :func:`spectral_radius` afterwards to set the desired dynamics.
    - Because ``abs(W)`` is applied before sign assignment, the underlying
      *distribution* only controls the magnitude of weights, not their sign.
    - If the spectral radius of the raw matrix is very small, rescaling to a
      target radius can produce very large individual weights. Inspect ``W``
      after calling :func:`spectral_radius`.

    See Also
    --------
    spectral_radius : Rescale W to a target spectral radius.
    """
    # TODO might want to use eigs, ArpackNoConvergence, and a try/except loop to rescale large matrices
    # TODO add other distributions, maybe also node-specific distributions
    # TODO allow for specification of known E/I and fill in the rest

    if distribution is None:
        distribution = lambda size: rng.uniform(-1, 1, size)

    W = sparse_random(N, N, density=p, data_rvs=distribution, random_state=rng).toarray()  # (N, N)

    # Apply E/I sign structure with Dale's law
    inhibitory = rng.binomial(1, 1-ei, size=N).astype(bool)  # (N,) True = inhibitory neuron
    ei_signs = np.ones(N)  # (N,) +1 for excitatory
    ei_signs[inhibitory] = -1
    W = np.abs(W) * ei_signs[:,np.newaxis]  # (N, N) broadcast (N,1) signs across columns

    return W

def spectral_radius(W, p):
    """Rescale a weight matrix in-place to a target spectral radius.

    The spectral radius of a matrix is the largest absolute eigenvalue.
    In reservoir computing, it controls the timescale of memory and the
    stability of the reservoir dynamics. A spectral radius near 1.0
    places the network at the "edge of chaos" [1]_.

    Parameters
    ----------
    W : numpy.ndarray
        Square weight matrix, shape ``(N, N)``. **Modified in-place**.
    p : float
        Target spectral radius. Typical values are in ``(0, 1]``.

    Returns
    -------
    W : numpy.ndarray
        The same array (modified in-place), shape ``(N, N)``, now with
        spectral radius equal to *p*.

    Notes
    -----
    - Uses :func:`numpy.linalg.eigvals` (dense, ``O(N^3)``). For very large
      reservoirs (``N > ~5000``), consider :func:`scipy.sparse.linalg.eigs`.
    - If the original spectral radius is very small, the scaling factor can
      be very large, producing extreme weight values.

    References
    ----------
    .. [1] Jaeger, H. (2001). The "echo state" approach to analysing and
       training recurrent neural networks. GMD Report 148, Section 2.3.

    See Also
    --------
    weight_initializer : Generate a sparse, Dale's-law-compliant W.
    """
    max_eig = np.max(np.abs(np.linalg.eigvals(W)))  # scalar: spectral radius of W
    W *= p/max_eig  # scale in-place
    return W  # (N, N)

def show_eigen(mat):
    assert mat.ndim == 2
    assert mat.shape[0] == mat.shape[1]
    ts = np.linspace(0, 2 * np.pi, 100001)
    es = np.linalg.eigvals(mat)
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.scatter(np.real(es), np.imag(es), s=3.0)
    ax.plot(np.cos(ts), np.sin(ts), lw=1.0, ls=":", color="k")
    ax.set_xlabel("real")
    ax.set_ylabel("imag")

class Module(object):
    """Base class for all reservoir computing components.

    Provides a shared random number generator and a consistent dtype
    to all subclasses, ensuring reproducibility and numerical consistency.

    Parameters
    ----------
    rnd : numpy.random.Generator, optional
        NumPy random number generator, by default the module-level ``rng``.
    dtype : numpy.dtype, optional
        Data type for all array allocations, by default ``np.float64``.
    """
    def __init__(self, *_args, seed=None, rnd=rng, dtype=np.float64, **_kwargs):
        self.rnd = rnd
        self.dtype = dtype


class Linear(Module):
    """Dense affine projection layer (input space -> reservoir space).

    Implements the mapping ``out = x @ W_in.T + bias``, where ``W_in`` has
    shape ``(output_dim, input_dim)``. A precomputed contiguous transpose
    ``W_in_T`` of shape ``(input_dim, output_dim)`` is stored for
    cache-friendly right-multiplication.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input signal.
    output_dim : int
        Dimensionality of the output (typically the reservoir size *N*).
    bound : float or None, optional
        Half-range for weight initialization: entries drawn from
        ``U(-bound, bound)``. If ``None``, defaults to
        ``1 / sqrt(input_dim)``.
    bias : float, optional
        Half-range for bias initialization: entries drawn from
        ``U(-bias, bias)``. By default ``0.0`` (zero bias).
    **kwargs : dict
        Forwarded to :class:`Module` (``rnd``, ``dtype``, etc.).

    Attributes
    ----------
    W : numpy.ndarray
        Weight matrix, shape ``(output_dim, input_dim)``.
    W_T : numpy.ndarray
        Contiguous transpose, shape ``(input_dim, output_dim)``.
    bias : numpy.ndarray
        Bias vector, shape ``(output_dim,)``.
    """
    def __init__(self, input_dim: int, output_dim: int, bound: float = None, bias: float = 0.0, **kwargs):
        super(Linear, self).__init__(**kwargs)
        self.input_dim = input_dim
        self.output_dim = output_dim
        if bound is None:
            bound = math.sqrt(1 / input_dim)
        self.W = self.rnd.uniform(-bound, bound, (output_dim, input_dim)).astype(self.dtype)  # (output_dim, input_dim)
        self.W_T = np.ascontiguousarray(self.W.swapaxes(-1,-2))  # (input_dim, output_dim)
        self.bias = self.rnd.uniform(-bias, bias, (output_dim,)).astype(self.dtype)  # (output_dim,)

    def __call__(self, x: np.ndarray):
        """Apply the affine transformation to input *x*.

        Parameters
        ----------
        x : numpy.ndarray
            Input array, shape ``(..., input_dim)``.

        Returns
        -------
        out : numpy.ndarray
            Projected output, shape ``(..., output_dim)``.
        """
        x = np.asarray(x)
        out = x @ self.W_T + self.bias  # (..., input_dim) @ (input_dim, output_dim) -> (..., output_dim)
        return out


class ESN(Module):
    """Leaky-integrator Echo State Network (ESN).

    Implements the standard ESN state update equation:

    .. math::

        x_{t+1} = (1 - a) x_t + a f(x_t W^T + v_t)

    where *x* is the reservoir state, *W* is the ``(N, N)`` weight matrix,
    *f* is the activation function, *a* is the leak rate, and *v* is an
    optional external input.

    Supports **batched simulation**: if *x* has shape ``(batch, N)``,
    multiple independent trajectories are advanced in parallel.

    Parameters
    ----------
    W : numpy.ndarray
        Reservoir weight matrix, shape ``(N, N)``. ``W[i, j]`` is the
        connection weight from neuron *i* to neuron *j*.
    N : int
        Number of reservoir neurons.
    sr : float or None, optional
        Spectral radius (bookkeeping only, not applied here).
    f : callable, optional
        Element-wise activation function, by default ``np.tanh``.
    a : float, optional
        Leak rate in ``(0, 1]``. When ``a = 1``, no leaky integration.
    p : float or None, optional
        Connection density (bookkeeping only).
    init_state : numpy.ndarray or None, optional
        Initial reservoir state, shape ``(N,)`` or ``(batch, N)``.
        If ``None``, initialized to zeros.
    gen_W : bool, optional
        Reserved for future in-class weight generation.
    **kwargs : dict
        Forwarded to :class:`Module`.

    Attributes
    ----------
    W : numpy.ndarray
        Reservoir weight matrix, shape ``(N, N)``.
    W_T : numpy.ndarray
        Contiguous transpose, shape ``(N, N)``.
    x_init : numpy.ndarray
        Saved initial state.
    x : numpy.ndarray
        Current mutable reservoir state.
    """
    def __init__(
        self,
        W: np.ndarray | None,
        N: int = 3000,
        sr: float | None = None,
        f = np.tanh,
        a: float = 1.0,
        p: float | None = None,
        init_state: np.ndarray | None = None,
        gen_W: bool = False,
        **kwargs,
    ):
        super(ESN, self).__init__(**kwargs)

        self.W = W  # (N, N)
        self.W_T = np.ascontiguousarray(W.swapaxes(-1,-2))  # (N, N) contiguous transpose
        self.N = N
        self.sr = sr
        self.f = f
        self.a = a
        self.p = p
        self.gen_W = gen_W

        # Initialize State
        if init_state is None:
            self.x_init = np.zeros(N, dtype=self.dtype)  # (N,)
        else:
            self.x_init = np.array(init_state, dtype=self.dtype)  # (N,) or (batch, N)
        self.x = np.copy(self.x_init)

    def __call__(self, x: np.ndarray, v: np.ndarray | None = None):
        """Compute one ESN time-step (stateless).

        Parameters
        ----------
        x : numpy.ndarray
            Current reservoir state, shape ``(N,)`` or ``(batch, N)``.
        v : numpy.ndarray or None, optional
            External input, shape ``(N,)`` or ``(batch, N)``.

        Returns
        -------
        x_next : numpy.ndarray
            Updated reservoir state, same shape as *x*.
        """
        x_next = x @ self.W_T  # (..., N) @ (N, N) -> (..., N)
        if v is not None:
            x_next += v  # (..., N) add external input
        x_next = self.f(x_next)  # (..., N) element-wise activation
        x_next = (1 - self.a) * x + self.a * x_next  # (..., N) leaky integration
        return x_next

    def step(self, v: np.ndarray | None = None):
        """Advance one time-step, updating internal state ``self.x``.

        Parameters
        ----------
        v : numpy.ndarray or None, optional
            External input. See :meth:`__call__`.

        Returns
        -------
        x : numpy.ndarray
            Updated state (also stored in ``self.x``).
        """
        self.x = self(self.x, v)
        return self.x
    

class LRReadout(Linear):
    """Linear readout layer for ESN output projection.

    Inherits from :class:`Linear` and can be used to project reservoir states
    to a target output space. The weight matrix and bias are initialized
    similarly to :class:`Linear`.
    """
    def train(self, x: np.ndarray, y: np.ndarray):
        assert (x.ndim == 2) and (x.shape[-1] == self.input_dim)
        assert (y.ndim == 2) and (y.shape[-1] == self.output_dim)

        x_biased = np.ones((x.shape[0], x.shape[1] + 1), dtype=self.dtype) 
        x_biased[:, 1:] = x

        sol, _residuals, _rank, _s = np.linalg.lstsq(x_biased, y, rcond=None)
        self.W[:] = sol[1:].T
        self.W_T = np.ascontiguousarray(self.W.swapaxes(-1, -2))
        self.bias[:] = sol[0]

        return self.W, self.bias


#region Training ESN on NARMA10
def narma_func(us, 
               y_init, 
               alpha=0.3,
               beta=0.05,
               gamma=1.5,
               delta=0.1,
               mu=0.25,
               kappa=0.25):
    
    """Generate NARMA10 target sequence from input sequence *us*."""

    assert us.shape[0] > 10 #Input sequence must be longer than 10 time-steps for NARMA10.
    assert y_init.shape[0] == 10
    assert y_init.shape[1:] == us.shape[1:]

    vs = mu * us + kappa
    ys = np.zeros_like(vs)

    ys[:10] = y_init
    for idx in range(10, ys.shape[0]):
        ys[idx] += alpha * ys[idx - 1]
        ys[idx] += beta * ys[idx - 1] * np.sum(ys[idx - 10 : idx], axis=0)
        ys[idx] += gamma * vs[idx - 10] * vs[idx - 1]
        ys[idx] += delta

    return ys

def calc_nrmse(y, yhat):
    mse = y - yhat
    mse = (mse * mse).mean(axis=0)
    var = y.var(axis=0)
    return (mse / var) ** 0.5
    

# Set random seed for reproducibility
rnd = rng

# Set default ESN parameters
N_def: int = 100 # number of nodes
sr_def: float = 0.9 # spectral radius
f_def = np.tanh # activation function
a_def: float = 1 # leak rate
p_def: float = 0.1 #sparsity
ei_def: float = 0.9 # excitatory/inhibitory balance

# Parameter Dict
params = {
    'N': N_def,
    'sr': sr_def,
    'f': f_def,
    'a': a_def,
    'p': p_def,
    'ei': ei_def
}

# Set NARMA10 parameters
t_washout, t_train, t_eval = 100, 20000, 1000
narma_parameters = dict(alpha=0.3, beta=0.05, gamma=1.5, delta=0.1, mu=0.25, kappa=0.25)
t_total = t_washout + t_train + t_eval
ts = np.arange(-t_washout, t_train + t_eval)
us = rnd.uniform(-1, 1, (t_total, 1))
ys = narma_func(us, np.zeros((10, 1)), **narma_parameters)

# Generate reservoir weights and initial states
W_rec = weight_initializer(params['N'], params['p'], params['ei'], rng=rnd)  # (N, N)
W_rec = spectral_radius(W_rec, params['sr'])  # (N, N) scaled to sr=0.9
x_init = rnd.uniform(-1, 1, (params['N'],))

W_in = Linear(1, params['N'], bound=0.1, bias=0, rnd=rnd) 
net = ESN(W=W_rec, N=params['N'], sr=params['sr'], f=params['f'], a=params['a'], p=params['p'], rnd=rnd, init_state=x_init)
W_out = LRReadout(params['N'], 1)

x = x_init
xs = np.zeros((t_total, params['N']))  # (t_total, N)
for idx in range(t_total):
    x = net(x, W_in(us[idx]))  # (N,) update state
    xs[idx] = x

print("Training readout...")
x_train, y_train = xs[t_washout:-t_eval], ys[t_washout:-t_eval]
x_eval, y_eval = xs[-t_eval:], ys[-t_eval:]
W_out.train(x_train, y_train)
y_out = W_out(x_eval)
nrmse = calc_nrmse(y_eval, y_out)

plot_length = 200

fig, ax = plt.subplots(3, 1, figsize=(12, 8), gridspec_kw={"hspace": 0.05})
ax[0].plot(ts[-plot_length:], us[-plot_length:])
ax[0].set_xticklabels([])
ax[1].plot(ts[-plot_length:], xs[-plot_length:, :10], lw=1.0)
ax[1].set_xticklabels([])
ax[2].plot(ts[-plot_length:], y_eval[-plot_length:], color="k", ls=":", lw=1.5)
ax[2].plot(ts[-plot_length:], y_out[-plot_length:], lw=1.5, color="red")
ax[0].set_title("NRMSE={:.3e}".format(nrmse[0]))
ax[0].set_ylabel(r"$u[k]$")
ax[1].set_ylabel(r"$x[k]$")
ax[2].set_ylabel(r"$y[k]$ & $\hat{y}[k]$")
ax[2].set_xlabel("time steps")

print("Plotting results...")
plt.show()
