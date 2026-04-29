"""Core reservoir computing components built on PyTorch.

Provides ``Context`` for shared RNG/dtype/device, and ``nn.Module`` subclasses:
``LinearInput``, ``ESNReservoir``, ``LinearReadout``, and ``ESN``.

Weight matrix convention
------------------------
``W[i, j]`` is the connection weight **from** neuron *i* **to** neuron *j*.
Rows correspond to outgoing connections. The reservoir update therefore uses
``x @ W.T`` so that each neuron sums its incoming weights.
"""

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor
from jaxtyping import Float, jaxtyped
from beartype import beartype as typechecker


@dataclass
class Context:
    """Shared configuration for reproducible reservoir construction.

    All modules built from the same Context share a deterministic RNG stream,
    dtype, and device placement.
    """

    seed: int = 1234
    dtype: torch.dtype = torch.float64
    device: torch.device | str = "cpu"
    generator: torch.Generator = field(init=False)

    def __post_init__(self):
        self.device = (
            torch.device(self.device) if isinstance(self.device, str) else self.device
        )
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)


class LinearInput(nn.Module):
    """Fully-connected input projection layer.

    Maps input of shape ``(..., input_dim)`` to ``(..., output_dim)`` via
    ``out = x @ W.T + bias``.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input data.
    output_dim : int
        Dimensionality of the output (typically reservoir size N).
    ctx : Context
        Shared RNG/dtype/device configuration.
    bound : list[float] or None
        Weight init range [low, high]. If None, defaults to [-1/sqrt(input_dim), 1/sqrt(input_dim)].
    bias : float
        Half-range for bias init: entries drawn from U(-bias, bias). 0.0 means zero bias.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        ctx: Context,
        bound: list[float] | None = None,
        bias: float = 0.0,
    ):
        super().__init__()
        self.input_dim = input_dim  # Usually data dimensions
        self.output_dim = output_dim  # Number of reservoir nodes to be projected into

        # Default value for no bound
        if bound is None:
            b = (1 / input_dim) ** 0.5
            bound = [-b, b]

        W = torch.empty(
            output_dim,  # (output_dim, input_dim) input weight matrix (input_dim is data)
            input_dim,
            dtype=ctx.dtype,
            device=ctx.device,
        )
        W.uniform_(
            bound[0], bound[1], generator=ctx.generator
        )  # Initialize uniform weights in bound
        self.W = nn.Parameter(
            W, requires_grad=False
        )  # Register as non-trainable parameter

        b = torch.zeros(
            output_dim, dtype=ctx.dtype, device=ctx.device
        )  # (output_dim,) bias vector
        if bias != 0.0:
            b.uniform_(-bias, bias, generator=ctx.generator)
        self.bias = nn.Parameter(
            b, requires_grad=False
        )  # Register as non-trainable parameter

    @jaxtyped(typechecker=typechecker)
    def forward(
        self, x: Float[Tensor, "... input_dim"]
    ) -> Float[Tensor, "... output_dim"]:
        return x @ self.W.T + self.bias


class ESNReservoir(nn.Module):
    """Leaky-integrator Echo State Network reservoir.

    Implements the state update:
        x_{t+1} = (1 - a) * x_t + a * f(x_t @ W.T + v_t)

    Parameters
    ----------
    N : int
        Number of reservoir neurons.
    ctx : Context
        Shared RNG/dtype/device configuration.
    W : Tensor or None
        Reservoir weight matrix (N, N). If None, one is generated from the given parameters.
    sr : float
        Target spectral radius (only used when generating W).
    a : float
        Leak rate in (0, 1].
    p : float
        Connection density (only used when generating W).
    ei : float
        Excitatory probability (only used when generating W).
    f : callable
        Activation function, default torch.tanh.
    """

    def __init__(
        self,
        N: int,
        ctx: Context,
        W: Tensor | None = None,
        sr: float = 0.9,
        a: float = 1.0,
        p: float = 0.1,
        ei: float = 0.5,
        f: callable = torch.tanh,
        x_init: Tensor | None = None,
    ):

        super().__init__()

        self.N = N  # Number of reservoir neurons
        self.a = a  # Leak rate
        self.f = f  # Activation function

        # Use provided weight matrix, otherwise generate one (N, N)
        if W is not None:
            assert W.shape == (N, N), f"Provided W must have shape ({N}, {N})"
            self.W = nn.Parameter(
                W.to(dtype=ctx.dtype, device=ctx.device), requires_grad=False
            )
        else:
            from weights import weight_initializer, spectral_radius

            W_gen = weight_initializer(N, p, ei, ctx=ctx)
            W_gen = spectral_radius(W_gen, sr)
            self.W = nn.Parameter(W_gen, requires_grad=False)

        # Use provided initial state, otherwise initialize zeros (N,)
        if x_init is not None:
            assert x_init.shape == (N,), f"x_init must have shape ({N},)"
            self.register_buffer("x_init", x_init)
        else:
            x_init = torch.zeros(N, dtype=ctx.dtype, device=ctx.device)
            self.register_buffer("x_init", x_init)

        # Set current state as cloned initial state (N,)
        self.register_buffer("x", x_init.clone())

    # Reset to current state to initial state (N,)
    @jaxtyped(typechecker=typechecker)
    def reset_state(
        self,
        x_init: Float[Tensor, "N"] | None = None,
    ) -> None:

        if x_init is not None:
            self.x_init.copy_(x_init)
        self.x.copy_(self.x_init)

    # Non-stateful forward pass for one time step (N,)
    @jaxtyped(typechecker=typechecker)
    def forward(
        self,
        x: Float[Tensor, "... N"],
        v: Float[Tensor, "... N"] | None = None,
    ) -> Float[Tensor, "... N"]:

        x_next = x @ self.W.T  # Apply weight update (N,) @ (N_out, N_in).T -> (N,)
        if v is not None:
            x_next = x_next + v  # Add input activations (N,)
        x_next = self.f(x_next)  # Apply activation function (N,)
        x_next = (1 - self.a) * x + self.a * x_next  # Apply leaky integration (N,)
        return x_next  # (N,)

    # Stateful forward pass for one time step (N,)
    @jaxtyped(typechecker=typechecker)
    def step(
        self,
        v: Float[Tensor, "... N"] | None = None,
    ) -> Float[Tensor, "... N"]:

        self.x = self.forward(self.x, v)
        return self.x


class LinearReadout(nn.Module):
    """Linear readout trained via least-squares (no regularization).

    Parameters
    ----------
    input_dim : int
        Number of input features (reservoir size).
    output_dim : int
        Number of output dimensions.
    ctx : Context
        Shared RNG/dtype/device configuration.
    """

    def __init__(self, input_dim: int, output_dim: int, ctx: Context):
        super().__init__()
        self.input_dim = input_dim  # Number of reservoir neurons to read from
        self.output_dim = output_dim  # Number of output prediction dimensions

        W = torch.zeros(  # readout weight matrix (output_dim, input_dim)
            output_dim, input_dim, dtype=ctx.dtype, device=ctx.device
        )
        self.W = nn.Parameter(W, requires_grad=False)  # (output_dim, input_dim)
        b = torch.zeros(  # bias vector (output_dim,)
            output_dim, dtype=ctx.dtype, device=ctx.device
        )
        self.bias = nn.Parameter(b, requires_grad=False)  # (output_dim,)

    def train_readout(self, X: Tensor, Y: Tensor):
        """Fit weights via least-squares: solve X_biased @ sol = Y.

        Parameters
        ----------
        X : Tensor, shape (T, input_dim)
            Reservoir states collected during training.
        Y : Tensor, shape (T, output_dim)
            Target outputs.
        """

        # Expand X with bias term for efficient least-squares: (T, input_dim) -> (T, 1 + input_dim)
        ones = torch.ones(X.shape[0], 1, dtype=X.dtype, device=X.device)
        X_biased = torch.cat([ones, X], dim=1)  # (T, 1 + input_dim)

        # Solve least-squares problem: (1 + input_dim, output_dim)
        sol = torch.linalg.lstsq(X_biased, Y).solution  # (1 + input_dim, output_dim)

        
        # Update weights and bias from solution without gradient tracking
        self.W.data.copy_(sol[1:].T)  # Weight solutions (output_dim, input_dim)
        self.bias.data.copy_(sol[0])  # Bias solutions (output_dim,)

        # NOTE the traspose on sol[1:].T keeps the convention of W as (output_dim, input_dim)
        # for the forward pass, even though the lstsq solution is (input_dim, output_dim)

    @jaxtyped(typechecker=typechecker)
    def forward(
        self, x: Float[Tensor, "... input_dim"]
    ) -> Float[Tensor, "... output_dim"]:
        return x @ self.W.T + self.bias


class ESN(nn.Module):
    """Complete Echo State Network combining input, reservoir, and readout.

    Parameters
    ----------
    input_layer : LinearInput
        Projects raw input into reservoir space.
    reservoir : ESNReservoir
        Reservoir dynamics.
    readout : LinearReadout
        Output projection trained via least-squares.
    """

    def __init__(
        self, input_layer: LinearInput, reservoir: ESNReservoir, readout: LinearReadout
    ):
        super().__init__()
        self.input_layer = input_layer
        self.reservoir = reservoir
        self.readout = readout

    def forward(self, u: Tensor) -> Tensor:
        """Run one timestep: project input, update reservoir, return state."""
        v = self.input_layer(u)
        x = self.reservoir.step(v)
        return x

    @torch.no_grad()
    def collect_states(self, us: Tensor) -> Tensor:
        """Run input sequence through the network and collect reservoir states.

        Parameters
        ----------
        us : Tensor, shape (T, input_dim)
            Input sequence.

        Returns
        -------
        xs : Tensor, shape (T, N)
            Reservoir states at each timestep.
        """
        T = us.shape[0] # Time dimension
        N = self.reservoir.N # Number of reservoir neurons
        xs = torch.zeros(T, N, dtype=us.dtype, device=us.device)
        for t in range(T):
            xs[t] = self.forward(us[t])
        return xs

    def train_readout(self, X: Tensor, Y: Tensor):
        self.readout.train_readout(X, Y)

    def predict(self, x: Tensor) -> Tensor:
        return self.readout(x)
