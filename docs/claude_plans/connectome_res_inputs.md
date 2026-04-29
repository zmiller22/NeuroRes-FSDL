# Design: GraphML-Sourced Reservoir Topology

## Context

ADR-002 anticipated this from the start: *"we will want to derive those distributions from connectome data — the weights might be derived directly from the connectome and the signs of each neuron might be probabilistically generated based on the neuron class."* The existing architecture (structure separate from dynamics) was designed for exactly this extension.

The TODO item "Add a method for selecting subset of reservoir neurons for input and subset of reservoir neurons for output" is the other half of this — once you have labeled nodes, input/output subset selection falls out naturally.

This plan addresses both: loading graph structure with per-node metadata, and using that metadata to control input projection, E/I identity, and readout.

---

## The Missing Abstraction: `ReservoirTopology`

Right now, the only thing passed from the structure phase to the dynamics phase is a raw `(N, N)` weight matrix. With graph-sourced reservoirs, we also need to carry:
- Which neurons are input/output/interneuron
- Per-node E/I identity (currently computed inside `weight_initializer` and thrown away)
- Provenance metadata (node ID mapping, source file, etc.)

A plain dataclass bridges this gap:

```python
@dataclasses.dataclass
class ReservoirTopology:
    W: np.ndarray              # (N, N) weight matrix, Dale's-law compliant
    N: int
    ei_signs: np.ndarray       # (N,) +1 excitatory, -1 inhibitory
    input_mask: np.ndarray     # (N,) boolean — True for neurons receiving external input
    output_mask: np.ndarray    # (N,) boolean — True for neurons read by output layer
    node_ids: list[str]        # original GraphML node IDs in index order
    metadata: dict             # arbitrary provenance info
```

**Why surface `ei_signs`:** Currently E/I identity is implicit in row signs of W and not recoverable separately. But neuron-type-specific plasticity (on the TODO) needs to know which neurons are E vs I. Both the graph path and the random path should expose this.

**Why boolean masks, not index arrays:** The ESN state is always `(N,)`. Masks compose naturally with numpy broadcasting (`v * input_mask`). No scatter/gather complexity. Trivially convertible to indices if needed later.

---

## New File: `graph.py`

Lives alongside `weights.py` and `modules.py`. Handles everything graph-specific. Depends on `weights.py` (not the reverse), keeping the dependency graph clean.

### `topology_from_graphml(path, ...) -> ReservoirTopology`

Primary function. Uses `networkx.read_graphml()` to parse the graph.

Key behaviors:
- **Node ordering:** Sorted GraphML node IDs mapped to integer indices 0..N-1 (deterministic, stored in metadata)
- **E/I identity from node features:** Reads a configurable attribute per node. Supports multiple formats via a resolver function (see below)
- **Edge weights:** If edges have a weight attribute, use those magnitudes directly. If not, draw magnitudes from a distribution (reusing the same `distribution` callable pattern from `weight_initializer`). Either way, Dale's law is applied: `W = |W| * ei_signs[:, np.newaxis]`
- **Node labels -> masks:** Nodes whose label attribute matches configurable input/output label sets get their mask bits set. Nodes in neither set are interneurons. A node can be in both sets.

### E/I Resolution (flexible, since format isn't finalized)

Rather than hardcoding how to interpret the E/I node attribute, use a resolver pattern:

```python
def resolve_ei(value, rng, default_p_excitatory=0.5):
    """Convert a node's E/I attribute value to +1 or -1.
    
    Handles: 'excitatory'/'inhibitory' strings, float P(excitatory),
    None (use default probability), or already-resolved +1/-1.
    """
```

This keeps the parser generic. When the GraphML format is finalized, you just make sure `resolve_ei` handles the actual attribute values. New formats are a one-line addition to this function, not a restructuring of the loader.

### `topology_from_random(N, p, ei, ...) -> ReservoirTopology`

Wraps the existing `weight_initializer` to produce a `ReservoirTopology`. This means the random path can also use input/output masks (addressing the TODO item) without touching the graph loader:

```python
topo = topology_from_random(N=500, p=0.1, ei=0.5,
                            input_mask=some_bool_array,
                            output_mask=some_bool_array)
```

`weight_initializer` itself stays unchanged, except for one small backward-compatible addition: an optional `return_ei_signs=False` parameter so `topology_from_random` can capture the E/I identity that's currently computed and discarded.

### `spectral_radius` — no changes

Still takes a matrix, rescales it. Usage: `topo.W = spectral_radius(topo.W, sr)`.

---

## Input/Output Masking in `modules.py`

This is the design question the TODO flagged: *"unsure if I want to change and test the linear class in a new branch or if I want to just add a new one."*

### Recommended: Modify `Linear` to accept an optional mask

Add a `mask` parameter (default `None`) to `Linear.__init__`. When provided, zero out the corresponding rows of `W` at init time. Forward pass is unchanged — the zeros are baked in.

```python
class Linear(Module):
    def __init__(self, input_dim, output_dim, bound=None, bias=0.0, mask=None, **kwargs):
        # ... existing init ...
        if mask is not None:
            self.W *= mask[:, np.newaxis]    # zero rows for masked-out neurons
            self.W_T = np.ascontiguousarray(self.W.swapaxes(-1, -2))
            self.bias *= mask
```

**Why modify rather than subclass:** The mask is a single `if` check at init time with no impact on the forward path. It doesn't change the class semantics — `Linear` still does `x @ W_T + bias`, it just has some zero rows. A subclass would add a new type to learn and maintain for one `if` statement. The default `mask=None` means existing code is completely unaffected.

### `LRReadout` — same pattern

Add a `mask` parameter. During `train()`, only include masked-in columns in the least-squares solve, then write zeros for the rest:

```python
def train(self, x, y):
    if self.mask is not None:
        x_active = x[:, self.mask]  # only output-neuron columns
    else:
        x_active = x
    # ... least-squares on x_active ...
    # write solution back into full-width W (zeros for non-output neurons)
```

The forward pass still operates on full `(N,)` state vectors — no shape surprises anywhere in the pipeline.

---

## Updated Pipeline (what it looks like end-to-end)

### Graph-sourced reservoir:
```python
topo = topology_from_graphml("connectome.graphml")
topo.W = spectral_radius(topo.W, sr=0.9)

W_in  = Linear(data_dims, topo.N, bound=0.15, mask=topo.input_mask)
net   = ESN(W=topo.W, N=topo.N, f=np.tanh, a=a)
W_out = LRReadout(topo.N, output_dims, mask=topo.output_mask)

for t in range(T):
    v = W_in(us[t])       # projects to (N,), zeros for non-input neurons
    x = net(x, v)         # standard ESN update, unchanged
    xs[t] = x

W_out.train(xs_train, ys_train)   # trains only on output-neuron columns
y_pred = W_out(xs_test)
```

### Random reservoir with subset selection (the TODO item):
```python
topo = topology_from_random(N=500, p=0.1, ei=0.5,
                            input_mask=my_input_mask,
                            output_mask=my_output_mask)
topo.W = spectral_radius(topo.W, sr=0.9)
# ... rest identical ...
```

### Existing code (fully backward-compatible):
```python
W_rec = weight_initializer(N, p, ei, rng=rng)     # unchanged
W_rec = spectral_radius(W_rec, sr)                  # unchanged
W_in  = Linear(1, N, bound=0.15)                    # mask=None by default
net   = ESN(W=W_rec, N=N)                           # unchanged
W_out = LRReadout(N, 1)                             # mask=None by default
```

---

## File Changes Summary

| File | Change | Impact |
|------|--------|--------|
| `graph.py` **(new)** | `ReservoirTopology`, `topology_from_graphml`, `topology_from_random`, `resolve_ei` | New file, no existing code affected |
| `weights.py` | Add `return_ei_signs` param to `weight_initializer` (default False) | Backward-compatible, no existing callers break |
| `modules.py` | Add `mask` param to `Linear.__init__` and `LRReadout.train` | Backward-compatible, default None preserves current behavior |
| `scripts/` | New experiment script demonstrating graph-based pipeline | Existing scripts untouched |

### New dependency: `networkx`
Required for GraphML parsing. Already common in scientific Python. The alternative (raw `xml.etree.ElementTree`) means reimplementing attribute type coercion, namespace handling, and edge-case parsing for no benefit in a research codebase.

---

## Open Questions (to resolve when implementing)

1. **Node attribute names in your GraphML files** — the loader takes configurable key names (`label_key`, `ei_key`, `weight_key`) so this doesn't need to be decided now
2. **What label values mean "input" vs "output"** — also configurable (`input_labels={'input'}`, `output_labels={'output'}`)
3. **Multigraph handling** — if GraphML has parallel edges between the same pair, sum their weights (multiple synapses -> total conductance) or raise an error?
4. **Self-loops** — preserve them (autaptic connections are biologically meaningful) or strip them?

---

## Verification Plan

1. **Unit tests for `graph.py`:** Create a small test GraphML file (5-10 nodes, labeled input/interneuron/output, with E/I attributes). Verify `topology_from_graphml` produces correct W shape, mask values, and E/I signs.
2. **Dale's law test:** Verify that excitatory rows are >= 0 and inhibitory rows are <= 0 in the graph-derived W.
3. **Mask test for `Linear`:** Verify that `W_in(x)` produces zeros at non-input indices when mask is applied.
4. **Mask test for `LRReadout`:** Verify that `train()` only fits on output-neuron columns and that `W` has zeros for non-output neurons.
5. **End-to-end pipeline test:** Run the full graph-based pipeline on NARMA and confirm it produces finite, reasonable NRMSE.
6. **Backward compatibility:** Existing `test_baseline.py` still passes with no changes.
