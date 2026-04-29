# Refactor basic-esn.py into Modular Package

Split the monolithic script into 4 importable files. No entry point yet — write experiment scripts by hand first to find the right workflow, then formalize later.

## File Split

| File | Contents |
|------|----------|
| `modules.py` | `rng`, `Module`, `Linear`, `ESN`, `LRReadout` (as-is) |
| `weights.py` | `weight_initializer`, `spectral_radius`, `show_eigen` |
| `tasks.py` | `narma_func`, `calc_nrmse` |
- Keep `basic-esn.py` untouched as reference

## Baseline Reference
Save known-good outputs from current `basic-esn.py` (seed=1234) to `tests/baseline.json`:
```json
{
  "nrmse": 0.3767124436,
  "y_out_mean": 0.4078501525,
  "y_out_std": 0.0973895732,
  "xs_final_norm": 0.5179544685,
  "tolerance": 1e-6
}
```

`tests/test_baseline.py` imports the new modules, runs the same pipeline, and asserts values match within tolerance.

## Verification
- `python tests/test_baseline.py` passes after refactor
