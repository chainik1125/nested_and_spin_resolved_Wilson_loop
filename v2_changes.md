# v2 migration notes

## `k_path` distance-unit compatibility

- `pythtb` v2 changed `k_path` distance conventions: returned `k_dist` and `k_node` include a factor of `2π`.
- Legacy behavior in this repo (v1-era examples and plots) expects those arrays without the `2π` factor.
- To keep outputs consistent with legacy results, this repo now uses legacy-normalized values for plotting/path-axis comparisons.

## Implementation

- Added `legacy_k_path(...)` and `to_legacy_k_path_units(...)` in `src/nestedWilsonLib.py`.
- `legacy_k_path` wraps `model.k_path(...)` and, for `pythtb >= 2`, rescales:
  - `k_dist <- k_dist / (2π)`
  - `k_node <- k_node / (2π)`
- Updated example scripts to call `legacy_k_path(...)` instead of `model.k_path(...)` when they use `k_dist`/`k_node`.
- Updated live parity probe normalization in `tests/probes/parity_probe.py` so old/new comparisons use the same legacy axis convention.
