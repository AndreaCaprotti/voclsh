# Minimax variance SDP — paper scripts

Three scripts, one folder. Run them in order.

## Scripts

| Script | Purpose |
|--------|---------|
| `minimax_sdp.py` | Self-contained SDP implementation. The paper reference. |
| `compute_results.py` | Sweeps N=1..5 × theta ∈ [0, π/2]; calls `minimax_sdp.py`. Saves `results.json`. |
| `plot_results.py` | Reads `results.json` and produces three figures (paper Fig 1b, 2a, 2b analogs). |

## Dependencies

```
numpy  scipy  cvxpy  matplotlib
```

## Usage

**Single run** (inspect one configuration):
```bash
python minimax_sdp.py --example 2 --N 4 --theta 0.0
python minimax_sdp.py --example 1 --N 3 --theta 1.5708
```

**Full benchmark** (produces `results.json`):
```bash
python compute_results.py              # N=1..5, 31 theta values (~15 min)
python compute_results.py --max_N 6   # include N=6 (~5 min per theta, ~2.5h total)
python compute_results.py --n_theta 7 # coarser theta grid, faster
```

**Figures** (reads `results.json`):
```bash
python plot_results.py
```

## Outputs

All files land in this folder:

| File | Content |
|------|---------|
| `results.json` | V\*, V\_can, V(I/d) for every (N, theta) pair |
| `fig_1b.png` | log(V\*) vs N coloured by θ — Example 1  (paper Fig 1b) |
| `fig_2a.png` | V\*(θ) vs θ for each N + V\_can dotted — Example 2  (paper Fig 2a) |
| `fig_2b.png` | √V\* vs N for fixed θ + √(N(N+1)) dotted — Example 2  (paper Fig 2b) |

## JSON structure

`results.json` stores a 2-D grid indexed by `[N_idx][theta_idx]`:

```json
{
  "example_1": {
    "N_grid":     [1, 2, 3, 4, 5],
    "theta_grid": [0.0, ..., 1.5708],
    "v_opt":  [[V*(N=1,θ_0), ..., V*(N=1,θ_30)],
               [V*(N=2,θ_0), ...],
               ...],
    "v_can":  ...,
    "v_mix":  ...
  },
  "example_2": { ... }
}
```

## Runtime

| N | per theta | 31 thetas |
|---|-----------|-----------|
| 1–4 | <1 s | <2 min |
| 5 | ~3 s | ~3 min |
| 6 | ~5 min | ~2.5 h |
| 7 | ~4 h | use workstation |

`compute_results.py` saves after every N, so it can be interrupted and the
partial `results.json` handed to `plot_results.py` at any point.
