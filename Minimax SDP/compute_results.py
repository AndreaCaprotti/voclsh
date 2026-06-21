"""
compute_results.py — Sweep (N, theta) grid for both paper examples
===================================================================

For each N, the POVM is built once (the expensive step), then all theta values
are swept.  This reuses the POVM structure across thetas and is far more
efficient than re-building the POVM for every (N, theta) pair.

Three quantities per (N, theta):
    V*    = max_ρ V(ρ)        minimax SDP (worst case, optimal estimator)
    V_can = max_ρ V_can(ρ)    canonical SDP (worst case, canonical estimator)
    V_mix = V(I/d)            BLUE variance at the maximally mixed state (no SDP)

JSON structure written to results.json:
    {
        "example_1": {
            "N_grid":     [1, 2, ..., max_N],
            "theta_grid": [0.0, ..., pi/2],       # n_theta values
            "v_opt": [[V*(N=1,θ_0), ..., V*(N=1,θ_{n-1})],   # shape (n_N, n_theta)
                      [V*(N=2,θ_0), ...],
                      ...],
            "v_can": ...,   # same shape
            "v_mix": ...    # same shape
        },
        "example_2": { ... }
    }

The file is saved after every completed N, so a long run can be interrupted and
the partial results.json handed to plot_results.py at any point.

Usage:
    python compute_results.py               # N=1..5, 31 theta values
    python compute_results.py --max_N 6     # include N=6 (~5 min per theta)
    python compute_results.py --n_theta 15  # faster, coarser grid
    python compute_results.py --quiet       # suppress per-theta output
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimax_sdp import (
    build_nqubit_povm,
    build_povm_basis,
    flatten_obs,
    product_observable,
    sum_local_observable,
    solve_minimax_sdp,
    canonical_coefficients,
    solve_canonical_sdp,
)


def variance_at_mixed(effects, pcm, obs, obs_flat):
    """
    V(I/d): BLUE variance at the maximally mixed state ρ = I/d.

    At ρ = I/d all outcomes are equally likely: p_i = Tr(E_i)/d.
    For the XZ POVM p_i = 1/4^N for all i, giving a uniform information matrix.
    V(I/d) is always finite and positive; no SDP is needed.

    For traceless observables (e.g. Example 2 at θ=0) the expectation term
    vanishes: V(I/d) = b^T W(I/d)^{-1} b.
    """
    n, d, _ = effects.shape
    rho_mix = np.eye(d) / d
    p = np.array([np.real(np.trace(effects[i] @ rho_mix)) for i in range(n)])
    p = np.maximum(p, 1e-12)
    W = pcm.T @ np.diag(1.0 / p) @ pcm
    q = np.linalg.solve(W, obs_flat)
    e = float(np.real(np.trace(obs @ rho_mix)))
    return float(obs_flat @ q) - e ** 2


def compute_N_row(N, theta_grid, obs_fn, verbose=True):
    """
    Fixed N: build POVM once, then sweep all theta values.

    Parameters
    ----------
    N          : int
    theta_grid : (n_theta,) float array
    obs_fn     : callable  obs_fn(theta, N) → (d, d) observable
    verbose    : bool

    Returns
    -------
    v_opt_row, v_can_row, v_mix_row : lists of length n_theta
    """
    effects = build_nqubit_povm(N)       # (4^N, d, d) — built once per N
    pcm, bm = build_povm_basis(effects)  # (4^N, 3^N), (d^2, 3^N)

    if verbose:
        print(f"    n_effects={4**N}  subspace_dim={3**N}  d={2**N}", flush=True)

    v_opt_row, v_can_row, v_mix_row = [], [], []

    for j, theta in enumerate(theta_grid):
        obs      = obs_fn(theta, N)
        obs_flat = flatten_obs(obs, bm)

        v_mix = variance_at_mixed(effects, pcm, obs, obs_flat)

        t0 = time.perf_counter()
        v_opt, _, status_opt = solve_minimax_sdp(effects, pcm, obs, obs_flat)
        t_opt = time.perf_counter() - t0

        c_can = canonical_coefficients(pcm, obs_flat)
        t0 = time.perf_counter()
        v_can, _, status_can = solve_canonical_sdp(effects, obs, c_can)
        t_can = time.perf_counter() - t0

        if verbose:
            print(
                f"      θ[{j:2d}]={theta:.4f}  "
                f"V_mix={v_mix:.5f}  "
                f"V*={v_opt:.5f} [{status_opt},{t_opt:.1f}s]  "
                f"V_can={v_can:.5f} [{status_can},{t_can:.1f}s]",
                flush=True,
            )

        v_opt_row.append(float(v_opt))
        v_can_row.append(float(v_can))
        v_mix_row.append(float(v_mix))

    return v_opt_row, v_can_row, v_mix_row


def run_example(label, obs_fn, N_values, theta_grid, json_out, all_results, verbose=True):
    v_opt_grid, v_can_grid, v_mix_grid = [], [], []

    print(f'\n{"="*60}')
    print(f'  {label}')
    print(f'  N_grid  = {N_values}')
    print(f'  n_theta = {len(theta_grid)},  '
          f'range [{theta_grid[0]:.4f}, {theta_grid[-1]:.4f}]')
    print(f'{"="*60}')

    for N in N_values:
        print(f'\n  N = {N}', flush=True)
        t_wall = time.perf_counter()
        try:
            row_opt, row_can, row_mix = compute_N_row(
                N, theta_grid, obs_fn, verbose=verbose)
        except Exception as e:
            print(f'    ERROR: {e}')
            break
        t_wall = time.perf_counter() - t_wall
        print(f'  N={N} completed in {t_wall:.1f}s', flush=True)

        v_opt_grid.append(row_opt)
        v_can_grid.append(row_can)
        v_mix_grid.append(row_mix)

        completed_N = N_values[:len(v_opt_grid)]
        all_results[label] = dict(
            N_grid=completed_N,
            theta_grid=theta_grid.tolist(),
            v_opt=v_opt_grid,
            v_can=v_can_grid,
            v_mix=v_mix_grid,
        )
        with open(json_out, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'  → saved to {json_out}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--max_N',   type=int, default=5,
                    help='Maximum N.  N=6 ≈5 min per theta; N=7 ≈4h per theta.')
    ap.add_argument('--n_theta', type=int, default=31,
                    help='Number of theta values in [0, pi/2]  (default 31)')
    ap.add_argument('--quiet',   action='store_true',
                    help='Suppress per-theta progress output')
    args = ap.parse_args()

    outdir     = os.path.dirname(os.path.abspath(__file__))
    json_out   = os.path.join(outdir, 'results.json')
    N_values   = list(range(1, args.max_N + 1))
    theta_grid = np.linspace(0, np.pi / 2, args.n_theta)
    verbose    = not args.quiet

    print('Minimax variance SDP — (N, theta) sweep')
    print(f'N = {N_values},  n_theta = {len(theta_grid)},  '
          f'θ ∈ [0, π/2]')

    all_results = {}
    t0 = time.perf_counter()

    run_example('example_1', product_observable,   N_values, theta_grid,
                json_out, all_results, verbose=verbose)
    run_example('example_2', sum_local_observable, N_values, theta_grid,
                json_out, all_results, verbose=verbose)

    print(f'\nTotal wall time: {time.perf_counter()-t0:.1f}s')
    print(f'Results saved → {json_out}')
