"""
planeproj_sweep_save.py — Sweep (N, theta) grid for the example of the real plane projectors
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
            "N_grid":     [1, 2, ..., qb_max],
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
    
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import voclsh as vo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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


def compute_N_row(N, theta_grid, obs_fn, filename, dir_save, plane_bool, can_coef_bool, verbose=True):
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
    v_opt_row  : lists of length n_theta
    """
    
    effects = vo.build_nqubit_povm(N, plane_bool)    # build POVM of interest
    pcm, bm = vo.build_povm_basis(effects)           # extract the coefficient matrix from the POVM

    if verbose:
        print(f"    n_effects={(6-2*plane_bool)**N}  subspace_dim={(4-plane_bool)**N}  d={2**N}", flush=True)

    v_opt_row = []

    for j, theta in enumerate(theta_grid):
        
        obs      = obs_fn(theta, N)
        obs_flat = vo.flatten_obs(obs, bm)
        t0 = time.perf_counter()
        
        if can_coef_bool:  # maximises for fixed (canonical) coefficients
            can_coef = vo.canonical_coefficients(pcm, obs_flat)
            v_opt, rho_opt, status_opt = vo.solve_fixcoef_sdp(effects, obs, can_coef)
            can_add = 'can_'
        else:              # maximal variance for optimal coefficients
            v_opt, rho_opt, status_opt = vo.solve_minimax_sdp(effects, pcm, obs, obs_flat)
            can_add = '_'
            
        c_opt = vo.optimal_coefficients(pcm, rho_opt, bm, obs_flat)
        t_opt = time.perf_counter() - t0
        np.save(f'{dir_save}sdp_states/rho_{filename}{can_add}{N}_qb_{round(theta,5)}_theta', rho_opt)
        np.save(f'{dir_save}sdp_coefs/coefs_{filename}{can_add}{N}_qb_{round(theta,5)}_theta', c_opt)

        v_opt_row.append(float(v_opt))

    return v_opt_row


def run_example(filename, obs_fn, N_values, theta_grid, dir_save, json_out, all_results, plane_bool, can_coef_bool, verbose=True):
    v_opt_grid= []

    print(f'\n{"="*60}')
    print(f'  {filename}')
    print(f'  N_grid  = {N_values}')
    print(f'  n_theta = {len(theta_grid)},  '
          f'range [{theta_grid[0]:.4f}, {theta_grid[-1]:.4f}]')
    if plane_bool:
        print('Projectors on the X-Z plane')
    else:
        print('Sum of local Paulis')
    print(f'{"="*60}')

    for N in N_values:
        print(f'\n  N = {N}', flush=True)
        t_wall = time.perf_counter()
        try:
            row_opt = compute_N_row(
                N, theta_grid, obs_fn, filename, dir_save, plane_bool, can_coef_bool, verbose=verbose)
        except Exception as e:
            print(f'    ERROR: {e}')
            break
        t_wall = time.perf_counter() - t_wall
        print(f'  N={N} completed in {t_wall:.1f}s', flush=True)

        v_opt_grid.append(row_opt)

        completed_N = N_values[:len(v_opt_grid)]
        all_results[filename] = dict(
            N_grid=completed_N,
            theta_grid=theta_grid.tolist(),
            v_opt=v_opt_grid,
        )
        with open(json_out, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'  → saved to {json_out}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--qb_min',   type=int, default=1,
                    help='Minimum N (default 1)')
    ap.add_argument('--qb_max',   type=int, default=2,
                    help='Maximum N.  N=6 ≈5 min per theta; N=7 ≈4h per theta.')
    ap.add_argument('--n_theta', type=int, default=31,
                    help='Number of theta values in [0, pi/2]  (default 31)')
    ap.add_argument('--min_theta_frac', type=float, default=1.,
                    help='Fraction of pi used as minimum of sweep  (default s.t. theta_min = 0.0)')
    ap.add_argument('--max_theta_frac', type=float, default=2.,
                    help='Fraction of pi used as maximum of sweep  (default 2, i.e. theta in [0,pi/2])')
    ap.add_argument('--canonical', type = bool, default = False,
                    help='If True maximises the variance for fixed coefficients, namely canonical coefficients')
    ap.add_argument('--plane', type = bool, default = False,
                    help='If True, plane POVM and projection observables, if False, full space POVM and sum of local Paulis')
    ap.add_argument('--quiet',   action='store_true',
                    help='Suppress per-theta progress output')
    args = ap.parse_args()

    can_coef_bool = args.canonical
    if can_coef_bool:
        print('Canonical variance maximisation')
        can_add = '_canstate_'
    else:
        can_add = '_'

    # distinction between two examples considered in paper 
    ## - plane projectors in reduced Hilbertian space
    ## - sum of local Pauli observables over full space
    # Identifies filename/label and callable function for observable generation
    plane_bool = args.plane

    if plane_bool:
        obj_filename = 'planeprojXZ'
        obs_fn = vo.plane_product_projector
    else:
        obj_filename = 'paulisum'
        obs_fn = vo.sum_local_pauli
        
    # range of values considered
    theta_max = np.pi/args.max_theta_frac
    # in order to find a nice way to establish a minimum angle, default value of min_theta_frac 
    # is set to be = 1, sich that it will *always* be larger or equal than theta_max 
    # which makes it start at 0. (where one would…)
    if np.pi/args.min_theta_frac > theta_max:
        theta_min = 0.0
    else:
        theta_min = np.pi/args.min_theta_frac
    theta_grid = np.linspace(theta_min, theta_max , args.n_theta)
    print(f'Sweep for angle parameter between {theta_min} and {theta_max} for a number ob qubits from {args.qb_min} and {args.qb_max}')

    # specific path for workstation
    dir_save = '../results/sdp_results/'
    
    # in order to be properly recongisable, the filename of the results contains the sweep, the maximum, the minimum and the range
    # I guess the result
    outdir     = os.path.dirname(os.path.abspath(__file__))

    json_out   = os.path.join(outdir, f'{dir_save}{obj_filename}{can_add}sweep_qb_{args.qb_min}_{args.qb_max}_theta_{round(theta_min,5)}_{round(theta_max,5)}_num_{args.n_theta}.json')
    N_values   = list(range(args.qb_min, args.qb_max + 1))
    
    verbose    = not args.quiet

    print('Minimax variance SDP — (N, theta) sweep')
    print(f'N = {N_values},  n_theta = {len(theta_grid)},  'f'θ ∈ [{theta_min}, {theta_max}]')

    all_results = {}
    t0 = time.perf_counter()

    run_example(obj_filename, obs_fn,  N_values, theta_grid,
                dir_save, json_out, all_results, plane_bool, can_coef_bool, verbose=verbose)

    print(f'\nTotal wall time: {time.perf_counter()-t0:.1f}s')
    print(f'Results saved → {json_out}')
