"""
plot_results.py — Reproduce paper figures from results.json
============================================================

Reads the (N, theta) grid produced by compute_results.py.
Generates three figures matching the structure of Caprotti, Morris & Dakic (2026):

  fig_1b.png   Example 1:  log(V*) vs N for θ ∈ [0, π/2]         [paper Fig 1b]
  fig_2a.png   Example 2:  V*(θ) vs θ for N=1..5                  [paper Fig 2a]
  fig_2b.png   Example 2:  √V* vs N for selected θ values         [paper Fig 2b]

Requires the new multi-theta JSON format (from compute_results.py).

Usage:
    python plot_results.py
    python plot_results.py --json path/to/results.json
    python plot_results.py --out_dir /tmp/figs
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker as ticker


# Published values from Caprotti et al. (2026) Table 1 — Example 2, θ=0.
CAPROTTI_EX2 = {
    1: 2.000, 2: 5.333, 3: 10.286, 4: 17.067, 5: 25.806,
}


def load(json_path):
    with open(json_path) as f:
        return json.load(f)


def check_format(data, json_path):
    """Raise a clear error if results.json uses the old single-theta format."""
    ex = data.get('example_1') or data.get('example_2') or {}
    if 'theta_grid' not in ex:
        raise ValueError(
            f'{json_path} uses the old single-theta format.\n'
            'Re-run  python compute_results.py  to generate the multi-theta JSON.')


# =============================================================================
# Figure 1b — log(V*) vs N for all theta values (Example 1)
# =============================================================================

def plot_fig_1b(data, outpath):
    """
    Analog of paper Fig 1b.

    Each line is one theta value, coloured from blue (θ=0) to red (θ=π/2).
    The spread of lines shows how V* depends on the observable angle: near
    θ=0 (Z eigenstate) and θ=π/2 (X eigenstate) V* grows slowly; near θ=π/4
    it grows faster.
    """
    d      = data['example_1']
    N_grid = d['N_grid']
    thetas = np.array(d['theta_grid'])
    v_opt  = np.array(d['v_opt'])    # shape (n_N, n_theta)

    fig, ax = plt.subplots(figsize=(7, 5))

    cmap   = cm.coolwarm
    colors = cmap(np.linspace(0, 1, len(thetas)))

    for j in range(len(thetas)):
        ax.semilogy(N_grid, v_opt[:, j], '-', color=colors[j],
                    lw=1.3, alpha=0.85)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=0, vmax=np.pi / 2))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label(r'$\theta$', fontsize=11)
    cbar.set_ticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
    cbar.set_ticklabels(['0', 'π/8', 'π/4', '3π/8', 'π/2'])

    ax.set_xlabel('N  (qubits)', fontsize=11)
    ax.set_ylabel(r'$V^*$  (log scale)', fontsize=11)
    ax.set_title(
        r'Example 1:  $O^{(N)} = |\psi(\theta)\rangle\langle\psi(\theta)|^{\otimes N}$'
        '\n'
        r'Worst-case minimax variance $V^*$ vs $N$  (cf. Fig 1b)',
        fontsize=10,
    )
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f'Saved → {outpath}')


# =============================================================================
# Figure 2a — V*(θ) vs θ for each N, with V_can = N(N+1) dotted (Example 2)
# =============================================================================

def plot_fig_2a(data, outpath):
    """
    Analog of paper Fig 2a.

    Solid lines: V*(θ) for each N.  Dotted horizontal lines: V_can = N(N+1),
    which the paper shows is constant in θ for the XZ POVM.
    """
    d      = data['example_2']
    N_grid = d['N_grid']
    thetas = np.array(d['theta_grid'])
    v_opt  = np.array(d['v_opt'])    # shape (n_N, n_theta)
    v_can  = np.array(d['v_can'])    # shape (n_N, n_theta)

    fig, ax = plt.subplots(figsize=(7, 5))

    colors = cm.viridis(np.linspace(0.1, 0.9, len(N_grid)))

    for i, N in enumerate(N_grid):
        col = colors[i]
        ax.plot(thetas, v_opt[i, :], '-', color=col, lw=2,
                label=f'N = {N}')
        # V_can for this N — shown as the mean of our computed values
        # (should be constant ≈ N(N+1) across theta; plot the theoretical value)
        ax.axhline(N * (N + 1), color=col, lw=1.3, ls='--', alpha=0.75)

    # Caprotti Table 1 reference points at θ=0
    theta0_idx = np.argmin(np.abs(thetas))
    for N, v_ref in CAPROTTI_EX2.items():
        if N in N_grid:
            ax.plot(thetas[theta0_idx], v_ref, '*', color='k', ms=10, zorder=6)

    ax.plot([], [], 'k--', lw=1.3, alpha=0.75,
            label=r'$V_\mathrm{can} = N(N+1)$')
    ax.plot([], [], 'k*', ms=10, label='Caprotti et al. (2026), θ=0')

    ax.set_xlabel(r'$\theta$', fontsize=11)
    ax.set_ylabel(r'$V^*(\theta)$', fontsize=11)
    ax.set_title(
        r'Example 2:  $O^{(N)} = \sum_i \sigma(\theta)_i$'
        '\n'
        r'$V^*(\theta)$ vs $\theta$,  dotted = $V_\mathrm{can}$  (cf. Fig 2a)',
        fontsize=10,
    )
    ax.set_xticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
    ax.set_xticklabels(['0', 'π/8', 'π/4', '3π/8', 'π/2'])
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f'Saved → {outpath}')


# =============================================================================
# Figure 2b — sqrt(V*) vs N for selected theta values (Example 2)
# =============================================================================

def plot_fig_2b(data, outpath):
    """
    Analog of paper Fig 2b.

    sqrt(V*) vs N for a handful of fixed θ values.
    Black dotted line: sqrt(V_can) = sqrt(N(N+1)), the canonical reference.
    Sub-quadratic scaling of V* (below the canonical) is the key result.
    """
    d      = data['example_2']
    N_grid = d['N_grid']
    thetas = np.array(d['theta_grid'])
    v_opt  = np.array(d['v_opt'])    # shape (n_N, n_theta)

    # Five representative theta values: 0, π/8, π/4, 3π/8, π/2
    target_thetas = np.linspace(0, np.pi / 2, 5)
    theta_indices = [np.argmin(np.abs(thetas - t)) for t in target_thetas]
    theta_labels  = ['0', 'π/8', 'π/4', '3π/8', 'π/2']

    fig, ax = plt.subplots(figsize=(7, 5))

    colors = cm.plasma(np.linspace(0.1, 0.85, len(theta_indices)))

    for k, (j, lbl) in enumerate(zip(theta_indices, theta_labels)):
        theta   = thetas[j]
        sqrt_v  = np.sqrt(np.maximum(v_opt[:, j], 0))
        ax.plot(N_grid, sqrt_v, 'o-', color=colors[k], lw=2, ms=7,
                label=rf'$\theta = {lbl}$')

    # Canonical reference: sqrt(N(N+1))
    N_arr = np.array(N_grid)
    ax.plot(N_grid, np.sqrt(N_arr * (N_arr + 1)), 'k--', lw=2,
            label=r'$\sqrt{N(N+1)}$  (canonical)')

    ax.set_xlabel('N  (qubits)', fontsize=11)
    ax.set_ylabel(r'$\sqrt{V^*}$', fontsize=11)
    ax.set_title(
        r'Example 2:  $O^{(N)} = \sum_i \sigma(\theta)_i$'
        '\n'
        r'$\sqrt{V^*}$ vs $N$ for fixed $\theta$  (cf. Fig 2b)',
        fontsize=10,
    )
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f'Saved → {outpath}')


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--json',    default=None,
                    help='Path to results.json  (default: same dir as script)')
    ap.add_argument('--out_dir', default=None,
                    help='Output directory for PNGs  (default: same as JSON)')
    args = ap.parse_args()

    here      = os.path.dirname(os.path.abspath(__file__))
    json_path = args.json    or os.path.join(here, 'results.json')
    out_dir   = args.out_dir or os.path.dirname(json_path)

    data = load(json_path)
    check_format(data, json_path)

    plot_fig_1b(data, os.path.join(out_dir, 'fig_1b.png'))
    plot_fig_2a(data, os.path.join(out_dir, 'fig_2a.png'))
    plot_fig_2b(data, os.path.join(out_dir, 'fig_2b.png'))
