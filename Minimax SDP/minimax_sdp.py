"""
minimax_sdp.py — Self-contained minimax variance SDP for classical shadow tomography
=====================================================================================

Reference implementation for:
    Caprotti, Morris & Dakic (2026)

No project dependencies. Requires only NumPy, SciPy, and CVXPY.

Background
----------
Classical shadow tomography estimates Tr(O ρ) by measuring ρ with a POVM
M = {E_1, ..., E_n} and computing a linear estimator Ô = Σ_i c_i ξ_i, where ξ_i
is the indicator for outcome i.  Unbiasedness requires  P^T c = b  (see below).
The variance of the BLUE (best linear unbiased estimator) at state ρ is:

    V(ρ) = b^T W(ρ)^{-1} b  −  [Tr(O ρ)]²

where:
    p_i(ρ) = Tr(E_i ρ)                         measurement probabilities
    W(ρ)   = P^T diag(1/p_i(ρ)) P              information matrix (nz × nz)
    b       = projection of O onto POVM subspace (see Section 2)
    P       = pcm, POVM coefficient matrix       (n × nz)

The first term  b^T W^{-1} b  is the "shadow norm squared"; it is the minimum
variance of any linear unbiased estimator for O given state ρ.

Three quantities are computed
-----------------------------
V*    = max_ρ V(ρ)    worst-case variance over all states (minimax SDP, Section 4)
V_can = max_ρ V_can(ρ) worst-case variance of canonical estimator (SDP, Section 5)
V_min = min_ρ V(ρ)    best-case variance (non-convex, Section 6)

POVM
----
Tensor product of the single-qubit XZ POVM {E_0, E_1, E_2, E_3}:
    E_0 = (1/2)|+><+|    E_1 = (1/2)|-><-|    (X eigenstates)
    E_2 = (1/2)|0><0|    E_3 = (1/2)|1><1|    (Z eigenstates)
Completeness: E_0 + E_1 + E_2 + E_3 = I_2.

The N-qubit POVM has 4^N effects: E_{i_1,...,i_N} = E_{i_1} ⊗ ··· ⊗ E_{i_N}.

Observables
-----------
Example 1 (product observable):
    O^(N)(θ) = |ψ(θ)><ψ(θ)|^{⊗N},    |ψ(θ)> = cos(θ/2)|0> + sin(θ/2)|1>

Example 2 (sum of local observables):
    O^(N)(θ) = Σ_{i=1}^N  σ(θ)_i,    σ(θ) = cos(θ/2)X + sin(θ/2)Z

Usage
-----
    python minimax_sdp.py --example 2 --N 4 --theta 0.0
    python minimax_sdp.py --example 1 --N 3 --theta 1.5708
    python minimax_sdp.py --example 2 --N 5 --theta 0.0 --n_restarts 30
"""

import argparse
import time

import numpy as np
from scipy.linalg import svd
from scipy.optimize import minimize
import cvxpy as cp


# =============================================================================
# Section 1 — Single-qubit Pauli matrices and XZ POVM
# =============================================================================

X2 = np.array([[0., 1.], [1., 0.]])
Z2 = np.array([[1., 0.], [0., -1.]])


def xz_effects_single():
    """
    Return the four single-qubit XZ POVM effects as a (4, 2, 2) real array.

    Each effect is the rank-1 projector onto a Pauli eigenstate, scaled by 1/2
    so that the four effects sum to the identity (completeness relation).

        E_0 = (I + X)/4 = |+><+|/2    [+X eigenstate]
        E_1 = (I - X)/4 = |-><-|/2    [-X eigenstate]
        E_2 = (I + Z)/4 = |0><0|/2    [+Z eigenstate]
        E_3 = (I - Z)/4 = |1><1|/2    [-Z eigenstate]

    Verification: E_0 + E_1 + E_2 + E_3 = (2I + 2I)/4... wait:
        (I+X)/4 + (I-X)/4 = I/2;   (I+Z)/4 + (I-Z)/4 = I/2;   sum = I. ✓
    """
    I2 = np.eye(2)
    return np.array([
        (I2 + X2) / 4,   # E_0 = |+><+| / 2
        (I2 - X2) / 4,   # E_1 = |-><-| / 2
        (I2 + Z2) / 4,   # E_2 = |0><0| / 2
        (I2 - Z2) / 4,   # E_3 = |1><1| / 2
    ], dtype=float)


def build_nqubit_povm(N):
    """
    Build the N-qubit XZ POVM as a (4^N, 2^N, 2^N) array of effects.

    The N-qubit POVM is the tensor product:
        E_{i_1,...,i_N} = E_{i_1} ⊗ ··· ⊗ E_{i_N}
    There are 4^N effects; each is a (2^N × 2^N) positive semidefinite matrix.
    The sum over all effects is the identity on (C^2)^{⊗N}: Σ E_i = I_{2^N}.

    Parameters
    ----------
    N : int    number of qubits

    Returns
    -------
    effects : (4^N, 2^N, 2^N) float array
    """
    E1 = xz_effects_single()                          # (4, 2, 2)
    effects = E1
    for _ in range(N - 1):
        # Tensor product: (4^k, 2^k, 2^k) ⊗ (4, 2, 2) → (4^{k+1}, 2^{k+1}, 2^{k+1})
        effects = np.array([np.kron(ea, eb)
                            for ea in effects for eb in E1])
    return effects


# =============================================================================
# Section 2 — POVM subspace and coefficient matrix
# =============================================================================
#
# The 4^N effects do not span the full Hilbert-Schmidt space (dimension d^2 = 4^N
# for N qubits). The XZ POVM at each qubit is supported on span{I, X, Z} ⊂ M_2(C),
# which has Hilbert-Schmidt dimension 3. Therefore the N-qubit POVM spans a
# subspace of dimension nz = 3^N < 4^N.
#
# Working in this compressed subspace:
#   - removes redundant degrees of freedom,
#   - reduces the size of the information matrix W from 4^N × 4^N to 3^N × 3^N,
#   - ensures the matrix inversion in V(ρ) is well-posed.
#
# Algorithm
# ---------
# 1. Vectorise each effect:  vec(E_i) ∈ R^{d^2}  (row-major, real for XZ POVM).
# 2. Stack into (n × d^2) canonical coefficient matrix.
# 3. Compact SVD reveals the nz-dimensional subspace via the right singular vectors.
# 4. The nz columns of bm = Vh[:nz].T form an orthonormal basis for the subspace.
# 5. The POVM coefficient matrix pcm = (canonical matrix) @ bm   has shape (n, nz).
#
# After this step, for any observable O and state ρ:
#   b[j]     = Tr(B_j O)     =  bm[:,j].reshape(d,d) @ vec(O)   (subspace coords of O)
#   ρ_flat[j]= Tr(B_j ρ)                                         (subspace coords of ρ)
#   p_i(ρ)  = pcm[i,:] @ ρ_flat   =  Tr(E_i ρ)                  (measurement probabilities)
#   W(ρ)    = pcm^T diag(1/p_i) pcm                              (3^N × 3^N)

def build_povm_basis(effects):
    """
    Compute the POVM subspace basis matrix and coefficient matrix via compact SVD.

    Parameters
    ----------
    effects : (n, d, d) float array

    Returns
    -------
    pcm : (n, nz) float array   POVM coefficient matrix (n = 4^N, nz = 3^N)
    bm  : (d^2, nz) float array orthonormal basis for the POVM subspace
    """
    n, d, _ = effects.shape
    D = d * d

    # Vectorise each effect to a d^2-dimensional row vector (row-major, real).
    # The (n × D) matrix encodes the POVM in the full Hilbert-Schmidt space.
    can_mat = effects.reshape(n, D).real                   # (n, D)

    # Compact SVD: U (n×r), S (r,), Vh (r×D)  where r = rank(can_mat)
    _, S, Vh = svd(can_mat, full_matrices=False)

    # Count non-zero singular values to find the subspace dimension nz
    nz = int(np.sum(S > 1e-10))

    # Basis matrix: nz right singular vectors as columns of bm
    bm  = Vh[:nz].T                                        # (D, nz) orthonormal columns
    pcm = can_mat @ bm                                     # (n, nz)

    return pcm, bm


def flatten_obs(obs, bm):
    """
    Project observable O into the POVM subspace.

    Computes  b[j] = Tr(B_j O)  for each basis element B_j = bm[:,j].reshape(d,d).
    Equivalently:  b = bm^T vec(O)   (since bm is real for the XZ POVM).

    Parameters
    ----------
    obs : (d, d) real array
    bm  : (d^2, nz) real array

    Returns
    -------
    b : (nz,) real array   observable in POVM subspace coordinates
    """
    return bm.T @ obs.real.reshape(-1)                     # (nz,)


# =============================================================================
# Section 3 — Observables
# =============================================================================

def product_observable(theta, N):
    """
    Example 1: O^(N) = |ψ(θ)><ψ(θ)|^{⊗N}

    |ψ(θ)> = cos(θ/2)|0> + sin(θ/2)|1>  (no azimuthal angle: real superposition).
    The observable is a rank-1 projector of the N-fold tensor product of the
    single-qubit state |ψ(θ)>.

    Parameters
    ----------
    theta : float   polar angle on the Bloch sphere (0 = |0>, π = |1>, π/2 = |+>)
    N     : int     number of qubits

    Returns
    -------
    obs : (2^N, 2^N) real array
    """
    psi  = np.array([np.cos(theta / 2), np.sin(theta / 2)])
    rho1 = np.outer(psi, psi)                              # single-qubit projector
    obs  = rho1
    for _ in range(N - 1):
        obs = np.kron(obs, rho1)
    return obs.real


def sum_local_observable(theta, N):
    """
    Example 2: O^(N) = Σ_{i=1}^N  I^{⊗(i-1)} ⊗ σ(θ) ⊗ I^{⊗(N-i)}

    σ(θ) = cos(θ/2) X + sin(θ/2) Z  interpolates between X (θ=0) and Z (θ=π).
    At θ=0 the observable is the sum of X operators on each qubit.

    Parameters
    ----------
    theta : float
    N     : int

    Returns
    -------
    obs : (2^N, 2^N) real array
    """
    sigma = np.cos(theta / 2) * X2 + np.sin(theta / 2) * Z2
    d = 2 ** N
    O = np.zeros((d, d))
    for i in range(N):
        left  = np.eye(2 ** i)
        right = np.eye(2 ** (N - 1 - i))
        O += np.kron(np.kron(left, sigma), right)
    return O


# =============================================================================
# Section 4 — Minimax SDP  (worst-case optimal variance V*)
# =============================================================================
#
# We want V* = max_ρ V(ρ) where V(ρ) = b^T W(ρ)^{-1} b − e(ρ)².
#
# Legendre / variational identity:
#   b^T W(ρ)^{-1} b = max_y { 2 b^T y  −  Σ_i (pcm[i,:]·y)²/p_i(ρ) }
#
# The i-th inner-sum term can be written as a 2×2 Schur complement:
#   (Py)_i² / p_i ≤ t_i   ⟺   ⎡ t_i    (Py)_i ⎤ ⪰ 0
#                               ⎣(Py)_i   p_i(ρ)⎦
#
# The squared expectation e(ρ)² ≤ s can similarly be written as:
#   ⎡ s      e(ρ) ⎤ ⪰ 0
#   ⎣e(ρ)     1   ⎦
#
# Substituting these linearisations:
#
#   max_{ρ, y, {t_i}, s}   2 b^T y  −  Σ_i t_i  −  s
#
#   subject to:
#       ⎡ t_i    (Py)_i ⎤ ⪰ 0     for each i = 1, ..., n   (n = 4^N blocks)
#       ⎣(Py)_i   p_i(ρ)⎦
#
#       ⎡ s      e(ρ) ⎤ ⪰ 0
#       ⎣e(ρ)     1   ⎦
#
#       ρ ⪰ 0,   Tr(ρ) = 1
#
# All constraints are linear (affine) in the joint variable (ρ, y, {t_i}, s),
# so this is a valid semidefinite program.  At optimality, t_i = (Py)_i²/p_i
# and s = e(ρ)², so the objective equals V* exactly.

def solve_minimax_sdp(effects, pcm, obs, obs_flat):
    """
    Solve the minimax SDP to find V* = max_ρ V(ρ).

    Parameters
    ----------
    effects  : (n, d, d) float array    POVM effects
    pcm      : (n, nz) float array      POVM coefficient matrix
    obs      : (d, d) float array       observable O
    obs_flat : (nz,) float array        O in POVM subspace coords

    Returns
    -------
    v_opt  : float       optimal variance V*
    rho    : (d, d)      worst-case density matrix ρ*
    status : str         solver status
    """
    n, d, _ = effects.shape
    nz = pcm.shape[1]

    # Decision variables
    rho_var = cp.Variable((d, d), hermitian=True)          # density matrix ρ
    y_var   = cp.Variable(nz)                              # dual variable y
    t_vars  = [cp.Variable() for _ in range(n)]           # auxiliary t_i
    s_var   = cp.Variable()                                # auxiliary s ≥ e²

    # Affine functions of the decision variables
    p_exprs  = [cp.real(cp.trace(effects[i] @ rho_var))
                for i in range(n)]                         # p_i(ρ) = Tr(E_i ρ)
    py_exprs = [pcm[i, :] @ y_var for i in range(n)]      # (Py)_i = pcm[i,:] y
    e_expr   = cp.real(cp.trace(obs @ rho_var))            # e(ρ) = Tr(O ρ)

    # Objective: 2 b^T y − Σ t_i − s
    obj = cp.Maximize(
        2.0 * obs_flat @ y_var
        - cp.sum(cp.hstack(t_vars))
        - s_var
    )

    constraints = [
        rho_var >> 0,                                      # ρ ⪰ 0
        cp.real(cp.trace(rho_var)) == 1,                   # Tr(ρ) = 1
    ]

    # 2×2 Schur blocks for each measurement outcome: t_i p_i(ρ) ≥ (Py)_i²
    for i in range(n):
        blk = cp.bmat([
            [cp.reshape(t_vars[i],   (1, 1)), cp.reshape(py_exprs[i], (1, 1))],
            [cp.reshape(py_exprs[i], (1, 1)), cp.reshape(p_exprs[i],  (1, 1))],
        ])
        constraints.append(blk >> 0)

    # 2×2 Schur block for squared expectation: s ≥ e(ρ)²
    blk_s = cp.bmat([
        [cp.reshape(s_var,   (1, 1)), cp.reshape(e_expr, (1, 1))],
        [cp.reshape(e_expr,  (1, 1)), np.ones((1, 1))],
    ])
    constraints.append(blk_s >> 0)

    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    v_opt = float(prob.value) if prob.value is not None else float('nan')
    rho   = rho_var.value
    return v_opt, rho, prob.status


# =============================================================================
# Section 5 — Canonical estimator and its worst-case variance V_can
# =============================================================================
#
# The canonical estimator is the minimum Euclidean-norm unbiased estimator:
#   c_can = P (P^T P)^{-1} b      (Moore-Penrose pseudoinverse of P^T)
#
# It corresponds to the BLUE at the maximally mixed state ρ_0 = I/d, where
# all measurement outcomes are equally likely.
#
# The variance of the canonical estimator at state ρ is:
#   V_can(ρ) = Σ_i c_can[i]² p_i(ρ)  −  [Tr(O ρ)]²
#            = Tr(A_eff ρ)  −  [Tr(O ρ)]²
# where  A_eff = Σ_i c_can[i]² E_i  is a Hermitian operator.
#
# The term Tr(A_eff ρ) is linear in ρ, so the worst-case canonical variance
# V_can* = max_ρ V_can(ρ) is again an SDP (same Schur trick for the e² term):
#
#   max_{ρ, s}  Tr(A_eff ρ) − s
#   s.t.  ⎡ s     e(ρ) ⎤ ⪰ 0,   ρ ⪰ 0,   Tr(ρ) = 1
#         ⎣e(ρ)    1   ⎦

def canonical_coefficients(pcm, obs_flat):
    """
    Compute canonical estimator coefficients c_can = P (P^T P)^{-1} b.

    Returns
    -------
    c_can : (n,) float array
    """
    PtP   = pcm.T @ pcm                                    # (nz, nz)
    coeff = np.linalg.solve(PtP, obs_flat)                 # (nz,)
    return pcm @ coeff                                     # (n,)


def solve_canonical_sdp(effects, obs, c_can):
    """
    Solve the canonical worst-case variance SDP: V_can* = max_ρ V_can(ρ).

    Parameters
    ----------
    effects : (n, d, d) float array
    obs     : (d, d) float array
    c_can   : (n,) float array    canonical estimator coefficients

    Returns
    -------
    v_can  : float
    rho    : (d, d)
    status : str
    """
    n, d, _ = effects.shape

    # A_eff = Σ_i c_i² E_i  (Hermitian, independent of ρ)
    A_eff = sum(float(c_can[i]) ** 2 * effects[i] for i in range(n))  # (d, d)

    rho_var = cp.Variable((d, d), hermitian=True)
    s_var   = cp.Variable()
    e_expr  = cp.real(cp.trace(obs @ rho_var))

    prob = cp.Problem(
        cp.Maximize(cp.real(cp.trace(A_eff @ rho_var)) - s_var),
        [
            rho_var >> 0,
            cp.real(cp.trace(rho_var)) == 1,
            cp.bmat([
                [cp.reshape(s_var,  (1, 1)), cp.reshape(e_expr, (1, 1))],
                [cp.reshape(e_expr, (1, 1)), np.ones((1, 1))],
            ]) >> 0,
        ]
    )
    prob.solve(solver=cp.CLARABEL, verbose=False)

    v_can = float(prob.value) if prob.value is not None else float('nan')
    return v_can, rho_var.value, prob.status


# =============================================================================
# Section 6 — Best-case variance V_min
# =============================================================================
#
# V(ρ) is a concave function of ρ (the shadow norm b^T W^{-1} b is concave,
# and −e(ρ)² is concave for traceless O).  The minimum of a concave function
# over a convex set is attained at an extreme point — for density matrices,
# extreme points are pure states ρ = |ψ><ψ|.
#
# We therefore minimise V over unit vectors ψ ∈ C^d, parameterised as a real
# 2d-vector [Re ψ; Im ψ] (L-BFGS-B, multiple random restarts).

def _variance_pure(psi_real, effects, pcm, obs, obs_flat):
    """Evaluate V(|ψ><ψ|) given ψ as a real [Re ψ; Im ψ] vector."""
    d = len(psi_real) // 2
    psi = psi_real[:d] + 1j * psi_real[d:]
    psi /= np.linalg.norm(psi)                             # re-normalise
    rho = np.outer(psi, psi.conj()).real                   # pure state

    n  = len(effects)
    p  = np.array([np.real(np.trace(effects[i] @ rho)) for i in range(n)])
    p  = np.maximum(p, 1e-12)                             # numerical safety

    # W(ρ) = P^T diag(1/p) P  and shadow norm S = b^T W^{-1} b
    W      = pcm.T @ np.diag(1.0 / p) @ pcm              # (nz, nz)
    q      = np.linalg.solve(W, obs_flat)                 # W q = b
    shadow = float(obs_flat @ q)                          # b^T W^{-1} b

    e = float(np.real(np.trace(obs @ rho)))
    return shadow - e ** 2


def solve_best_case(effects, pcm, obs, obs_flat, n_restarts=20, seed=42):
    """
    Best-case variance V_min = min_ρ V(ρ) via random-restart minimisation
    over pure states.

    Since V is concave, the global minimum is at a pure state (extreme point
    of the density-matrix set).  L-BFGS-B is run from n_restarts random
    starting points; the best result is returned.

    Parameters
    ----------
    n_restarts : int    number of random initial pure states
    seed       : int    random seed for reproducibility

    Returns
    -------
    v_min : float   best-case variance
    """
    d   = effects.shape[1]
    rng = np.random.default_rng(seed)
    best_v = np.inf

    for _ in range(n_restarts):
        psi0 = rng.standard_normal(2 * d)
        psi0 /= np.linalg.norm(psi0)

        res = minimize(
            _variance_pure, psi0,
            args=(effects, pcm, obs, obs_flat),
            method='L-BFGS-B',
            options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8},
        )
        if np.isfinite(res.fun) and res.fun < best_v:
            best_v = float(res.fun)

    return best_v


# =============================================================================
# Main — run all three computations for a given (N, theta, example)
# =============================================================================

def run(N, theta, example, n_restarts=20, verbose=True):
    """
    Compute V*, V_can, V_min for a given configuration.

    Parameters
    ----------
    N        : int     number of qubits
    theta    : float   observable angle
    example  : int     1 (product) or 2 (sum of local)

    Returns
    -------
    dict with keys: N, theta, example, v_opt, v_can, v_min, status_opt, status_can
    """
    # Build POVM
    effects      = build_nqubit_povm(N)                    # (4^N, d, d)
    pcm, bm      = build_povm_basis(effects)               # (4^N, 3^N), (d^2, 3^N)

    # Build observable
    if example == 1:
        obs = product_observable(theta, N)
    else:
        obs = sum_local_observable(theta, N)
    obs_flat = flatten_obs(obs, bm)                        # (3^N,)

    if verbose:
        d = 2 ** N
        print(f"  d={d}  n_effects={4**N}  subspace_dim={3**N}")

    # (1) Minimax SDP: V* = max_ρ V(ρ)
    t0 = time.perf_counter()
    v_opt, rho_opt, status_opt = solve_minimax_sdp(effects, pcm, obs, obs_flat)
    t_opt = time.perf_counter() - t0
    if verbose:
        print(f"  V*     = {v_opt:.6f}   [{status_opt}]  ({t_opt:.2f}s)")

    # (2) Canonical worst-case: V_can* = max_ρ V_can(ρ)
    c_can = canonical_coefficients(pcm, obs_flat)
    t0 = time.perf_counter()
    v_can, _, status_can = solve_canonical_sdp(effects, obs, c_can)
    t_can = time.perf_counter() - t0
    if verbose:
        print(f"  V_can  = {v_can:.6f}   [{status_can}]  ({t_can:.2f}s)")

    # (3) Best-case: V_min = min_ρ V(ρ)
    t0 = time.perf_counter()
    v_min = solve_best_case(effects, pcm, obs, obs_flat, n_restarts=n_restarts)
    t_min = time.perf_counter() - t0
    if verbose:
        print(f"  V_min  = {v_min:.6f}   ({t_min:.2f}s, {n_restarts} restarts)")

    return dict(
        N=N, theta=theta, example=example,
        v_opt=v_opt, v_can=v_can, v_min=v_min,
        status_opt=status_opt, status_can=status_can,
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Minimax variance SDP  (Caprotti, Morris & Dakic 2026)')
    ap.add_argument('--example',    type=int,   default=2,  choices=[1, 2])
    ap.add_argument('--N',          type=int,   default=3,
                    help='Number of qubits (SDP tractable for N ≤ 5)')
    ap.add_argument('--theta',      type=float, default=0.0,
                    help='Observable angle θ in radians')
    ap.add_argument('--n_restarts', type=int,   default=20,
                    help='Random restarts for V_min minimisation')
    args = ap.parse_args()

    label = 'product observable' if args.example == 1 else 'sum of local observables'
    print(f'\nMinimax variance SDP')
    print(f'  Example {args.example} ({label}),  N={args.N},  θ={args.theta:.4f}')
    print('=' * 60)

    r = run(args.N, args.theta, args.example, n_restarts=args.n_restarts)

    print('\n' + '=' * 60)
    print(f"  V_min  = {r['v_min']:.8f}   (best case: min over all states)")
    print(f"  V*     = {r['v_opt']:.8f}   (worst case: minimax SDP)")
    print(f"  V_can  = {r['v_can']:.8f}   (canonical worst case)")
    print(f"  V_can / V*  = {r['v_can'] / r['v_opt']:.4f}   (improvement factor)")
