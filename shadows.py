"""
shadows.py — Unified minimax variance solver for classical shadow tomography
=============================================================================

Computes V* = max_rho { b^T W(rho)^{-1} b  -  Tr(O rho)^2 }, the minimax
variance of the best linear unbiased estimator (BLUE) over all states rho.

Three solvers are available (choose with --solver):
  sdp   General CVXPY SDP. Works for any POVM. Practical for N <= 5.
         Computes V*, V_can, V_min.
  kron  Exact SDP via MOSEK Fusion + Kronecker basis trick. Product POVMs
         with real basis matrices only. Practical for N <= 8.
  fw    Frank-Wolfe on the spectahedron. Product POVMs only. Scales to N >= 10.

Usage:
    python shadows.py --solver sdp  --N 4 --povm xz  --obs sum_local --theta 0.0
    python shadows.py --solver sdp  --N 3 --povm sic  --obs product_pure --theta 1.5708
    python shadows.py --solver kron --N 4 --max-N 7 --povm xz --obs sum_local
    python shadows.py --solver fw   --N 10 --povm xz --obs sum_local --fw-steps 500
    python shadows.py --solver sdp  --N 3 --povm-file my_povm.npy --obs-file my_obs.npy
"""

# =============================================================================
# Internal switches
# =============================================================================

ENABLE_FW = True   # set to False to disable the Frank-Wolfe solver

# =============================================================================
# Imports
# =============================================================================

import argparse
import itertools
import time

import numpy as np
from scipy.linalg import svd as scipy_svd
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg as sp_cg, eigsh


# =============================================================================
# Section 1 — Pauli matrices
# =============================================================================

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = [_I, _X, _Y, _Z]   # ordered I, X, Y, Z


# =============================================================================
# Section 2 — Built-in single-qubit POVM effects
# =============================================================================

def _make_xz_effects():
    """
    XZ POVM: {(I+X)/4, (I-X)/4, (I+Z)/4, (I-Z)/4}.

    Real effects. Subspace = span{I, X, Z}, rank r=3.
    Completeness: (I+X)/4 + (I-X)/4 + (I+Z)/4 + (I-Z)/4 = I/2 + I/2 = I.
    """
    return np.array([
        (_I + _X) / 4,
        (_I - _X) / 4,
        (_I + _Z) / 4,
        (_I - _Z) / 4,
    ], dtype=complex)


def _make_xy_effects():
    """
    XY POVM: {(I+X)/4, (I-X)/4, (I+Y)/4, (I-Y)/4}.

    Complex effects. Subspace = span{I, X, Y}, rank r=3.
    Completeness: (I+X)/4 + (I-X)/4 + (I+Y)/4 + (I-Y)/4 = I/2 + I/2 = I.
    """
    return np.array([
        (_I + _X) / 4,
        (_I - _X) / 4,
        (_I + _Y) / 4,
        (_I - _Y) / 4,
    ], dtype=complex)


def _make_yz_effects():
    """
    YZ POVM: {(I+Y)/4, (I-Y)/4, (I+Z)/4, (I-Z)/4}.

    Complex effects. Subspace = span{I, Y, Z}, rank r=3.
    Completeness: (I+Y)/4 + (I-Y)/4 + (I+Z)/4 + (I-Z)/4 = I/2 + I/2 = I.
    """
    return np.array([
        (_I + _Y) / 4,
        (_I - _Y) / 4,
        (_I + _Z) / 4,
        (_I - _Z) / 4,
    ], dtype=complex)


def _make_sic_effects():
    """
    Standard qubit SIC-POVM: 4 equiangular rank-1 effects summing to I.

    States:
      |psi_0> = |0>
      |psi_1> = (1/sqrt(3))|0> + sqrt(2/3)|1>
      |psi_2> = (1/sqrt(3))|0> + sqrt(2/3) e^{2pi i/3} |1>
      |psi_3> = (1/sqrt(3))|0> + sqrt(2/3) e^{4pi i/3} |1>
    E_i = |psi_i><psi_i| / 2  so that sum = I.

    Complex effects. Informationally complete, r=4.
    """
    states = [
        np.array([1.0, 0.0], dtype=complex),
        np.array([1.0 / np.sqrt(3), np.sqrt(2.0 / 3.0)], dtype=complex),
        np.array([1.0 / np.sqrt(3), np.sqrt(2.0 / 3.0) * np.exp(2j * np.pi / 3)], dtype=complex),
        np.array([1.0 / np.sqrt(3), np.sqrt(2.0 / 3.0) * np.exp(4j * np.pi / 3)], dtype=complex),
    ]
    effects = np.array([np.outer(psi, psi.conj()) / 2 for psi in states], dtype=complex)
    # Verify completeness
    total = np.sum(effects, axis=0)
    assert np.allclose(total, np.eye(2), atol=1e-10), "SIC-POVM completeness check failed"
    return effects


def _make_pauli6_effects():
    """
    6-outcome POVM from all 3 Pauli bases.

    The 6 Pauli eigenstates |+x>, |-x>, |+y>, |-y>, |+z>, |-z>, each with
    effect E_i = (1/3)|e_i><e_i|.  Sum = (1/3)(|+x><+x| + |-x><-x|
    + |+y><+y| + |-y><-y| + |+z><+z| + |-z><-z|) = (1/3)(I + I + I) = I.

    Complex effects. Informationally complete, r=4.
    """
    sqrt2 = np.sqrt(2.0)
    eigenstates = [
        np.array([1, 1], dtype=complex) / sqrt2,       # |+x>
        np.array([1, -1], dtype=complex) / sqrt2,      # |-x>
        np.array([1, 1j], dtype=complex) / sqrt2,      # |+y>
        np.array([1, -1j], dtype=complex) / sqrt2,     # |-y>
        np.array([1, 0], dtype=complex),               # |+z>
        np.array([0, 1], dtype=complex),               # |-z>
    ]
    effects = np.array([np.outer(psi, psi.conj()) / 3 for psi in eigenstates], dtype=complex)
    total = np.sum(effects, axis=0)
    assert np.allclose(total, np.eye(2), atol=1e-10), "pauli6 POVM completeness check failed"
    return effects


# Registry: name -> single-qubit effects factory
_POVM_REGISTRY = {
    'xz':     _make_xz_effects,
    'xy':     _make_xy_effects,
    'yz':     _make_yz_effects,
    'sic':    _make_sic_effects,
    'pauli6': _make_pauli6_effects,
}


def get_1q_effects(povm_name):
    """
    Return single-qubit effects (m, 2, 2) complex for a named POVM.

    Parameters
    ----------
    povm_name : str  one of 'xz', 'xy', 'yz', 'sic', 'pauli6'
    """
    if povm_name not in _POVM_REGISTRY:
        raise ValueError(f"Unknown POVM '{povm_name}'. "
                         f"Choose from: {sorted(_POVM_REGISTRY)}")
    return _POVM_REGISTRY[povm_name]()


def build_product_effects(effects_1q, N):
    """
    Build the N-qubit product POVM by taking N-fold Kronecker products.

    Parameters
    ----------
    effects_1q : (m, 2, 2) complex  single-qubit effects
    N          : int  number of qubits

    Returns
    -------
    effects : (m^N, 2^N, 2^N) complex array
    """
    effects = effects_1q.copy()
    for _ in range(N - 1):
        effects = np.array([np.kron(ea, eb)
                            for ea in effects for eb in effects_1q],
                           dtype=complex)
    return effects


# =============================================================================
# Section 3 — Observables
# =============================================================================

def make_product_pure_obs(theta, N):
    """
    O = |psi(theta)><psi(theta)|^{otimes N},
    |psi(theta)> = cos(theta/2)|0> + sin(theta/2)|1>.

    Parameters
    ----------
    theta : float   polar angle on the Bloch sphere
    N     : int     number of qubits

    Returns
    -------
    obs : (2^N, 2^N) complex array
    """
    psi = np.array([np.cos(theta / 2), np.sin(theta / 2)], dtype=complex)
    rho1 = np.outer(psi, psi.conj())
    obs = rho1.copy()
    for _ in range(N - 1):
        obs = np.kron(obs, rho1)
    return obs


def make_sum_local_obs(theta, N):
    """
    O = sum_{k=1}^N I^{otimes(k-1)} otimes sigma(theta) otimes I^{otimes(N-k)},
    sigma(theta) = cos(theta/2) X + sin(theta/2) Z.

    Parameters
    ----------
    theta : float
    N     : int

    Returns
    -------
    obs : (2^N, 2^N) complex array
    """
    d = 2 ** N
    sigma = np.cos(theta / 2) * _X + np.sin(theta / 2) * _Z
    obs = np.zeros((d, d), dtype=complex)
    for i in range(N):
        obs += np.kron(
            np.kron(np.eye(2 ** i, dtype=complex), sigma),
            np.eye(2 ** (N - i - 1), dtype=complex),
        )
    return obs


# =============================================================================
# Section 4 — POVM subspace basis (general, via SVD)
# =============================================================================

def _herm_vec(H):
    """
    Real vector representation of a d×d Hermitian matrix H.

    Satisfies the isometry property: _herm_vec(A) · _herm_vec(B) = Tr(A B)
    for any two Hermitian matrices A, B.  Works for both real and complex H.

    Layout (length d²):
      - d diagonal entries:             H[i,i].real
      - d(d-1)/2 pairs for each i<j:    √2·Re(H[i,j]),  √2·Im(H[i,j])
    """
    d = H.shape[0]
    v = np.empty(d * d, dtype=float)
    idx = 0
    for i in range(d):
        v[idx] = H[i, i].real
        idx += 1
    for i in range(d):
        for j in range(i + 1, d):
            v[idx]     = H[i, j].real * np.sqrt(2)
            v[idx + 1] = H[i, j].imag * np.sqrt(2)
            idx += 2
    return v


def build_povm_basis(effects):
    """
    Compute the POVM subspace basis and coefficient matrix via compact SVD.

    Each effect E_i is mapped to a real vector via _herm_vec, which preserves
    the Hilbert-Schmidt inner product Tr(A B).  SVD of this real matrix
    finds the nz-dimensional subspace spanned by the effects.

    Correct for both real (XZ) and complex (XY, YZ, SIC, pauli6) effects.

    Parameters
    ----------
    effects : (n, d, d) complex array   POVM effects (Hermitian, sum to I)

    Returns
    -------
    pcm : (n, nz) real array   pcm[i,j] = Tr(B_j E_i)  (coefficient matrix)
    bm  : (d^2, nz) real array  columns = real basis vectors in _herm_vec space
    """
    n = effects.shape[0]

    # Real embedding: each effect → real vector of length d²
    can_mat = np.array([_herm_vec(effects[i]) for i in range(n)], dtype=float)

    _, S, Vh = scipy_svd(can_mat, full_matrices=False)
    nz = int(np.sum(S > 1e-10 * S[0]))

    bm  = Vh[:nz].T      # (d², nz) real orthonormal columns
    pcm = can_mat @ bm   # (n, nz) real;  pcm[i,j] = _herm_vec(E_i)·bm[:,j] = Tr(B_j E_i)

    return pcm, bm


def flatten_obs_general(obs, bm):
    """
    Project observable O onto the POVM subspace: b[j] = Tr(B_j O).

    Uses the same _herm_vec real embedding as build_povm_basis so that the
    inner product Tr(B_j O) = _herm_vec(O) · bm[:,j] is computed correctly
    for both real and complex observables.

    Parameters
    ----------
    obs : (d, d) array (real or complex Hermitian)
    bm  : (d^2, nz) real array  basis from build_povm_basis

    Returns
    -------
    b : (nz,) real array
    """
    return bm.T @ _herm_vec(obs)


# =============================================================================
# Section 5 — Observable subspace basis (product POVM, Pauli decomposition)
# =============================================================================

def build_1q_basis(effects_1q):
    """
    Build the single-qubit observable subspace basis via Pauli decomposition.

    For any Hermitian effects E_i (real or complex), can_mat[i,k] = Re(Tr(P_k E_i))/2
    is always real. SVD of can_mat yields:
      pcm1 : (m, r) real  coefficient of E_i in basis j
      bm1  : (4, r) real  j-th basis vector in Pauli coordinates (I,X,Y,Z)

    Parameters
    ----------
    effects_1q : (m, 2, 2) complex  single-qubit effects

    Returns
    -------
    pcm1 : (m, r) float
    bm1  : (4, r) float
    """
    m = len(effects_1q)
    can_mat = np.array(
        [[np.real(np.trace(P @ effects_1q[i])) / 2 for P in PAULIS]
         for i in range(m)],
        dtype=float,
    )   # (m, 4) real

    U, s, Vt = np.linalg.svd(can_mat, full_matrices=False)
    tol = 1e-8 * s[0]
    r = int(np.sum(s > tol))

    pcm1 = (U[:, :r] * s[:r]).astype(float)   # (m, r)
    bm1 = Vt[:r].T.astype(float)              # (4, r)
    return pcm1, bm1


def _basis_matrix_1q(bm1, j):
    """
    Compute the j-th single-qubit basis matrix B_j = sum_k bm1[k,j] P_k.

    Returns a (2, 2) complex matrix.
    """
    return sum(float(bm1[k, j]) * PAULIS[k] for k in range(4))


def _basis_matrix_Nq(bm1, alpha_tuple):
    """
    Compute the N-qubit basis matrix B_alpha = B_{a1} otimes ... otimes B_{aN}.

    Built via sequential Kronecker products. Never stores the full 4^N array.

    Parameters
    ----------
    bm1         : (4, r) float  single-qubit basis
    alpha_tuple : tuple of ints, length N

    Returns
    -------
    B : (2^N, 2^N) complex
    """
    B = _basis_matrix_1q(bm1, alpha_tuple[0])
    for a in alpha_tuple[1:]:
        B = np.kron(B, _basis_matrix_1q(bm1, a))
    return B


def obs_to_flat(obs, bm1, N):
    """
    Project an N-qubit observable onto the r^N-dimensional subspace.

    Uses N sequential tensor contractions with the single-qubit basis matrices.
    Efficient: never forms the (4^N, d, d) effects array.

    obs_flat[j1,...,jN] = Tr((B_{j1} otimes ... otimes B_{jN}) @ obs) / 2^N

    Parameters
    ----------
    obs  : (2^N, 2^N) array (complex)
    bm1  : (4, r) float  single-qubit basis
    N    : int

    Returns
    -------
    obs_flat : (r^N,) real array
    residual : float  norm of out-of-subspace component (should be ~0)
    """
    # Build (r, 2, 2) array of single-qubit basis matrices
    basis_mats = np.einsum('kj,kab->jab', bm1, np.array(PAULIS))   # (r, 2, 2) complex

    T = obs.reshape([2] * (2 * N))
    for k in range(N):
        T = np.tensordot(T, basis_mats, axes=([k, N], [1, 2]))
        T = np.moveaxis(T, -1, k)
    obs_flat = T.reshape(-1).real / (2 ** N)   # (r^N,)

    # Residual: reconstruct and compare
    obs_rec = _kron_grad_G(basis_mats, obs_flat, N)
    residual = float(np.linalg.norm(obs - obs_rec))
    return obs_flat, residual


# =============================================================================
# Section 6 — Kronecker primitives (Frank-Wolfe and kron solver)
# =============================================================================

def _kron_matvec(pcm1, y, N):
    """
    Compute (pcm1 otimes ... otimes pcm1) @ y via N sequential contractions.

    Parameters
    ----------
    pcm1 : (m, r) real
    y    : (r^N,) real
    N    : int

    Returns
    -------
    result : (m^N,) real
    """
    _, r = pcm1.shape
    T = y.reshape([r] * N)
    for k in range(N - 1, -1, -1):
        T = np.tensordot(T, pcm1, axes=([k], [1]))
        T = np.moveaxis(T, -1, k)
    return T.reshape(-1)


def _kron_rmatvec(pcm1, v, N):
    """
    Compute (pcm1 otimes ... otimes pcm1)^T @ v via N sequential contractions.

    Parameters
    ----------
    pcm1 : (m, r) real
    v    : (m^N,) real
    N    : int

    Returns
    -------
    result : (r^N,) real
    """
    m, _ = pcm1.shape
    T = v.reshape([m] * N)
    for k in range(N - 1, -1, -1):
        T = np.tensordot(T, pcm1, axes=([k], [0]))
        T = np.moveaxis(T, -1, k)
    return T.reshape(-1)


def _kron_probs(effects1, rho, N):
    """
    Compute p_i(rho) = Tr(E_i rho) for all N-qubit multi-indices i.

    Uses N tensor contractions, one qubit at a time. Never forms the 4^N effects.

    Parameters
    ----------
    effects1 : (m, 2, 2) complex   single-qubit effects
    rho      : (2^N, 2^N) complex
    N        : int

    Returns
    -------
    p : (m^N,) real
    """
    T = rho.reshape([2] * (2 * N))
    for k in range(N):
        T = np.tensordot(T, effects1, axes=([k, N], [1, 2]))
        T = np.moveaxis(T, -1, k)
    return T.reshape(-1).real


def _kron_grad_G(effects1, w, N):
    """
    Compute G = sum_i w_i E_i as a (2^N, 2^N) matrix.

    Accumulates the weighted sum without forming all m^N effects explicitly.

    Parameters
    ----------
    effects1 : (m, 2, 2) complex  single-qubit effects (or basis matrices)
    w        : (m^N,) real weights
    N        : int

    Returns
    -------
    G : (2^N, 2^N) complex
    """
    m = effects1.shape[0]
    T = w.reshape([m] * N)
    for _ in range(N):
        T = np.tensordot(effects1, T, axes=([0], [0]))
        T = np.moveaxis(T, [0, 1], [-2, -1])
    perm = list(range(0, 2 * N, 2)) + list(range(1, 2 * N, 2))
    return T.transpose(perm).reshape(2 ** N, 2 ** N)


# =============================================================================
# Section 7 — SDP solver (CVXPY, any POVM, N <= 5)
# =============================================================================

def _solve_minimax_sdp_cvxpy(effects, pcm, obs, obs_flat, backend='CLARABEL'):
    """
    Solve V* = max_rho { b^T W(rho)^{-1} b - Tr(O rho)^2 } via SDP.

    Uses the Legendre variational identity:
      b^T W^{-1} b = max_y { 2 b^T y - sum_i (pcm_i y)^2 / p_i }

    and linearises via 2x2 Schur blocks (rotated cone constraints).

    Parameters
    ----------
    effects  : (n, d, d) complex  POVM effects
    pcm      : (n, nz) real       POVM coefficient matrix
    obs      : (d, d) complex     observable
    obs_flat : (nz,) real         observable in subspace coords
    backend  : str                CVXPY solver name

    Returns
    -------
    v_opt  : float
    rho    : (d, d) complex  worst-case density matrix
    status : str
    """
    import cvxpy as cp

    n, d, _ = effects.shape
    nz = pcm.shape[1]

    rho_var = cp.Variable((d, d), hermitian=True)
    y_var = cp.Variable(nz)
    t_vars = [cp.Variable() for _ in range(n)]
    s_var = cp.Variable()

    p_exprs = [cp.real(cp.trace(effects[i] @ rho_var)) for i in range(n)]
    py_exprs = [pcm[i, :] @ y_var for i in range(n)]
    e_expr = cp.real(cp.trace(obs @ rho_var))

    obj = cp.Maximize(
        2.0 * obs_flat @ y_var
        - cp.sum(cp.hstack(t_vars))
        - s_var
    )

    constraints = [
        rho_var >> 0,
        cp.real(cp.trace(rho_var)) == 1,
    ]
    for i in range(n):
        blk = cp.bmat([
            [cp.reshape(t_vars[i],   (1, 1)), cp.reshape(py_exprs[i], (1, 1))],
            [cp.reshape(py_exprs[i], (1, 1)), cp.reshape(p_exprs[i],  (1, 1))],
        ])
        constraints.append(blk >> 0)

    blk_s = cp.bmat([
        [cp.reshape(s_var,  (1, 1)), cp.reshape(e_expr, (1, 1))],
        [cp.reshape(e_expr, (1, 1)), np.ones((1, 1))],
    ])
    constraints.append(blk_s >> 0)

    prob = cp.Problem(obj, constraints)
    solver = getattr(cp, backend, None)
    if solver is None:
        raise ValueError(f"Unknown CVXPY backend '{backend}'.")
    prob.solve(solver=solver, verbose=False)

    v_opt = float(prob.value) if prob.value is not None else float('nan')
    rho = rho_var.value
    return v_opt, rho, prob.status


def _canonical_coefficients(pcm, obs_flat):
    """
    Compute canonical estimator coefficients c_can = P (P^T P)^{-1} b.

    The canonical estimator is the min-norm unbiased linear estimator,
    which coincides with the BLUE at the maximally mixed state.

    Parameters
    ----------
    pcm      : (n, nz) real
    obs_flat : (nz,) real

    Returns
    -------
    c_can : (n,) real
    """
    PtP = pcm.T @ pcm
    coeff = np.linalg.solve(PtP, obs_flat)
    return pcm @ coeff


def _solve_canonical_sdp_cvxpy(effects, obs, c_can, backend='CLARABEL'):
    """
    Solve V_can = max_rho { sum_i c_i^2 p_i(rho) - Tr(O rho)^2 }.

    The canonical variance is linear in rho (via A_eff = sum_i c_i^2 E_i),
    so only the e^2 term needs linearisation via a Schur block.

    Parameters
    ----------
    effects : (n, d, d) complex
    obs     : (d, d) complex
    c_can   : (n,) real
    backend : str

    Returns
    -------
    v_can  : float
    rho    : (d, d) complex
    status : str
    """
    import cvxpy as cp

    n, d, _ = effects.shape
    A_eff = sum(float(c_can[i]) ** 2 * effects[i] for i in range(n))   # (d, d) Hermitian

    rho_var = cp.Variable((d, d), hermitian=True)
    s_var = cp.Variable()
    e_expr = cp.real(cp.trace(obs @ rho_var))

    prob = cp.Problem(
        cp.Maximize(cp.real(cp.trace(A_eff @ rho_var)) - s_var),
        [
            rho_var >> 0,
            cp.real(cp.trace(rho_var)) == 1,
            cp.bmat([
                [cp.reshape(s_var,  (1, 1)), cp.reshape(e_expr, (1, 1))],
                [cp.reshape(e_expr, (1, 1)), np.ones((1, 1))],
            ]) >> 0,
        ],
    )
    solver = getattr(cp, backend, None)
    if solver is None:
        raise ValueError(f"Unknown CVXPY backend '{backend}'.")
    prob.solve(solver=solver, verbose=False)

    v_can = float(prob.value) if prob.value is not None else float('nan')
    return v_can, rho_var.value, prob.status


def _variance_pure(psi_real, effects, pcm, obs, obs_flat):
    """
    Evaluate V(|psi><psi|) for use in L-BFGS-B minimisation.

    psi_real is a real vector [Re psi; Im psi] of length 2d.

    Parameters
    ----------
    psi_real : (2d,) float
    effects  : (n, d, d) complex
    pcm      : (n, nz) real
    obs      : (d, d) complex
    obs_flat : (nz,) real

    Returns
    -------
    V : float
    """
    d = len(psi_real) // 2
    psi = psi_real[:d] + 1j * psi_real[d:]
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())

    n = len(effects)
    p = np.array([np.real(np.trace(effects[i] @ rho)) for i in range(n)])
    p = np.maximum(p, 1e-12)

    W = pcm.T @ np.diag(1.0 / p) @ pcm
    q = np.linalg.solve(W, obs_flat)
    shadow = float(obs_flat @ q)
    e = float(np.real(np.trace(obs @ rho)))
    return shadow - e ** 2


def _solve_best_case(effects, pcm, obs, obs_flat, n_restarts=20, seed=42):
    """
    Compute V_min = min_rho V(rho) via L-BFGS-B over pure states.

    V(rho) is concave, so the minimum over the spectahedron is attained at
    a pure state (extreme point). Multiple random restarts are used.

    Parameters
    ----------
    effects    : (n, d, d) complex
    pcm        : (n, nz) real
    obs        : (d, d) complex
    obs_flat   : (nz,) real
    n_restarts : int
    seed       : int

    Returns
    -------
    v_min : float
    """
    d = effects.shape[1]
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


def run_sdp(effects, pcm, obs, obs_flat, backend='CLARABEL', n_restarts=20):
    """
    Run the full SDP pipeline: V*, V_can, V_min.

    Parameters
    ----------
    effects    : (n, d, d) complex  POVM effects
    pcm        : (n, nz) real       POVM coefficient matrix
    obs        : (d, d) complex     observable
    obs_flat   : (nz,) real         observable in subspace coords
    backend    : str                CVXPY solver name
    n_restarts : int                restarts for V_min

    Returns
    -------
    dict with keys: v_opt, v_can, v_min, rho_opt, status_opt, status_can,
                    t_opt, t_can, t_min
    """
    t0 = time.perf_counter()
    v_opt, rho_opt, status_opt = _solve_minimax_sdp_cvxpy(
        effects, pcm, obs, obs_flat, backend=backend)
    t_opt = time.perf_counter() - t0

    c_can = _canonical_coefficients(pcm, obs_flat)
    t0 = time.perf_counter()
    v_can, _, status_can = _solve_canonical_sdp_cvxpy(
        effects, obs, c_can, backend=backend)
    t_can = time.perf_counter() - t0

    t0 = time.perf_counter()
    v_min = _solve_best_case(effects, pcm, obs, obs_flat, n_restarts=n_restarts)
    t_min = time.perf_counter() - t0

    return dict(
        v_opt=v_opt, v_can=v_can, v_min=v_min,
        rho_opt=rho_opt, status_opt=status_opt, status_can=status_can,
        t_opt=t_opt, t_can=t_can, t_min=t_min,
    )


# =============================================================================
# Section 8 — kron solver (MOSEK Fusion, product POVMs, N <= 8)
# =============================================================================

def _kron_needs_complex_embedding(bm1):
    """Return True if any single-qubit basis matrix has non-negligible imaginary part."""
    r = bm1.shape[1]
    for j in range(r):
        B = _basis_matrix_1q(bm1, j)
        if np.max(np.abs(B.imag)) > 1e-10:
            return True
    return False


def _herm_embed_real(H):
    """
    Real 2d×2d embedding of a d×d Hermitian matrix H.

    J(H) = [[Re(H), -Im(H)],
             [Im(H),  Re(H)]]

    Properties: J(H) is PSD iff H is PSD; Tr(J(H) J(K)) = 2 Re(Tr(H K)).
    For Hermitian H, K: Tr(J(H) J(K)) / 2 = Tr(H K) (which is real).
    """
    R, I = np.real(H), np.imag(H)
    return np.block([[R, -I], [I, R]])


def run_kron(N_values, obs_fn_name, theta, effects_1q, pcm1, bm1, verbose=False,
             compute_vcan=True, compute_vmin=False,
             n_restarts_vmin=5, backend='CLARABEL'):
    """
    Solve V* via MOSEK Fusion + Kronecker basis trick for one or more N values.

    For each N, the SDP is built on the fly without materialising the full
    (4^N, 2^N, 2^N) effects array. POVM coefficient matrix rows are computed
    in batches via sequential np.kron calls.

    Parameters
    ----------
    N_values       : list of int
    obs_fn_name    : str  'sum_local' or 'product_pure'
    theta          : float
    effects_1q     : (m, 2, 2) complex
    pcm1           : (m, r) real
    bm1            : (4, r) real
    verbose        : bool
    compute_vcan   : bool  compute canonical worst-case variance (default True)
    compute_vmin   : bool  compute best-case variance (default False; can be slow)
    n_restarts_vmin: int   L-BFGS-B restarts for V_min
    backend        : str   CVXPY backend for V_can ('CLARABEL' or 'MOSEK')

    Returns
    -------
    list of dicts with keys: N, v_opt, rho_opt, status, t_build, t_solve,
                             v_can, rho_can, status_can, t_can, v_min, t_min
    """
    # Import MOSEK Fusion lazily so the script works without MOSEK for sdp/fw
    try:
        import mosek.fusion as mf
    except ImportError:
        raise ImportError(
            "MOSEK Fusion is required for the 'kron' solver. "
            "Install it with: pip install mosek  (licence required)."
        )

    use_complex_embedding = _kron_needs_complex_embedding(bm1)

    obs_fn = make_sum_local_obs if obs_fn_name == 'sum_local' else make_product_pure_obs
    results = []

    for N in N_values:
        d = 2 ** N
        r = pcm1.shape[1]
        n = len(effects_1q) ** N    # m^N effects
        nz = r ** N

        obs = obs_fn(theta, N)
        obs_flat, residual = obs_to_flat(obs, bm1, N)
        if residual > 1e-6:
            print(f"  WARNING: observable residual={residual:.2e} — "
                  "observable may not be estimable with this POVM.")

        mem_basis_gb = nz * d * d * 8 / 1e9
        mem_pcm_gb = n * nz * 8 / 1e9
        print(f"  N={N}  d={d}  n_effects={n}  nz={nz}  "
              f"basis_mem={mem_basis_gb:.2f} GB  pcm_mem={mem_pcm_gb:.2f} GB",
              flush=True)
        if mem_basis_gb + mem_pcm_gb > 16.0:
            print("  WARNING: estimated memory > 16 GB — may run out of memory.")

        alpha_list = list(itertools.product(range(r), repeat=N))
        effect_multi = list(itertools.product(range(len(effects_1q)), repeat=N))
        t0 = time.perf_counter()

        with mf.Model("kron_sdp") as M:
            M.setSolverParam("log", 1 if verbose else 0)

            # Decision variables.
            # For complex POVMs (basis has imaginary parts), represent rho via
            # the real embedding J(rho) = [[Re(rho), -Im(rho)], [Im(rho), Re(rho)]],
            # a 2d×2d real PSD matrix. For real POVMs, use the plain d×d real PSD.
            if use_complex_embedding:
                rho_v = M.variable(mf.Domain.inPSDCone(2 * d))      # 2d x 2d real (J(rho))
            else:
                rho_v = M.variable(mf.Domain.inPSDCone(d))          # d x d real PSD
            q_v = M.variable(nz)                                     # basis coords of rho
            y_v = M.variable(nz)                                     # Legendre dual
            t_v = M.variable(n, mf.Domain.greaterThan(0.0))         # Schur slacks
            s_v = M.variable(mf.Domain.greaterThan(0.0))            # slack for e^2
            e_v = M.variable()                                       # Tr(O rho)

            # Objective: max 2 b^T y - sum(t) - s
            M.objective(
                mf.ObjectiveSense.Maximize,
                mf.Expr.sub(
                    mf.Expr.sub(
                        mf.Expr.dot(2.0 * obs_flat, y_v),
                        mf.Expr.sum(t_v),
                    ),
                    s_v,
                ),
            )

            if use_complex_embedding:
                # Tr(J(rho)) = 2*Tr(rho) = 2
                M.constraint("trace",
                             mf.Expr.sum(rho_v.diag()),
                             mf.Domain.equalsTo(2.0))

                # q_a = Tr(B_a rho) = Tr(J(B_a) J(rho)) / 2
                for a_idx, alpha in enumerate(alpha_list):
                    B_a = _basis_matrix_Nq(bm1, alpha)          # (d, d) complex
                    J_B_a = _herm_embed_real(B_a)               # (2d, 2d) real
                    M.constraint(
                        f"q{a_idx}",
                        mf.Expr.sub(q_v.index(a_idx),
                                    mf.Expr.mul(0.5, mf.Expr.dot(J_B_a, rho_v))),
                        mf.Domain.equalsTo(0.0),
                    )

                # e = Tr(O rho) = Tr(J(O) J(rho)) / 2
                J_obs = _herm_embed_real(obs)
                M.constraint(
                    "e_def",
                    mf.Expr.sub(e_v, mf.Expr.mul(0.5, mf.Expr.dot(J_obs, rho_v))),
                    mf.Domain.equalsTo(0.0),
                )
            else:
                # Tr(rho) = 1  (real PSD path)
                M.constraint("trace",
                             mf.Expr.sum(rho_v.diag()),
                             mf.Domain.equalsTo(1.0))

                # q_a = Tr(B_a rho)  (B_a real for real POVMs)
                for a_idx, alpha in enumerate(alpha_list):
                    B_a = np.real(_basis_matrix_Nq(bm1, alpha))
                    M.constraint(
                        f"q{a_idx}",
                        mf.Expr.sub(q_v.index(a_idx), mf.Expr.dot(B_a, rho_v)),
                        mf.Domain.equalsTo(0.0),
                    )

                # e = Tr(O rho)
                M.constraint(
                    "e_def",
                    mf.Expr.sub(e_v, mf.Expr.dot(np.real(obs), rho_v)),
                    mf.Domain.equalsTo(0.0),
                )

            # Rotated SOC per effect: t_i * p_i >= py_i^2
            # MOSEK rotated cone: 2*u*v >= w^2.
            # Using (t_i, p_i/2, py_i): 2 * t_i * (p_i/2) = t_i * p_i >= py_i^2.
            BATCH = 2048
            for b_start in range(0, n, BATCH):
                b_end = min(b_start + BATCH, n)
                b_size = b_end - b_start

                # Build pcm rows for this batch on the fly
                pcm_batch = np.empty((b_size, nz), dtype=float)
                for local_i, i_multi in enumerate(effect_multi[b_start:b_end]):
                    row = pcm1[i_multi[0], :].copy()
                    for k in range(1, N):
                        row = np.kron(row, pcm1[i_multi[k], :])
                    pcm_batch[local_i] = row

                pcm_M_b = mf.Matrix.dense(pcm_batch)
                p_b = mf.Expr.mul(pcm_M_b, q_v)
                py_b = mf.Expr.mul(pcm_M_b, y_v)
                p_half_b = mf.Expr.mul(0.5, p_b)

                t_b = mf.Expr.reshape(t_v.slice(b_start, b_end), b_size, 1)
                M.constraint(
                    f"schur_{b_start}",
                    mf.Expr.hstack(
                        t_b,
                        mf.Expr.reshape(p_half_b, b_size, 1),
                        mf.Expr.reshape(py_b, b_size, 1),
                    ),
                    mf.Domain.inRotatedQCone(b_size, 3),
                )

            # Rotated SOC: s >= e^2  via (s, 1/2, e)
            M.constraint(
                "schur_e",
                mf.Expr.vstack(s_v, mf.Expr.constTerm(0.5), e_v),
                mf.Domain.inRotatedQCone(),
            )

            t_build = time.perf_counter() - t0
            ts = time.perf_counter()
            M.solve()
            t_solve = time.perf_counter() - ts

            status = str(M.getProblemStatus())
            try:
                v_opt = float(M.primalObjValue())
            except Exception:
                v_opt = float('nan')

            # Extract worst-case density matrix ρ*
            try:
                if use_complex_embedding:
                    J = rho_v.level().reshape(2 * d, 2 * d)
                    rho_opt = J[:d, :d] + 1j * J[d:, :d]
                else:
                    rho_opt = rho_v.level().reshape(d, d)
            except Exception:
                rho_opt = None

        entry = dict(
            N=N, v_opt=v_opt, rho_opt=rho_opt, status=status,
            t_build=t_build, t_solve=t_solve,
            v_can=float('nan'), rho_can=None, status_can='—', t_can=0.0,
            v_min=float('nan'), t_min=0.0,
        )

        if compute_vcan:
            t1 = time.perf_counter()
            v_can, rho_can, status_can = _compute_vcan_kron(
                effects_1q, pcm1, obs, obs_flat, N, backend=backend)
            entry.update(v_can=v_can, rho_can=rho_can, status_can=status_can,
                         t_can=time.perf_counter() - t1)

        if compute_vmin:
            t1 = time.perf_counter()
            v_min = _compute_vmin_kron(
                effects_1q, pcm1, obs, obs_flat, N, n_restarts=n_restarts_vmin)
            entry.update(v_min=v_min, t_min=time.perf_counter() - t1)

        results.append(entry)

    return results


# =============================================================================
# Section 9 — Frank-Wolfe solver (spectahedron, product POVMs, N >= 10)
# =============================================================================

def _shadow_cg(pcm1, p, obs_flat, N, tol=1e-4):
    """
    Solve W q = obs_flat where W = pcm_N^T diag(1/p) pcm_N via conjugate gradient.

    W is (r^N x r^N), symmetric PD. Matrix-vector products exploit the Kronecker
    factorisation: cost O(N * m^N) instead of O(r^{2N}).

    Parameters
    ----------
    pcm1     : (m, r) real
    p        : (m^N,) real  outcome probabilities (clipped for safety)
    obs_flat : (r^N,) real
    N        : int
    tol      : float  CG relative tolerance

    Returns
    -------
    q : (r^N,) real   solution W^{-1} obs_flat
    S : float         shadow norm b^T W^{-1} b
    """
    p_safe = np.maximum(p, 1e-12)
    r = pcm1.shape[1]
    nz = r ** N
    maxiter = min(200, nz)

    def matvec(v):
        u = _kron_matvec(pcm1, v, N)
        return _kron_rmatvec(pcm1, u / p_safe, N)

    A = LinearOperator((nz, nz), matvec=matvec, dtype=np.float64)
    q, _ = sp_cg(A, obs_flat, rtol=tol, maxiter=maxiter)
    return q, float(obs_flat @ q)


def _variance_and_grad_fw(rho, pcm1, effects1, obs, obs_flat, N):
    """
    Compute V(rho) = S(rho) - Tr(O rho)^2 and its gradient G = dV/drho.

    Gradient derivation:
      S = obs_flat^T W^{-1} obs_flat,  q = W^{-1} obs_flat
      dS/dp_i = (r_i / p_i)^2  where r_i = (pcm_N q)_i
      dp_i/drho = E_i
      de/drho = O
      G = sum_i (r_i/p_i)^2 E_i - 2 e O

    G is Hermitian; its leading eigenvector gives the Frank-Wolfe direction.

    Parameters
    ----------
    rho      : (2^N, 2^N) complex
    pcm1     : (m, r) real
    effects1 : (m, 2, 2) complex
    obs      : (2^N, 2^N) complex
    obs_flat : (r^N,) real
    N        : int

    Returns
    -------
    V : float
    G : (2^N, 2^N) complex  gradient
    """
    p = _kron_probs(effects1, rho, N)
    p = np.maximum(p, 1e-12)
    q, S = _shadow_cg(pcm1, p, obs_flat, N)
    r_vec = _kron_matvec(pcm1, q, N)
    e = float(np.real(np.trace(obs @ rho)))
    V = S - e ** 2
    w = (r_vec / p) ** 2
    G = _kron_grad_G(effects1, w, N) - 2.0 * e * obs
    return V, G


def _variance_pure_kron(psi_real, effects1, pcm1, obs, obs_flat, N):
    """
    V(|psi><psi|) using Kronecker CG — objective for L-BFGS-B in V_min.

    Parameters
    ----------
    psi_real : (2d,) float   pure state as [Re psi; Im psi]
    effects1 : (m, 2, 2) complex
    pcm1     : (m, r) real
    obs      : (d, d) complex
    obs_flat : (r^N,) real
    N        : int

    Returns
    -------
    V : float
    """
    d = len(psi_real) // 2
    psi = psi_real[:d] + 1j * psi_real[d:]
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    p = _kron_probs(effects1, rho, N)
    p = np.maximum(p, 1e-12)
    _, S = _shadow_cg(pcm1, p, obs_flat, N)
    e = float(np.real(np.trace(obs @ rho)))
    return S - e ** 2


def _compute_vcan_kron(effects1, pcm1, obs, obs_flat, N, backend='CLARABEL'):
    """
    Canonical worst-case variance for a product POVM, via a d×d SDP.

    The canonical estimator uses coefficients c_can = pcm_N (pcm_N^T pcm_N)^{-1} b.
    Since pcm_N = pcm1^{⊗N}, the Gram matrix pcm_N^T pcm_N = (pcm1^T pcm1)^{⊗N}
    and its inverse is applied via N sequential tensor contractions (no d²-matrix needed).
    The effective operator A_eff = sum_i c_can[i]^2 E_i is built via kron_grad_G.
    V_can = max_rho { Tr(A_eff rho) - Tr(O rho)^2 } is then a simple d×d SDP
    (one d×d PSD cone + one 2×2 Schur block) solved by CVXPY.

    Parameters
    ----------
    effects1 : (m, 2, 2) complex
    pcm1     : (m, r) real
    obs      : (d, d) complex
    obs_flat : (r^N,) real
    N        : int
    backend  : str  CVXPY solver name ('CLARABEL' or 'MOSEK')

    Returns
    -------
    v_can   : float
    rho_can : (d, d) complex  worst-case state for canonical estimator
    status  : str
    """
    import cvxpy as cp

    r = pcm1.shape[1]
    d = 2 ** N

    # Solve (pcm1^T pcm1)^{⊗N} coeff = obs_flat via N tensor contractions
    G1     = pcm1.T @ pcm1           # (r, r)  single-qubit Gram matrix
    inv_G1 = np.linalg.inv(G1)       # cheap: r <= 4
    T = obs_flat.reshape([r] * N)
    for k in range(N - 1, -1, -1):
        T = np.tensordot(T, inv_G1, axes=([k], [1]))
        T = np.moveaxis(T, -1, k)
    coeff = T.reshape(-1)             # (r^N,)  subspace dual coords

    c_can = _kron_matvec(pcm1, coeff, N)          # (m^N,)  estimator coefficients
    A_eff = _kron_grad_G(effects1, c_can ** 2, N)  # (d, d)  effective operator

    rho_var = cp.Variable((d, d), hermitian=True)
    s_var   = cp.Variable()
    e_expr  = cp.real(cp.trace(obs @ rho_var))

    blk = cp.bmat([
        [cp.reshape(s_var,  (1, 1)), cp.reshape(e_expr, (1, 1))],
        [cp.reshape(e_expr, (1, 1)), np.ones((1, 1))],
    ])
    prob = cp.Problem(
        cp.Maximize(cp.real(cp.trace(A_eff @ rho_var)) - s_var),
        [rho_var >> 0, cp.real(cp.trace(rho_var)) == 1, blk >> 0],
    )
    solver_id = getattr(cp, backend, cp.CLARABEL)
    prob.solve(solver=solver_id, verbose=False)

    v_can = float(prob.value) if prob.value is not None else float('nan')
    return v_can, rho_var.value, prob.status


def _compute_vmin_kron(effects1, pcm1, obs, obs_flat, N, n_restarts=5, seed=42):
    """
    Best-case variance V_min = min_rho V(rho) via L-BFGS-B over pure states.

    Uses shadow_cg (Kronecker CG) for variance evaluation at large N without
    forming the full W matrix.  Each function evaluation costs one CG solve.

    Runtime warning: each CG call takes ~0.16s at N=8 and ~3s at N=10.
    With n_restarts random starts and ~100 L-BFGS-B evaluations each:
      N<=7 : seconds    N=8 : ~1-2 min    N>=9 : many minutes

    Parameters
    ----------
    effects1   : (m, 2, 2) complex
    pcm1       : (m, r) real
    obs        : (d, d) complex
    obs_flat   : (r^N,) real
    N          : int
    n_restarts : int   number of random initialisations (default 5)
    seed       : int

    Returns
    -------
    v_min : float
    """
    d   = 2 ** N
    rng = np.random.default_rng(seed)
    best_v = np.inf

    for _ in range(n_restarts):
        psi0 = rng.standard_normal(2 * d)
        psi0 /= np.linalg.norm(psi0)
        res = minimize(
            _variance_pure_kron, psi0,
            args=(effects1, pcm1, obs, obs_flat, N),
            method='L-BFGS-B',
            options={'maxiter': 200, 'ftol': 1e-10, 'gtol': 1e-6},
        )
        if np.isfinite(res.fun) and res.fun < best_v:
            best_v = float(res.fun)

    return best_v


def run_fw(N, obs, obs_flat, effects1, pcm1,
           fw_steps=300, fw_restarts=3, verbose=True,
           fw_tol=1e-4,
           compute_vcan=True, compute_vmin=False,
           n_restarts_vmin=5, backend='CLARABEL'):
    """
    Maximise V(rho) over the spectahedron via Frank-Wolfe (conditional gradient).

    V(rho) is concave so FW converges O(1/k) to the global maximum V*.
    The FW oracle uses eigsh (Lanczos) for O(d^2) cost vs O(d^3) for full eigh.

    Early stopping: each step computes the Frank-Wolfe duality gap
        gap = lambda_max(G) - Tr(G rho) >= 0,
    which is an exact upper bound on V* - V(rho). Iteration stops within a
    restart when gap < fw_tol (default 1e-4), guaranteeing the returned
    value is within fw_tol of V* up to restarts.

    Strategy:
      - First restart from I/d (well-conditioned, global initialisation).
      - Subsequent restarts continue from the best rho found (basin exploration).
      - Step size gamma = 2/(k+2) gives O(1/k) convergence without line search.

    Parameters
    ----------
    N              : int
    obs            : (2^N, 2^N) complex  observable
    obs_flat       : (r^N,) real         observable in subspace coords
    effects1       : (m, 2, 2) complex   single-qubit effects
    pcm1           : (m, r) real
    fw_steps       : int   Frank-Wolfe steps per restart (max; may stop earlier)
    fw_restarts    : int   number of restarts
    verbose        : bool
    fw_tol         : float early-stop when FW gap < fw_tol (default 1e-4)
    compute_vcan   : bool  compute canonical worst-case variance (default True)
    compute_vmin   : bool  compute best-case variance (default False; can be slow)
    n_restarts_vmin: int   L-BFGS-B restarts for V_min
    backend        : str   CVXPY backend for V_can ('CLARABEL' or 'MOSEK')

    Returns
    -------
    dict with keys: v_opt, rho_opt, history, t_solve,
                    v_can, rho_can, status_can, t_can,
                    v_min, t_min
    """
    if not ENABLE_FW:
        raise NotImplementedError(
            "Frank-Wolfe solver is disabled (ENABLE_FW = False at top of file)."
        )

    d = 2 ** N
    best_V = -np.inf
    best_rho = np.eye(d, dtype=complex) / d
    history = []
    t0 = time.perf_counter()

    for restart in range(fw_restarts):
        rho = best_rho.copy()

        for k in range(fw_steps):
            V, G = _variance_and_grad_fw(rho, pcm1, effects1, obs, obs_flat, N)
            history.append(V)

            if V > best_V:
                best_V = V
                best_rho = rho.copy()

            # FW oracle: pure state with max <G, |ψ><ψ|> = leading eigenvector of G.
            # eigsh requires k < d-1; at d=2 this fails, so use eigh for small d.
            if d <= 2:
                _, evecs = np.linalg.eigh(G)
                u = evecs[:, -1]       # eigh sorts ascending; last = largest
            else:
                _, evecs = eigsh(G, k=1, which='LA')
                u = evecs[:, 0]        # keep complex — G may be complex Hermitian
            u /= np.linalg.norm(u)
            rho_fw = np.outer(u, u.conj())

            fw_gap = float(np.real(np.trace(G @ (rho_fw - rho))))

            # Fixed open-loop step: gamma = 2/(k+2), giving O(1/k) convergence.
            # Early stopping on fw_gap (see below) compensates at small N.
            gamma = 2.0 / (k + 2.0)
            rho = (1.0 - gamma) * rho + gamma * rho_fw

            if verbose and (k % 50 == 0 or k == fw_steps - 1):
                elapsed = time.perf_counter() - t0
                print(f"    [r{restart} k={k:4d}]  V={V:.6f}  "
                      f"fw_gap={fw_gap:.2e}  t={elapsed:.1f}s", flush=True)

            if fw_gap < fw_tol:
                if verbose:
                    elapsed = time.perf_counter() - t0
                    print(f"    [r{restart} k={k:4d}]  converged  "
                          f"fw_gap={fw_gap:.2e} < {fw_tol:.0e}  t={elapsed:.1f}s",
                          flush=True)
                break

    # Final evaluation at best rho
    V_final, _ = _variance_and_grad_fw(best_rho, pcm1, effects1, obs, obs_flat, N)
    if V_final > best_V:
        best_V = V_final
    t_solve = time.perf_counter() - t0

    result = dict(
        v_opt=best_V, rho_opt=best_rho, history=history, t_solve=t_solve,
        v_can=float('nan'), rho_can=None, status_can='—', t_can=0.0,
        v_min=float('nan'), t_min=0.0,
    )

    if compute_vcan:
        t1 = time.perf_counter()
        v_can, rho_can, status_can = _compute_vcan_kron(
            effects1, pcm1, obs, obs_flat, N, backend=backend)
        result.update(v_can=v_can, rho_can=rho_can, status_can=status_can,
                      t_can=time.perf_counter() - t1)

    if compute_vmin:
        t1 = time.perf_counter()
        v_min = _compute_vmin_kron(
            effects1, pcm1, obs, obs_flat, N, n_restarts=n_restarts_vmin)
        result.update(v_min=v_min, t_min=time.perf_counter() - t1)

    return result


# =============================================================================
# Section 10 — CLI argument parsing and dispatch
# =============================================================================

def _build_parser():
    """Build and return the argument parser."""
    ap = argparse.ArgumentParser(
        description=(
            'shadows.py — Minimax variance for classical shadow tomography.\n'
            'Computes V* = max_rho { b^T W(rho)^{-1} b - Tr(O rho)^2 }.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    ap.add_argument(
        '--solver', required=True, choices=['sdp', 'kron', 'fw'],
        help='Solver: sdp (CVXPY, N<=5), kron (MOSEK Fusion, N<=8), fw (Frank-Wolfe, N>=10).',
    )
    ap.add_argument(
        '--N', type=int, default=3,
        help='Number of qubits (default 3).',
    )
    ap.add_argument(
        '--max-N', type=int, default=None,
        help='If set, run N = N..max-N (sweep; kron and fw only).',
    )
    ap.add_argument(
        '--povm', type=str, default='xz',
        choices=['xz', 'xy', 'yz', 'sic', 'pauli6'],
        help='Named single-qubit POVM (default xz). Ignored if --povm-file is given.',
    )
    ap.add_argument(
        '--povm-file', type=str, default=None,
        help='Path to .npy file with custom effects array of shape (n, d, d) complex.',
    )
    ap.add_argument(
        '--obs', type=str, default='sum_local',
        choices=['sum_local', 'product_pure'],
        help='Observable (default sum_local). Ignored if --obs-file is given.',
    )
    ap.add_argument(
        '--obs-file', type=str, default=None,
        help='Path to .npy file with custom observable array of shape (d, d) complex.',
    )
    ap.add_argument(
        '--theta', type=float, default=0.0,
        help='Observable angle theta in radians (default 0.0).',
    )
    ap.add_argument(
        '--backend', type=str, default='CLARABEL',
        choices=['CLARABEL', 'MOSEK'],
        help='CVXPY backend for --solver sdp (default CLARABEL, no licence needed).',
    )
    ap.add_argument(
        '--n-restarts', type=int, default=20,
        help='L-BFGS-B restarts for V_min (sdp solver, default 20).',
    )
    ap.add_argument(
        '--fw-steps', type=int, default=300,
        help='Frank-Wolfe steps per restart (fw solver, default 300).',
    )
    ap.add_argument(
        '--fw-restarts', type=int, default=3,
        help='Number of Frank-Wolfe restarts (fw solver, default 3).',
    )
    ap.add_argument(
        '--fw-tol', type=float, default=1e-4,
        help='Early-stop tolerance on the FW duality gap (default 1e-4).',
    )
    ap.add_argument(
        '--no-vcan', action='store_true',
        help='Skip canonical worst-case variance V_can (kron/fw only; default: compute).',
    )
    ap.add_argument(
        '--vmin', action='store_true',
        help='Compute best-case variance V_min for kron/fw (default: skip; slow for N>=8).',
    )
    ap.add_argument(
        '--vmin-restarts', type=int, default=5,
        help='L-BFGS-B restarts for V_min with kron/fw (default 5).',
    )
    ap.add_argument(
        '--verbose', action='store_true',
        help='Print per-step output for kron/fw solvers.',
    )
    return ap


def _print_header(args, N_list, povm_label, obs_label, d, nz):
    """Print a formatted header with problem dimensions."""
    print('=' * 65)
    print('  shadows.py  |  Minimax Variance for Classical Shadows')
    print('=' * 65)
    print(f'  solver    : {args.solver}')
    print(f'  POVM      : {povm_label}')
    print(f'  obs       : {obs_label}  (theta={args.theta:.4f})')
    print(f'  N         : {N_list}')
    print(f'  d = 2^N   : {d}')
    print(f'  nz        : {nz}')
    print('=' * 65)


def main():
    """Entry point: parse arguments and dispatch to the selected solver."""
    ap = _build_parser()
    args = ap.parse_args()

    # -------------------------------------------------------------------------
    # Determine POVM effects
    # -------------------------------------------------------------------------
    if args.povm_file is not None:
        effects_raw = np.load(args.povm_file).astype(complex)
        if effects_raw.ndim != 3 or effects_raw.shape[1] != effects_raw.shape[2]:
            ap.error(f'--povm-file: expected shape (n, d, d), got {effects_raw.shape}')
        povm_label = f'file:{args.povm_file}'
        is_product_povm = False
        effects_1q = None
        pcm1 = None
        bm1 = None
    else:
        effects_1q = get_1q_effects(args.povm)
        povm_label = args.povm
        is_product_povm = True
        pcm1, bm1 = build_1q_basis(effects_1q)
        effects_raw = None   # will be built per-N as needed

    # -------------------------------------------------------------------------
    # Validate solver compatibility
    # -------------------------------------------------------------------------
    if args.solver in ('kron', 'fw') and not is_product_povm:
        ap.error(f'--solver {args.solver} requires a product POVM. '
                 'Use a named --povm, not --povm-file.')

    if args.solver == 'fw' and not ENABLE_FW:
        raise NotImplementedError(
            "Frank-Wolfe solver is disabled (ENABLE_FW = False at top of file)."
        )

    # -------------------------------------------------------------------------
    # Determine N range
    # -------------------------------------------------------------------------
    N_min = args.N
    N_max = args.max_N if args.max_N is not None else args.N
    if N_max < N_min:
        ap.error('--max-N must be >= --N')
    N_list = list(range(N_min, N_max + 1))

    # For header display, use the first N
    N0 = N_list[0]
    d0 = 2 ** N0

    # -------------------------------------------------------------------------
    # Determine observable name for display
    # -------------------------------------------------------------------------
    if args.obs_file is not None:
        obs_label = f'file:{args.obs_file}'
    else:
        obs_label = args.obs

    # Compute nz for display (use N0 and single-qubit basis if product POVM)
    if is_product_povm:
        r = pcm1.shape[1]
        nz0 = r ** N0
    else:
        # For the general case we don't know nz until we compute it
        nz0 = '?'

    _print_header(args, N_list, povm_label, obs_label, d0, nz0)

    # -------------------------------------------------------------------------
    # Dispatch
    # -------------------------------------------------------------------------
    if args.solver == 'sdp':
        _dispatch_sdp(args, N_list, effects_raw, effects_1q, is_product_povm)

    elif args.solver == 'kron':
        _dispatch_kron(args, N_list, effects_1q, pcm1, bm1)

    elif args.solver == 'fw':
        _dispatch_fw(args, N_list, effects_1q, pcm1, bm1)


def _build_obs_for_N(args, N):
    """
    Build the observable matrix for a given N.

    Returns (obs, obs_label_str).
    """
    d = 2 ** N
    if args.obs_file is not None:
        obs = np.load(args.obs_file).astype(complex)
        if obs.shape != (d, d):
            raise ValueError(
                f'--obs-file: expected ({d},{d}) array for N={N}, '
                f'got {obs.shape}.'
            )
        return obs
    if args.obs == 'sum_local':
        return make_sum_local_obs(args.theta, N)
    if args.obs == 'product_pure':
        return make_product_pure_obs(args.theta, N)
    raise ValueError(f"Unknown observable '{args.obs}'.")


def _dispatch_sdp(args, N_list, effects_raw_global, effects_1q, is_product_povm):
    """
    Dispatch to the SDP solver for each N in N_list.

    For product POVMs, materialises the full N-qubit effects array (fine for N<=5).
    For custom POVMs, uses the loaded effects_raw_global (single N only).
    """
    for N in N_list:
        d = 2 ** N
        print(f'\n--- N={N} ---', flush=True)

        if is_product_povm:
            effects = build_product_effects(effects_1q, N)
        else:
            effects = effects_raw_global
            if effects.shape[1] != d:
                raise ValueError(
                    f'--povm-file effects have d={effects.shape[1]}, '
                    f'but N={N} requires d={d}. '
                    'Use a matching --povm-file or set --N appropriately.'
                )

        pcm, bm = build_povm_basis(effects)
        nz = pcm.shape[1]
        n = effects.shape[0]
        print(f'  d={d}  n_effects={n}  nz={nz}', flush=True)

        obs = _build_obs_for_N(args, N)
        obs_flat = flatten_obs_general(obs, bm)

        # Check estimability: if obs is not in the POVM subspace, obs_flat ≈ 0
        # and the BLUE variance is infinite (no unbiased linear estimator exists).
        obs_norm_sq  = float(np.dot(_herm_vec(obs), _herm_vec(obs)))
        proj_norm_sq = float(np.dot(obs_flat, obs_flat))
        residual = np.sqrt(max(0.0, obs_norm_sq - proj_norm_sq))
        if obs_norm_sq > 0 and residual / np.sqrt(obs_norm_sq) > 1e-4:
            print(f'  WARNING: observable has out-of-subspace residual '
                  f'{residual / np.sqrt(obs_norm_sq):.2e} — not estimable with '
                  f'this POVM.  V* = inf.')
            continue

        result = run_sdp(
            effects, pcm, obs, obs_flat,
            backend=args.backend,
            n_restarts=args.n_restarts,
        )

        print(f'  V*     = {result["v_opt"]:.8f}   [{result["status_opt"]}]  '
              f'({result["t_opt"]:.2f}s)')
        print(f'  V_can  = {result["v_can"]:.8f}   [{result["status_can"]}]  '
              f'({result["t_can"]:.2f}s)')
        print(f'  V_min  = {result["v_min"]:.8f}   ({result["t_min"]:.2f}s, '
              f'{args.n_restarts} restarts)')
        if not (np.isnan(result["v_opt"]) or np.isnan(result["v_can"])):
            ratio = result["v_can"] / result["v_opt"] if result["v_opt"] > 1e-12 else float('nan')
            print(f'  V_can / V*  = {ratio:.4f}')

    print()


def _print_rho_info(rho, label='rho*'):
    """Print eigenvalues of a density matrix (compact summary of its state)."""
    if rho is None:
        return
    try:
        rho_real = np.real(rho) if np.max(np.abs(np.imag(rho))) < 1e-8 else rho
        evals = np.sort(np.real(np.linalg.eigvalsh(rho_real)))[::-1]
        top = evals[evals > 1e-6]
        print(f'  {label} eigenvalues: [{", ".join(f"{v:.4f}" for v in top[:6])}]'
              + (' ...' if len(top) > 6 else ''))
    except Exception:
        pass


def _dispatch_kron(args, N_list, effects_1q, pcm1, bm1):
    """Dispatch to the MOSEK Fusion Kronecker SDP solver."""
    obs_fn_name = args.obs if args.obs_file is None else None
    if obs_fn_name is None:
        raise ValueError('--obs-file is not supported with --solver kron. '
                         'Use --obs sum_local or --obs product_pure.')

    compute_vcan = not args.no_vcan
    compute_vmin = args.vmin
    if compute_vmin and args.N >= 8:
        print('  NOTE: --vmin at N>=8 can take several minutes per qubit '
              '(use --vmin-restarts to control).')

    print(flush=True)
    try:
        results = run_kron(
            N_list, obs_fn_name, args.theta,
            effects_1q, pcm1, bm1,
            verbose=args.verbose,
            compute_vcan=compute_vcan,
            compute_vmin=compute_vmin,
            n_restarts_vmin=args.vmin_restarts,
            backend=args.backend,
        )
    except ImportError as e:
        raise SystemExit(f"ERROR: {e}")

    for r in results:
        N = r['N']
        print(f'\n--- N={N} (summary) ---')
        print(f'  V*      = {r["v_opt"]:.8f}   [{r["status"]}]  '
              f'(build {r["t_build"]:.2f}s  solve {r["t_solve"]:.2f}s)')
        _print_rho_info(r['rho_opt'], 'rho*')
        if compute_vcan and not np.isnan(r['v_can']):
            ratio = r['v_can'] / r['v_opt'] if r['v_opt'] > 1e-12 else float('nan')
            print(f'  V_can   = {r["v_can"]:.8f}   [{r["status_can"]}]  '
                  f'({r["t_can"]:.2f}s)   V_can/V* = {ratio:.4f}')
            _print_rho_info(r['rho_can'], 'rho_can')
        if compute_vmin and not np.isnan(r['v_min']):
            print(f'  V_min   = {r["v_min"]:.8f}   ({r["t_min"]:.1f}s, '
                  f'{args.vmin_restarts} restarts)')

    if len(results) > 1:
        print('\n' + '=' * 65)
        header = f'  {"N":>3}  {"V*":>14}  {"t_solve":>9}'
        if compute_vcan:
            header += f'  {"V_can":>14}  {"V_can/V*":>9}'
        if compute_vmin:
            header += f'  {"V_min":>12}'
        print(header)
        print('  ' + '-' * (len(header) - 2))
        for r in results:
            ratio = (r['v_can'] / r['v_opt']
                     if compute_vcan and r['v_opt'] > 1e-12 else float('nan'))
            line = (f'  {r["N"]:>3}  {r["v_opt"]:>14.8f}  '
                    f'{r["t_solve"]:>8.2f}s')
            if compute_vcan:
                vcan_str = f'{r["v_can"]:>14.8f}' if not np.isnan(r['v_can']) else f'{"—":>14}'
                line += f'  {vcan_str}  {ratio:>9.4f}'
            if compute_vmin:
                vmin_str = f'{r["v_min"]:>12.6f}' if not np.isnan(r['v_min']) else f'{"—":>12}'
                line += f'  {vmin_str}'
            print(line)
        print('=' * 65)
    print()


def _dispatch_fw(args, N_list, effects_1q, pcm1, bm1):
    """Dispatch to the Frank-Wolfe solver."""
    compute_vcan = not args.no_vcan
    compute_vmin = args.vmin
    if compute_vmin and args.N >= 9:
        print('  NOTE: --vmin at N>=9 can take many minutes per qubit.')

    results = []

    for N in N_list:
        print(f'\n--- N={N} ---', flush=True)
        d = 2 ** N
        r = pcm1.shape[1]
        nz = r ** N
        # Dynamic default: scale steps with N so larger systems get enough iterations.
        # User-supplied --fw-steps overrides this only if it exceeds the dynamic value.
        fw_steps_n = max(args.fw_steps, 100 * N)
        print(f'  d={d}  nz={nz}  fw_steps={fw_steps_n}x{args.fw_restarts}',
              flush=True)

        obs = _build_obs_for_N(args, N)
        obs_flat, residual = obs_to_flat(obs, bm1, N)
        if residual > 1e-6:
            print(f'  WARNING: observable residual={residual:.2e} — '
                  'may not be estimable with this POVM. V* = inf.')
            results.append(dict(N=N, v_opt=float('inf'), t_solve=0.0,
                                v_can=float('nan'), v_min=float('nan')))
            continue

        res = run_fw(
            N, obs, obs_flat, effects_1q, pcm1,
            fw_steps=fw_steps_n,
            fw_restarts=args.fw_restarts,
            verbose=args.verbose,
            fw_tol=args.fw_tol,
            compute_vcan=compute_vcan,
            compute_vmin=compute_vmin,
            n_restarts_vmin=args.vmin_restarts,
            backend=args.backend,
        )

        print(f'  V* (approx) = {res["v_opt"]:.6f}   t_solve={res["t_solve"]:.1f}s')
        _print_rho_info(res['rho_opt'], 'rho*')
        if compute_vcan and not np.isnan(res['v_can']):
            ratio = res['v_can'] / res['v_opt'] if res['v_opt'] > 1e-12 else float('nan')
            print(f'  V_can       = {res["v_can"]:.6f}   [{res["status_can"]}]  '
                  f'({res["t_can"]:.2f}s)   V_can/V* = {ratio:.4f}')
            _print_rho_info(res['rho_can'], 'rho_can')
        if compute_vmin and not np.isnan(res['v_min']):
            print(f'  V_min       = {res["v_min"]:.6f}   ({res["t_min"]:.1f}s, '
                  f'{args.vmin_restarts} restarts)')

        results.append(dict(N=N, v_opt=res['v_opt'], t_solve=res['t_solve'],
                            v_can=res['v_can'], v_min=res['v_min']))

    if len(results) > 1:
        print('\n' + '=' * 65)
        header = f'  {"N":>3}  {"V* (approx)":>14}  {"t_solve":>9}'
        if compute_vcan:
            header += f'  {"V_can":>12}  {"V_can/V*":>9}'
        if compute_vmin:
            header += f'  {"V_min":>12}'
        print(header)
        print('  ' + '-' * (len(header) - 2))
        for r in results:
            ratio = (r['v_can'] / r['v_opt']
                     if compute_vcan and r['v_opt'] > 1e-12 else float('nan'))
            line = f'  {r["N"]:>3}  {r["v_opt"]:>14.6f}  {r["t_solve"]:>8.1f}s'
            if compute_vcan:
                vcan_str = f'{r["v_can"]:>12.6f}' if not np.isnan(r['v_can']) else f'{"—":>12}'
                ratio_str = f'{ratio:>9.4f}' if not np.isnan(ratio) else f'{"—":>9}'
                line += f'  {vcan_str}  {ratio_str}'
            if compute_vmin:
                vmin_str = f'{r["v_min"]:>12.6f}' if not np.isnan(r['v_min']) else f'{"—":>12}'
                line += f'  {vmin_str}'
            print(line)
        print('=' * 65)
    print()


if __name__ == '__main__':
    main()
