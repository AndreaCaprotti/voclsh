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
# Section 1 — Single-qubit Pauli matrices and POVM
# =============================================================================

def hermitian_basis_mat (d):    
    ''' 
    Construction of Hermitian basis for the *full* Hilbert space 
    from the canonical vectors, where the *columns* represent the flattened matrices.

    Parameters
    ----------
    d         : int    total dimension of basis

    Returns
    -------
    basis : (d,d) float array where each collumn represents a basis element
    '''
    vecs = np.eye(d)

    herm_bm = np.zeros((d**2,d**2), dtype='complex') # Initialize the Hermitian basis matrix
    
    for i in range(d):
        for l in range(d):
            q = np.outer(vecs[i,:].T,vecs[l,:]) # Construct the *canonical* basis vector
            ind = d*i+l; # unique index
            # diagonal terms
            if (l == i) :
                herm_bm[ind] = q.reshape(-1)
            # since every off-diagonal term defines *two* different
            # combinations (symmetrised and anti-symmetrised), for
            # simplicity of keeping count we distinguish whether l<i or l>i
            # off-diagonal terms : symmetriesed term
            elif (l > i):
                sym = (q+q.T)                   # symmetrised terms (require normalisation)
                herm_bm[ind] = sym.reshape(-1)/np.sqrt(2)
            # off-diagonal terms: anti-symmetrised terms
            else:
                ant = 1j*(q-q.T)
                herm_bm[ind] = ant.reshape(-1)/np.sqrt(2)

    return herm_bm.T; # columns as flattened basis elements

def pauli_povm_single(*args):
    '''
    Returns the usual POVM of projectors of Pauli eigenstates
    since I've already written it multiple times, no reason to do the fancy-schwanzy generation
    
    Parameters
    ----------

    "X","Y","Z" (optional): indication of *two* of the Paulis identifies proper subspace

    Returns
    -------
    effects : (6, 2, 2) float array
    '''
    
    keyword_to_index = {
        "X" : 0,
        "Y" : 1,
        "Z" : 2,
    }
    
    pauli_povm = np.array([
                            [[0.5,     0.5],[     0.5,  0.5]], # X eigensates
                            [[0.5,    -0.5],[    -0.5,  0.5]],
                            [[0.5,  0.5*1j],[ -0.5*1j,  0.5]], # Y eigenstates
                            [[0.5, -0.5*1j],[  0.5*1j,  0.5]],
                            [[  1,       0],[       0,    0]], # Z eigenstates
                            [[  0,       0],[       0,    1]],
                          ])
    
    if len(args)<2:
        return pauli_povm/3 # anything with less than two values will simply return the full POVM
                            # (with proper normalisation to guarantee it sums to identity)
    elif len(args)==2:

        # selection of corresponding indices in case text is input
        inds = []
        for i in range(2):
            if isinstance(args[i], str):
                try:
                    ind = keyword_to_index[args[i]]
                except KeyError:
                    raise ValueError(f"Unknown keyword: {args[0]}")
            elif isinstance(args[i], int):
                ind = args[i]
            else:
                raise TypeError("Input must be a string keyword or an integer index")

            # appended one at the time (to avoid akward reshaping)
            inds.append(2*ind)
            inds.append(2*ind+1)
        
        return pauli_povm[inds]/2 # proper normalisation
    else:
        raise TypeError("Please indicate either the two indices for a plane POVM or nothing at all")


def build_nqubit_povm(N, plane_bool=False):
    """
    Build the N-qubit POVM as an array of effects.

    The N-qubit POVM is the tensor product:
        E_{i_1,...,i_N} = E_{i_1} ⊗ ··· ⊗ E_{i_N}
    The sum over all effects is the identity on (C^2)^{⊗N}: Σ E_i = I_{2^N}.

    It chooses either the full POVM or the reduced XZ POVM, 
    which guarantee an Hermitian basis and *real* parameters 
    (for simplified expression of variance optimization as SDP program)

    Parameters
    ----------
    N         : int    number of qubits
    plane_bool: bool   choice of full POVM or reduced XZ plane (for this particular problem)

    Returns
    -------
    effects : (6^N, 2^N, 2^N) float array
    """
    if plane_bool:
        E1 = pauli_povm_single("X","Z")                # (4, 2, 2)
        print('plane POVM')
    else:
        E1 = pauli_povm_single()
    
    effects = E1
    # Tensor product
    for _ in range(N - 1):    
        effects = np.array([np.kron(ea, eb)
                            for ea in effects for eb in E1])

    print (f'POVM built with {np.max(effects.shape)} total effects')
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
    if nz < D:
        bm = Vh[:nz].T # just to exclude floating point errors
    else:
        # if possible, the coefficient matrix is built in terms of Hemritian basis
        bm = hermitian_basis_mat(D)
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

def plane_product_projector(theta, N):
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


def sum_local_pauli(theta, N):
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
    X = np.array([[0., 1.], [1., 0.]])
    Z = np.array([[1., 0.], [0.,-1.]])
    sigma = np.cos(theta / 2) * X + np.sin(theta / 2) * Z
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

def optimal_coefficients(povm_mat, rho, basis_mat, obs_flat):
    """
    Compute optimal estimator coefficients c_opt = P^{-1} R (R^T P^{-1} R)^{-1} b.
    Taken from previous code

    Returns
    -------
    c_opt : (n,) float array
    """
    flat_rho = flatten_obs(rho, basis_mat)
    probs = povm_mat @ np.conj(basis_mat.transpose())@ basis_mat @ flat_rho 
    # raise the floor; 1e-12 is too small for the inverse below
    probs = np.clip(probs.real, 1e-6, None)
    probs = probs / np.sum(probs)

    inv_d = 1.0 / probs
    RP = povm_mat * inv_d[:,None] # reduces number of matrix multiplication
    # Q = P^T D^{-1} P
    Q = povm_mat.T @ RP

    # Scale-aware ridge: lambda is a small fraction of ||A||
    # cheap norm
    scale = np.linalg.norm(Q, ord=np.inf)  # max row-sum, ~max scale in A
    # if Q is almost zero, fall back to 1.0 to avoid NaNs
    scale = np.where(scale > 0, scale, 1.0)

    eps_reg = 1e-8  # dimensionless, relative to scale
    lam = eps_reg * scale

    Q_reg = Q + lam * np.eye(Q.shape[0], dtype=Q.dtype)

    coeff = np.linalg.solve(Q_reg, obs_flat)                 # (nz,)
    
    return np.diag(inv_d) @ povm_mat @ coeff           # (n,)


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

    pcm_r = np.real(pcm) # tecnically only works for real-valued examples, like the ones considered

    # Decision variables
    rho_var = cp.Variable((d, d), hermitian=True)                # density matrix ρ
    y_var   = cp.Variable(nz)                                    # dual variable y
    #t_vars  = cp.Variable()                                     # auxiliary t P(ρ) ≥ Ry 
    t_vars  = t_vars  = [cp.Variable() for _ in range(n)]
    s_var   = cp.Variable()                                      # auxiliary s ≥ e²

    
    
    # (Py)_i = pcm_r[i,:] @ y_var  [affine in y_var]
    
    
    # Affine functions of the decision variables
    # P(ρ) = \diag{ Tr(E_i ρ) }
    #p_exprs  = cp.diag(cp.hstack([cp.real(cp.trace(effects[i] @ rho_var)) for i in range(n)]))
    p_exprs  = [cp.real(cp.trace(effects[i] @ rho_var))
                for i in range(n)]

    # (Ry) = pcm_r y
    #ry_exprs = cp.hstack(pcm_r @ y_var)                            
    ry_exprs = [pcm_r[i, :] @ y_var for i in range(n)]

    # e(ρ) = Tr(O ρ)
    e_expr   = cp.real(cp.trace(obs @ rho_var))                  

    # Objective: 2 b^T y − t − s
    obj = cp.Maximize(
        2.0 * obs_flat @ y_var
        - cp.sum(cp.hstack(t_vars)) # t_vars
        - s_var
    )

    constraints = [
        rho_var >> 0,                                            # ρ ⪰ 0
        cp.real(cp.trace(rho_var)) == 1,                         # Tr(ρ) = 1
    ]
    '''
    Apparently, while on paper it would actually be better to consider a *single* collective constraint, therefore we also include the alternative
    # (n+1)×(n+1) *collective* Schur block for all measurement outcomes: t P(ρ) ≥ (Ry)(Ry)^T
    blk = cp.bmat([
        [cp.reshape(t_vars,   (1, 1), order='F'), cp.reshape(ry_exprs, (1,n), order='F')],
        [cp.reshape(ry_exprs, (n,1), order='F'), cp.reshape(p_exprs,  (n, n), order='F')],
    ])
    constraints.append(blk >> 0)
    '''
    # 2x2 PSD blocks for each effect (Schur: t_i p_i >= (Py)_i^2)
    for i in range(n):
        blk = cp.bmat([
            [cp.reshape(t_vars[i],   (1, 1), order = 'F'), 
             cp.reshape(ry_exprs[i], (1, 1), order = 'F')],
            [cp.reshape(ry_exprs[i], (1, 1), order = 'F'), 
             cp.reshape(p_exprs[i],  (1, 1), order = 'F')],
        ])
        constraints.append(blk >> 0)
    
    # 2×2 Schur block for squared expectation: s ≥ e(ρ)²
    blk_s = cp.bmat([
        [cp.reshape(s_var,   (1, 1), order='F'), cp.reshape(e_expr, (1, 1), order='F')],
        [cp.reshape(e_expr,  (1, 1), order='F'), np.ones((1, 1), order='F')],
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

def solve_fixcoef_sdp(effects, obs, c_can):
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
                [cp.reshape(s_var,  (1, 1), order='F'), cp.reshape(e_expr, (1, 1), order='F')],
                [cp.reshape(e_expr, (1, 1), order='F'), np.ones((1, 1), order='F')],
            ]) >> 0,
        ]
    )
    prob.solve(solver=cp.CLARABEL, verbose=False)

    v_can = float(prob.value) if prob.value is not None else float('nan')
    return v_can, rho_var.value, prob.status