# sdp/solve_minimax_pauli.py
#
# Full minimax SDP for the worst-case variance of a POVM estimator:
#
#   V* = max_rho  V(rho)  =  max_rho  min_c  Var(c, rho)
#
# Derivation sketch
# -----------------
# For fixed rho, the BLUE gives:
#   V(rho) = shadow_norm(rho) - [Tr(O rho)]^2
#           = b^T W(rho)^{-1} b  -  e(rho)^2
#
# where  W(rho) = P^T D(rho)^{-1} P,  e(rho) = Tr(O rho),
#        b = flatten_in_basis(O, bm)  (nz-vector),
#        P = pcm  (n x nz POVM coefficient matrix),
#        D(rho) = diag(p_1(rho),...,p_n(rho)).
#
# Variational identity (Legendre):
#   b^T W^{-1} b = max_y { 2 b^T y  -  y^T W y }
#                = max_y { 2 b^T y  -  sum_i (Py)_i^2 / p_i }
#
# Schur complement: (Py)_i^2 / p_i <= t_i  <=>  [[t_i, (Py)_i],[(Py)_i, p_i]] >=0
# Schur complement: e^2 <= s              <=>  [[s, e],[e, 1]] >= 0
#
# Full minimax SDP (maximise over rho, y, t_1..n, s):
#
#   max   2 b^T y  -  sum_i t_i  -  s
#   s.t.  [[t_i, (Py)_i], [(Py)_i, p_i(rho)]] >= 0   for i=1..n
#         [[s, e(rho)], [e(rho), 1]]            >= 0
#         rho >= 0,  Tr(rho) = 1
#
# All constraints are linear in (rho, y, t, s) => valid SDP.
#
# Usage:
#   python sdp/solve_minimax.py --N 1 --theta 0.0
#   python sdp/solve_minimax.py --N 2 --theta 0.785

import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import cvxpy as cp

#import jax
#jax.config.update("jax_enable_x64", True)

os.environ.setdefault("STATE_CONSTRAINT", "full")

### -- JAX (NW) version -- ###
import povm_functions as pf
import states_functions as sf
import opt_variance_coef as ocf

### --- Numpy version --- ###
#import povm_functions_alt as pf
#import states_functions as sf
#import opt_var_alt as ocf

# ---- arguments ----
parser = argparse.ArgumentParser()
parser.add_argument('--N',     type=int,   default=1)
parser.add_argument('--theta', type=float, default=0.0)
parser.add_argument('--no_adam', action='store_true',
                    help='skip Adam optimiser, compare SDP only against analytical lower bound')
args = parser.parse_args()

N     = args.N
theta = args.theta
phi   = 0.0
d_qb  = 2 # dimension of *qubit* (essential subsystem)
d     = d_qb**N # dimension of vector space

print(f"Full minimax SDP  |  N={N}, theta={theta:.4f}")
print("=" * 60)

# ---- build POVM and observable ----
single_povm = pf.pauli_povm_single()#'X', 'Z')
povm        = pf.tensor_same(single_povm, N)   # (n, d, d)
bm          = pf.hermitian_basis_mat(d) # defines already the basis matrx (to speeds things up by avoiding SVD)
pcm, bm     = pf.povm_coef_matrix(povm, bm)

X = np.array([[0, 1],[ 1, 0]])
Z = np.array([[1, 0],[ 0,-1]])
density = 5
for i in range(density):
    theta = i*np.pi/(2*density)
    print(f"  $\theta={theta}")
    
    single_obs  = np.cos(theta/2)*X + np.sin(theta/2)*Z
    if N == 1:
        obs = single_obs
    else:
        ## observable built as sum of local Pauli matrices, each on a different site
        obs = np.zeros((2**N,2**N))
        for i in range(N):
            d_b = 2**i       # dimension of identity *BEFORE* observable
            d_a = 2**(N-i-1) # dimension of identity *AFTER* observable
            t_obs = np.kron(np.kron(np.identity(d_b),single_obs),np.identity(d_a))
            obs  = obs + t_obs
    
    d   = obs.shape[0]
    n   = povm.shape[0]
    D   = d * d
    nz  = pcm.shape[1]
    
    print(f"  d={d}, n_effects={n}, subspace_dim={nz}")
    
    # real versions (imaginary parts are numerical noise for XZ POVM)
    pcm_np = np.real(np.array(pcm))           # (n, nz)
    bm_np  = np.real(np.array(bm))            # (D, nz)
    obs_np = np.array(obs, dtype=complex)     # (d, d)
    obs_flat = np.real(np.array(sf.flatten_in_basis(obs, bm)))  # (nz,)
    
    povm_np = [np.array(povm[i], dtype=complex) for i in range(n)]
    
    # ---- [2] Full minimax SDP ----
    print("\n Full minimax SDP...")
    
    rho_var = cp.Variable((d, d), hermitian=True, name='rho')
    y_var   = cp.Variable(nz,  name='y')
    t_vars  = [cp.Variable(name=f't{i}') for i in range(n)]
    s_var   = cp.Variable(name='s')
    
    # p_i(rho) = Tr(E_i rho)  [real, affine in rho_var]
    p_exprs = [cp.real(cp.trace(povm_np[i] @ rho_var)) for i in range(n)]
    
    # (Py)_i = pcm[i,:] @ y_var  [affine in y_var]
    py_exprs = [float(pcm_np[i, :]) @ y_var if nz == 1
                else pcm_np[i, :] @ y_var
                for i in range(n)]
    
    # e(rho) = Tr(O rho)  [real, affine in rho_var]
    e_expr = cp.real(cp.trace(obs_np @ rho_var))
    
    # objective: 2 b^T y - sum_i t_i - s
    obj = cp.Maximize(2.0 * obs_flat @ y_var - cp.sum(cp.hstack(t_vars)) - s_var)
    
    constraints = [
        rho_var >> 0,
        cp.real(cp.trace(rho_var)) == 1,
    ]
    
    # 2x2 PSD blocks for each effect (Schur: t_i p_i >= (Py)_i^2)
    for i in range(n):
        t_i  = cp.reshape(t_vars[i], (1, 1), order='C')
        py_i = cp.reshape(py_exprs[i], (1, 1), order='C')
        p_i  = cp.reshape(p_exprs[i], (1, 1), order='C')
        block = cp.bmat([[t_i, py_i], [py_i, p_i]])
        constraints.append(block >> 0)
    
    # 2x2 PSD block for squared expectation value (Schur: s >= e(rho)^2)
    e_m  = cp.reshape(e_expr, (1, 1), order='C')
    s_m  = cp.reshape(s_var,  (1, 1), order='C')
    one  = np.ones((1, 1))
    block_s = cp.bmat([[s_m, e_m], [e_m, one]])
    constraints.append(block_s >> 0)
    
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.CLARABEL)
    
    if prob.status not in ("optimal", "optimal_inaccurate"):
        print(f"    SDP solver status: {prob.status}")
        sys.exit(1)
    
    var_sdp  = float(prob.value)
    rho_sdp  = rho_var.value
    y_sdp    = y_var.value
    s_sdp    = float(s_var.value)
    e_sdp    = float(np.real(np.trace(obs_np @ rho_sdp)))
    
    print(f"    V* (SDP)    = {var_sdp:.8f}  [{prob.status}]")
    
    # manual verification at SDP solution
    shadow_sdp = float(2.0 * obs_flat @ y_sdp - sum(float(t_vars[i].value) for i in range(n)))
    print(f"    shadow norm = {shadow_sdp:.8f}")
    print(f"    e(rho*)^2   = {e_sdp**2:.8f}  (s = {s_sdp:.8f})")
    print(f"    2b^Ty - Σt - s  = {shadow_sdp - s_sdp:.8f}  (should match V*)")
    
    np.save(f'results/sdp_results/sdp_states/rho_test_pauli_{N}_{theta}', rho_sdp)
    flat_rho = sf.flatten_in_basis(rho_sdp,bm)
    flat_obs = sf.flatten_in_basis(obs,bm)
    opt_coefs = ocf.opt_coef_state(pcm, flat_obs, flat_rho, bm)
    np.save(f'results/sdp_results/sdp_coefs/oc_test_pauli_{N}_{theta}', opt_coefs)