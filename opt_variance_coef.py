# JAX PORT of opt_variance_coef.py
# Changes:
# - Replaced SciPy/Nelder–Mead with a tiny Adam optimizer (in-file) to stay JAX-native.
# - change from float64 to float32 


import jax
import jax.numpy as jnp
import jax.scipy as jsp

import states_functions as sf  # see note below on import names

# NOTE: If you place this file as jax/opt_variance_coef.py alongside
# jax/states_functions.py, import as:
#   import jax.states_functions as sf
# Adjust to your folder naming (e.g., from . import states_functions as sf).

# Functions for the construction and optimisation of the optimal variance of a target observable given a specific POVM
# Requires "states_function" module for some optimised functions
## variance_pc:               returns the variance given a set of coefficients and probability distribution
## variance_coef_state:       returns the variance given a set of coefficients and fixed state
## variance_coef_frevars:     analogue to previous, but construct state from free real variables (specific for optimisation)
## nnz_probs:                 given a fixed state, returns the expected probability distribution with a slight variation (<0.1%) to guarantee there are no zero probabilities
## opt_Q_inverse:             returns the inverse of the matrix Q = R.T @ P^{-1} @ R 
## opt_invmat_state:          given a target observable returns the optimal estimator matrix  for a fixed state
## opt_coef_state:            given a target observable returns the optimal coefficients for a fixed state
## opt_sn_state:              given a target observable returns the optimal shadow norm for a fixed state
## var_state_optimisation:    receives as input the free variables, returns the optimal *variance* (relies on opt_sn_state)
## variance_optimisation:     handles the optimisation of the variance for given target observable, also returns maximal state and optimal coefficients
## fix_coef_var_optimisation: optimisation of variance for fixed set of coefficients (therefore maximisation on state)

def variance_pc(probs, coefs):
    # variance from choice of coefficients and probability distribution
    c2 = jnp.conj(coefs)*coefs
    return probs@c2 - jnp.real((probs@coefs))**2

                ##-----##

##
def variance_coef_state(state, povm_mat, coefs, basis_mat):
    # variance from choice of coefficients and fixed state
    # probability distribution is obtained directly from the state:
    probs = nnz_probs(povm_mat, state, basis_mat)
    return variance_pc(probs, coefs)

                ##-----##
    
def variance_coef_freevars(x, povm_mat, basis_mat, coefs):
    # *negative variance* from choice of coefficients and free variables (specific for fix_coef_var_optimisation)
    # (negativity imposed to turn concave function into convex for minimisation)
    state = sf.flat_state_from_mat(x, basis_mat)  # adapts free variables into a density matrix (in proper subspace)
    probs = nnz_probs(povm_mat, state, basis_mat) # returns probability distribution given the reconstructed state
    return -jnp.real(variance_pc(probs, coefs))   # real part imposed to avoid optimisation problems

                ##-----##

def nnz_probs(povm_mat, flat_rho, basis_mat):
    # additional change of basis, to ensure probabilities are always real
    probs = povm_mat @ jnp.conj(basis_mat.transpose())@ basis_mat @ flat_rho 
    # raise the floor; 1e-12 is too small for the inverse below
    eps = 1e-6
    probs = jnp.clip(probs.real, eps, None)
    probs = probs / jnp.sum(probs)
    return probs

                ##-----##

def opt_Q_inverse(povm_mat, probs):
    # stole this part from following function since it has its own role elsewhere
    povm_mat = jnp.asarray(povm_mat, dtype=jnp.float32)
    probs    = jnp.asarray(probs,    dtype=jnp.float32)

    # Clamp probabilities to avoid huge weights
    #eps = 1e-6
    #probs = jnp.clip(probs, eps, None)
    # assume all probabilities have already been properly clamped

    inv_d = jnp.diag(1.0 / probs)

    # Q = P^T D^{-1} P
    Q = povm_mat.T @ inv_d @ povm_mat

    # Scale-aware ridge: lambda is a small fraction of ||A||
    # cheap norm
    scale = jnp.linalg.norm(Q, ord=jnp.inf)  # max row-sum, ~max scale in A
    # if Q is almost zero, fall back to 1.0 to avoid NaNs
    scale = jnp.where(scale > 0, scale, 1.0)

    eps_reg = 1e-8  # dimensionless, relative to scale
    lam = eps_reg * scale

    Q_reg = Q + lam * jnp.eye(Q.shape[0], dtype=Q.dtype)

    I = jnp.eye(Q.shape[0], dtype=Q.dtype)
    return jnp.linalg.solve(Q_reg, I)

            ##-----##
    
def opt_invmat_state(povm_mat, probs):
    povm_mat = jnp.asarray(povm_mat, dtype=jnp.float32)
    probs    = jnp.asarray(probs,    dtype=jnp.float32)
    inv_d = jnp.diag(1.0 / probs)
    
    Qinv = opt_Q_inverse(povm_mat, probs)
    lmat = inv_d @ povm_mat @ Qinv
    return lmat

                ##-----##

def opt_coef_state(povm_mat, flat_obs, flat_rho, basis_mat):
    # optimal coefficients for the variance (and shadow norm) for a set of probabilities (fixed state)
    probs = nnz_probs(povm_mat, flat_rho, basis_mat)
    lmat  = opt_invmat_state(povm_mat, probs)
    return lmat @ flat_obs

                ##-----##

def opt_sn_state(povm_mat, flat_obs, flat_rho, basis_mat):
    # optimal shadow norm (first term in variance) given an observable and a particular state
    # uses previous functions for calls
    probs = nnz_probs(povm_mat, flat_rho, basis_mat)
    coefs = opt_coef_state(povm_mat, flat_obs, flat_rho, basis_mat)
    dmat  = jnp.diag(probs)
    return jnp.real(jnp.conj(coefs) @ dmat @ coefs)  # always >= 0

                ##-----##

def var_state_optimisation(x, povm_mat, basis_mat, flat_obs, nl_flag):

    flat_rho = sf.flat_state_from_mat(x, basis_mat) # adapts free variables into a density matrix (in proper subspace)
    probs = nnz_probs(povm_mat, flat_rho, basis_mat)
    '''
    # then there is an alternative expression of the variance (which requires less matrix multiplications) 
    if jnp.count_nonzero(jnp.imag(povm_mat)) == 0 : # In case basis is Hermitian (or, simply, all entries of the coefmat real)
        qsingle = opt_Q_inverse(povm_mat, probs)
        
        # non-linear adaptation: takes tensor of state-dependent inverse coefficient matrix and of probabilities
        # this adaptation to guarantee that the estimators constructed respect the tensor nature to extend the non-local property 
        if nl_flag > 1: # nl_flag represents the *number of times* tensor needs to be taken
            Q = tensor_same(qsingle, nl_flag)
            rho_tens = tensor_same(flat_rho, nl_flag)
            ev = rho_tens@flat_obs
        else:
            # standard expression
            Q = qsingle
            ev = flat_rho @ flat_obs # check

        var = jnp.real(jnp.conj(flat_obs) @ Q @ flat_obs) - jnp.real(ev)**2

    #----------------------------------------------------#
    
    # general expression of variance (always works, simply requires more matrix multiplications)
    else:
    '''      
    coefs = opt_coef_state(povm_mat, flat_obs, flat_rho, basis_mat)
    invmat_opt = opt_invmat_state(povm_mat, probs)
    #-----#
    # non-linear adaptation
    if nl_flag > 1: # nl_flag represents the *number of times* tensor needs to be taken
        L = tensor_same(invmat_opt, nl_flag)
        p = tensor_same(probs, nl_flag)
        rho_tens = tensor_same(flat_rho, nl_flag)
        ev = rho_tens@flat_obs
    else:
        # standard expression
        L = invmat_opt
        p = probs
        ev = flat_rho @ flat_obs # check
        
    opt_coefs = L @ flat_obs
    oc2 = jnp.conj(opt_coefs)*opt_coefs
    
    var = opt_sn_state(povm_mat, flat_obs, flat_rho, basis_mat) - jnp.real(ev)**2

    return var # always defined *positive*
    
                ##-----##2
    
# -------- JAX: lightweight Adam to replace SciPy --------

def _adam_minimize(fun, x0, steps=500, lr=5e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    valgrad = jax.value_and_grad(fun)
    # ensure everything is real (float32) to avoid complex promotions
    x0 = jnp.asarray(x0, dtype=jnp.float32)
    m  = jnp.zeros_like(x0)
    v  = jnp.zeros_like(x0)

    def step(carry, t):
        x, m, v = carry
        val, g = valgrad(x)
        g = jnp.real(g)  # discard any tiny imag parts from complex pathways

        # cast scalars to x's dtype to avoid dtype promotion
        lr_t    = jnp.asarray(lr,    dtype=x.dtype)
        beta1_t = jnp.asarray(beta1, dtype=x.dtype)
        beta2_t = jnp.asarray(beta2, dtype=x.dtype)
        eps_t   = jnp.asarray(eps,   dtype=x.dtype)

        m = beta1_t * m + (1.0 - beta1_t) * g
        v = beta2_t * v + (1.0 - beta2_t) * (g * g)
        t1 = t + 1
        mhat = m / (1.0 - beta1_t ** t1)
        vhat = v / (1.0 - beta2_t ** t1)
        x = x - lr_t * mhat / (jnp.sqrt(vhat) + eps_t)
        return (x, m, v), val

    (x_final, _, _), vals = jax.lax.scan(step, (x0, m, v), jnp.arange(steps))
    return x_final, vals[-1]

# --------------------------------------------------------------------

def variance_optimisation(povm_cm, basis_m, observable, nl_flag=1):
    # the real heart of the module, where the magic actually happens
    # takes as input - the POVM coefficient matrix
    #                - the proper basis matrix
    #                - the target observable
    #                - the locality flag (how many times should state be tensored to estimate a non-linear property)
    
    d = len(observable)  # this is a matrix, so this is dimension of *vector* space
    D = d**2
    flatobs = sf.flatten_in_basis(observable, basis_m)
    
    x0 = jnp.ones((D,), dtype=jnp.float32) / D

    # JAX: replace SciPy minimize with Adam on the same target
    loss = lambda x: - var_state_optimisation(x, povm_cm, basis_m, flatobs, nl_flag) # enforce convexity of an otherwise positive-definite concave function
    loss = jax.jit(loss)
    xs, neg_var = _adam_minimize(loss, x0, steps=2000, lr=5e-3)

    flat_rhos = sf.flat_state_from_mat(xs, basis_m) # optimal state
    ocs  = opt_coef_state(povm_cm, flatobs, flat_rhos, basis_m)
    rhos = (basis_m @ flat_rhos).reshape((d, d))
    var  = -neg_var
    
    return [jnp.real(var), rhos, ocs]

                ##-----##

def fix_coef_var_optimisation(povm_cm, basis_m, coefs):
    # given an already valid set of coefficients, returns the maximal variance for that particular decomposition
    # takes as input - the POVM coefficient matrix
    #                - the proper basis matrix
    #                - the coefficients chosen (these contain information about the target observable)
    
    D = max(basis_m.shape)  # dimension of complete HS space (while min(basis_m.shape) is the dimension of the subspace spanned by the POVM
    d = int(jnp.sqrt(D))
    
    x0 = jnp.ones((D,), dtype=jnp.float32) / D

    def loss(x):
        return jnp.real(variance_coef_freevars(x, povm_cm, basis_m, coefs))

    loss = jax.jit(loss)
    xs, neg_var = _adam_minimize(loss, x0, steps=2000, lr=5e-3)

    flat_rhos = sf.flat_state_from_mat(xs, basis_m) # optimal state
    rhos = (basis_m @ flat_rhos).reshape((d, d))
    var  = -neg_var
    
    return [jnp.real(var), rhos]

                ##-----##

# --------------------------------------------------------------------

# as a quantification of maximal upper bound of a fixed POVM scheme,
# we consider the minimal maximum eigenvalue of the variance operator

# I thought there was a smarter parametrization, unfortunately I was wrong
    
def _max_eig_coef_mat(povm_mat, basis_mat, flat_rho):
    # Estimates the maximal eigenvalue of the variance operator
    # (this could be largely improved since it admits SDP expression)

    # dependence on variable x
    probs = nnz_probs(povm_mat, flat_rho, basis_mat)
    Q_inv = opt_Q_inverse(povm_mat, probs);
    Var_op = Q_inv - jnp.outer(flat_rho,flat_rho) # we save on computation by expressing the matrix directly in terms of the variable
    
    eigenvalues = jnp.real(jnp.linalg.eigvals(Var_op)) 
    # real casting to eliminate imaginary part, since eigenvalues are guaranteed to be real positive

    return jnp.sort(eigenvalues)[-1] # we're looking for the largest available eigenvalue


def max_povm_eig_minimisation(povm_mat, basis_m, n_steps_arg=2000):
    
    D = max(basis_m.shape)  # dimension of complete HS space (while min(basis_m.shape) is the dimension of the subspace spanned by the POVM
    d = int(jnp.sqrt(D))    
    x0 = jnp.ones((D,), dtype=jnp.float32) / D

    povm_mat = jnp.asarray(jnp.real(povm_mat), dtype=jnp.float32) # real casting (it should already be real, by definition)

    loss = lambda x: _max_eig_coef_mat(povm_mat, basis_m, sf.flat_state_from_mat(x, basis_m)) 
    loss = jax.jit(loss)
    xs, mm_lambda = _adam_minimize(loss, x0, steps=n_steps_arg, lr=5e-3)

    flat_rhos = sf.flat_state_from_mat(xs, basis_m) # optimal state
    rhos = (basis_m @ flat_rhos).reshape((d, d))
    
    
    return [mm_lambda, rhos]

                ##-----##
