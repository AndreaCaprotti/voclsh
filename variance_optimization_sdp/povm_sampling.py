#!/usr/bin/env python
# coding: utf-8

# # State sampling following a POVM
# The basis of the simulation: uses the expected sample size, given from the maximal variance of the family of observables considered, to simulate the sampling of a particular POVM from a randomly generated state

# In[1]:


import numpy as np
import scipy as sc
from scipy import io

import time
import os
import argparse
import json

# homebrewed modules for the actual variance optimisation and handling of different functions
import voclsh as vo 
#import povm_functions as pf      # POVM generation and handling related functions

import qfunk as qf
import qfunk.generator as gen


# ## Sampling functions
# Here we have some very simple functions which sample a given distribution and return the list of sampled indices of the corresponding outcome. Then other functions aggregate these results to return 
# - observed frequencies
# - progerssive list of outcomes (coefficients)
# - progressive average

# In[6]:


# samples n_samples times a given distribution
def sample_distribution (prob_dist, n_samples):
    n_outcomes = len(prob_dist)

    samples = rng.random(n_samples)

    interval_array = np.zeros(n_outcomes)
    # builds an array of intervals of each section of the probability distribution
    interval_array[0] = prob_dist[0]
    for i in range(1,len(prob_dist)):
        interval_array[i] = prob_dist[i]+interval_array[i-1]
    interval_array[-1] = 1. # this is just to ensure we don't have edge cases where sum(p) isn't exactly 1

    return np.asarray([np.where(interval_array >= s)[0][0] for s in samples])


# In[7]:


# returns the relative frequencies of an array of sampled outcomes
def relative_frequencies(sample_index, n_outcomes):

    return np.asarray([len(np.where(sample_index==(i))[0])/len(sample_index) for i in range(n_outcomes)])#,dtype=np.float)



# In[8]:


# list of outcomes - given a set of coefficients, returns the corresponding outcome to each measurement and progressive average
def outcome_list (sample_index, coef_list):
    franco = len(sample_index)
    result_list = np.zeros(franco)
    prog_avg    = np.zeros(franco)
    prog_var    = np.zeros(franco)

    for i in range(franco):
        ind = sample_index[i]
        result_list[i] = np.real(coef_list[ind]) # is reality overload eccessive?

        if i>1:
            prog_avg[i] = np.average(result_list[:i]) # average up to index i
            prog_var[i] = np.var(result_list[:i])     # variance up to index i
        else: 
            prog_avg[i] = result_list[i]
            prog_var[i] = 0                           # assigns first value

    return result_list, prog_avg, prog_var


# ### State function handling
# For simplicity, here the full handling of simulation for a given state

# In[9]:


def state_sampling(rho_flat, povm_mat, basis_mat, n_samples):
    rho_prob_dir = np.real(povm_mat @ np.conj(basis_mat.transpose())@ basis_mat @ rho_flat) # takes into consideration non-hermitian bases
    rho_prob_dir = rho_prob_dir/np.sum(rho_prob_dir) # normalised version to guarantee probability distribution

    return sample_distribution(rho_prob_dir, n_samples)



# In[10]:


# receives both state and related coefficients (also for canonical case)
def state_simulation (rho_flat, povm_mat, basis_mat, coef, n_samples):
    ind_vec = state_sampling(rho_flat, povm_mat, basis_mat, n_samples)
    res, avg, var = outcome_list (ind_vec, coef)
    exp_val = rho_prob_dir.T@coef
    exp_var = rho_prob_dir.T@(coef**2)-exp_val**2

    return avg, var, exp_val, exp_var


# ### sample size definition
# in order to get a condensed estimate of the sample size, here we have a function which estimates the expected sample size for sums of Paulis specifically.

# In[11]:


def no_batches (delta, no_obs):
    return int(np.ceil(2*np.log10(2*no_obs/delta)))

# IMPORTANT CHANGE: rather than extracting automatically the number of samples, the variance for the upper bound is inserted BY HAND #
def sample_size(qb, eps, delta, no_obs, var):

    K = no_batches(delta, no_obs)
    N = int(np.ceil(var/(eps**2)))           # expected number of samples for convergence 

    return N*K


# ## Data sampling
# First, we randomly sample a number of different states, with a length of sample size determined by the maximum rule (then, we'll simply choose how many of these samples to actually consider) 

# In[ ]:


if __name__ == '__main__':

    # random number generator initialization
    rng = np.random.default_rng() # initialisation of random sampler
    # references to positions of results
    dir_sim_est = '../results/sim_est/'
    dir_sdp = '../results/sdp_results/'


    ap = argparse.ArgumentParser()

    # parameters for the estimation of the sample size
    ap.add_argument('--n_states',   type=int,       default=1,
                    help='number of randomly generated states considered')
    ap.add_argument('--n_obs',      type=int,       default=30,
                    help='number of observables to be estimated (for sample size estimation)')
    ap.add_argument('--eps',        type=float,     default=10e-3,
                    help='eps - fixed accuracy (for sample size)')
    ap.add_argument('--delta',      type=float,     default=10e-3,
                    help='delta - fixed precision (for sample size)')

    # size parameters
    ap.add_argument('--qb_min',     type=int,     default=1,
                    help='minimal number of qubits considered')
    ap.add_argument('--qb_max',     type=int,     default=2,
                    help='maximal number of qubits considered')

    # plane POVM or full
    ap.add_argument('--plane',     type=int,     default=0,
                    help='considering plane POVM and projectors or sum of local Paulis (boolean as int)')
    # canonical state sampling 
    ap.add_argument('--can_state', type=int,     default=0,
                    help='maximal variance state for canonical coefficients rather than optimal (boolean as int)')
    # random state sampling
    ap.add_argument('--rand_state', type=int,    default=0,
                    help='samples a randomly generated state rather than a fixed one (boolean as int)')

    # specific additional arguments for fixed state -> array of states considered
    ap.add_argument('--theta_min',    type=float,    default=0.0,
                    help='minimal angle for target observable')
    ap.add_argument('--theta_max',    type=float,    default=np.pi/2,
                help='maximal angle for target observable')
    ap.add_argument('--theta_density', type=int,    default = 1,
                help='number of different angles considered')
    # if the state is fixed, then it requires external input for total number of measurements
    ap.add_argument('--n_meas', type=int,    default=int(1e7),
                    help='number of measurements for fixed state')

    args = ap.parse_args()
    # let's actually translate arguments in variables!
    n_states, n_obs, eps, delta, qb_min, qb_max, plane, can_state, rand_state, theta_min, theta_max, theta_density, franco  = args.n_states, args.n_obs, args.eps, args.delta, args.qb_min, args.qb_max, args.plane, args.can_state, args.rand_state, args.theta_min, args.theta_max, args.theta_density, args.n_meas

    print(f' qb min: {qb_min}, qb max: {qb_max}')
    print(f' {n_states} different states, {n_obs} different observables, accuracy {eps}, precision {delta}')

    # plane POVM choice
    if plane:
        filename = "planeprojXZ_"
        pname = "_plane_"
        # in this case we only consider Pauli POVM (will fix later)
        print(' Target observables: plane projectors')
    else:
        filename = "paulisum_"
        pname="_"
        print(' Target observables: sum of local Paulis')

    if rand_state:
        fix_state_add = ""
        print(' Random state generated')
        # finds maximum canonical variance to determine the reference number of coefficients
        with open(f'{dir_sdp}{filename}can_qb_{qb_min}_{qb_max}_theta_{round(theta_min,5)}_{round(theta_max,5)}_num_{theta_density}.json', 'r') as file:
            data_can = json.load(file)
        theta_array = np.arange(n_states) # name overload (same cycle structure as for fixed state, different role)
    else:
        # In case one wants to sample a fixed state, the angle and 
        # fixed number of measurements need to be indicated explicitly

        if theta_density == 1:
            theta_array = [theta_min] 
        else:
            theta_array = np.linspace(theta_min, theta_max , theta_density)
        print(f'{theta_density} different fixed maximal states sampled, for theta between {theta_min} and {theta_max}')

    # identifies whether to sample the maximal variance state of the respective observable
    # for the optimal coefficients or, if true, for the canonical coefficients instead 
    # (only matters actually for fixed states)
    if can_state:
        can_add = '_canstate_' # this is then used to find the relevant 
        print(' Maximal variance state for canonical coefficients sampled')
    else:
        can_add = "_"
        print(' Maximal variance state for optimal coefficients sampled')


    # actual cycle of sampling
    for qb in range(qb_min,qb_max+1):

        d = 2**qb
        povm = vo.build_nqubit_povm(qb, plane) # automatically builds tensor POVM, includes already reduction to plane POVM

        [pcm,bm] = vo.build_povm_basis(povm) # POVM coefficient matrix
        n_effs = np.max(pcm.shape)
        d_subspace = np.min(bm.shape) # dimension of subspace
        can_em = sc.linalg.pinv(pcm) # returns the Moore-Penrose pseudo-inverse (canonical inverse)

        # if fixed state, then the number of measurements should be fixed straight away separately
        if rand_state:
            # number of measurements estimated based on max canonical variance (in order not to undershoot)
            var_vec_can = np.array(data_can['product observable']['v_opt'][qb-qb_min]).flatten()
            var_ref = np.max(var_vec_can)
            franco = sample_size(qb, eps, delta, theta_density, var_ref)

        t_start = time.time()

        # this cycle in case more values of theta are sampled at the same time

        for th in theta_array:  # overload of cycle name: if fixed state, th indicates actual angle parameter
                                # if instead random state, it identifies how many different states to be sampled

            # random state generation
            if rand_state:
                rho = gen.rand_rho(d) # randomly generated (pure) state
                sample_state = vo.flatten_obs(rho, bm) # state flattened in basis
                # in the case the POVM doesn't span the full space, we project the random state onto the actual subspace
                if d_subspace < d:
                    frho = (bm@sample_state).reshape(d,d)
                    nrho = frho/np.trace(frho)
                    sample_state = vo.flatten_obs(nrho, bm) # state flattened in basis
                    rho = nrho

            # fixed state sampling
            else:
                # identifies whether to consider the maximal variance state for optimal coefficients or canonical coefficients in the filename
                rho_th = np.load(f'{dir_sdp}sdp_states/rho_{filename}{can_add}{qb}_qb_{round(th,5)}_theta.npy')
                sample_state = vo.flatten_obs(rho_th, bm) # state flattened in basis
                fix_state_add = f"{round(th,5)}_" # if rand state this is alreadt default as ""

            # actual state sampling
            rand_sampling = state_sampling(sample_state, pcm, bm, franco)

            t_index = round(time.time(),4) # to avoid overwriting of valid runs, we index the filename with the timestamp

            # saves sampling 
            if rand_state:
                np.save(f'{dir_sim_est}rand_samples/sample_{qb}{pname}{franco}_{fix_state_add}{t_index}', rand_sampling)
                # saves state (to reconstruct then the *actual* expectation value)
                np.save(f'{dir_sim_est}rand_states/state_{qb}{pname}{franco}_{fix_state_add}{t_index}', rho) 
            else:
                # in the case of fixed state, there is no need to distinguish the sampling size as it's fixed 
                np.save(f'{dir_sim_est}rand_samples/sample_{qb}{can_add}{pname}{round(th,5)}', rand_sampling)

            print(qb, th, time.time()-t_start)


