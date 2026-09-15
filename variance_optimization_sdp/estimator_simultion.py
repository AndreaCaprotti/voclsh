#!/usr/bin/env python
# coding: utf-8

# # Estimator simulation
# Using samples from unknown state, reconstructs the properties from indicated observables

# In[18]:


import json
import numpy as np

import scipy as sc
from scipy import io
from scipy import optimize

import time
import os
import argparse

# access and handling of names of files
import glob
import re


# In[20]:


# homebrewed modules for the actual variance optimisation and handling of different functions
import voclsh as vo

# ## Sampling functions
# Here we have some very simple functions which sample a given distribution and return the list of sampled indices of the corresponding outcome. Then other functions aggregate these results to return 
# - observed frequencies
# - progerssive list of outcomes (coefficients)
# - progressive average

# In[7]:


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


# In[8]:


# returns the relative frequencies of an array of sampled outcomes
def relative_frequencies(sample_index, n_outcomes):

    return np.asarray([len(np.where(sample_index==(i))[0])/len(sample_index) for i in range(n_outcomes)])#,dtype=np.float)



# In[9]:


# list of outcomes - given a set of coefficients, returns the corresponding outcome to each measurement and progressive average
def outcome_list (sample_index, coef_list):
    n_meas = len(sample_index)
    result_list = np.zeros(n_meas)
    prog_avg    = np.zeros(n_meas)
    prog_var    = np.zeros(n_meas)

    for i in range(n_meas):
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

# In[10]:


def state_sampling(rho_flat, povm_mat, basis_mat, n_samples):
    rho_prob_dir = np.real(povm_mat @ np.conj(basis_mat.transpose())@ basis_mat @ rho_flat) # takes into consideration non-hermitian bases
    rho_prob_dir = rho_prob_dir/np.sum(rho_prob_dir) # normalised version to guarantee probability distribution

    return sample_distribution(rho_prob_dir, n_samples)



# In[11]:


# receives both state and related coefficients (also for canonical case)
def state_simulation (rho_flat, povm_mat, basis_mat, coef, n_samples):
    ind_vec = state_sampling(rho_flat, povm_mat, basis_mat, n_samples)
    res, avg, var = outcome_list (ind_vec, coef)
    exp_val = rho_prob_dir.T@coef
    exp_var = rho_prob_dir.T@(coef**2)-exp_val**2

    return avg, var, exp_val, exp_var


# ### sample size definition
# in order to get a condensed estimate of the sample size, here we have a function which estimates the expected sample size for sums of Paulis specifically.

# In[12]:


def no_batches (delta, no_obs):
    return int(np.ceil(2*np.log10(2*no_obs/delta)))

# IMPORTANT CHANGE: rather than extracting automatically the number of samples, the variance for the upper bound is inserted BY HAND #
def sample_size(qb, eps, delta, no_obs, var):

    K = no_batches(delta, no_obs)
    N = int(np.ceil(var/(eps**2)))           # expected number of samples for convergence 

    return N*K


# ##### Extraction of pair of samples and of corresponding states
# Since I wanted to be a smart-ass, I absolutely wanted to further complicate stuff…
# Basically, the idea is that we want to extract pair-wise the random state and the corresponding distribution, which share as naming index the time frame at which they were saved. However, since we don't know, a priori, these timesteps, we need to extract them using *regular expressions* (thanksstackoverflowscrewai)
# Basically, what this does is looking for all the filename sharing a certain criteria (like dimension fo the state or number of measurements) and extracts the relevant timeframes, which will be then used to load the relevant files in handling

# In[13]:


def extract_timeframes(qb, n_meas, directory, filename, pname):
    # finds all data with this criterium
    list_names = glob.glob(f'{directory}{filename}_{qb}{pname}{n_meas}*')

    time_names = []
    for l in list_names:
        # extracts everything between the regular expression (which corresponds to our timeframe)
        m = re.search(f'{qb}{pname}{n_meas}_(.+?).npy', l)
        if m:
            found = m.group(1)
        time_names.append(found)

    return time_names


# ##### median-of-means algorithm
# In order to limit the dependence on $\delta$, we use the median-of-means to extract the classical estimator: we divide the whole sample into K sets, extract a value of $\hat{o}=\frac{1}{K} \sum_{j=1}^K x^{(j)}$ and the return the median of these as actual estimation of the expectation value

# In[14]:


def median_of_means(coefs, outcomes, K):
    set_estimator = np.zeros((K,))
    N = int(len(outcomes)/K) # elements per each bunch
    # cycle trough bunches
    for k in range(K):
        indices = outcomes[k*N:(k+1)*N]                   # selects only a slice of the total outcomes
        freqs = relative_frequencies(indices, len(coefs)) # returns relative frequencies for each outcome
        set_estimator[k] = freqs@coefs                    # actual classical estimator as mean of reconstruction coefficients

    return np.median(set_estimator) # median of means


# ## Property estimation
# Here we select the properties to be estimated (for each run):
# - we first select the coefficients from observables
# - we upload the particular run and corresponding state
# - we choose the appropriate number of steps (based on estimate)
# - we determine the classical estimator based on the sampled frequencies and estimate the error based on actual state

# In[ ]:


if __name__ == '__main__':

    # random number generator initialization
    rng = np.random.default_rng() # initialisation of random sampler

    dir_sim_est = 'results/sim_est/'
    dir_sdp     = 'results/sdp_results/'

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
    ap.add_argument('--plane',     type=int,     default=1,
                    help='considering plane POVM and projectors or sum of local Paulis (boolean as int)')

    # specific additional arguments for files of coefficients
    ap.add_argument('--theta_min',    type=float,    default=0.0,
                    help='minimal angle for target observable')
    ap.add_argument('--theta_max',    type=float,    default=np.pi/2,
                help='maximal angle for target observable')
    ap.add_argument('--theta_density', type=int,    default = 31,
                help='number of different angles considered')
    ap.add_argument('--qb_min_file',     type=int,     default=1,
                    help='minimal number of qubits considered')
    ap.add_argument('--qb_max_file',     type=int,     default=2,
                    help='maximal number of qubits considered')


    args = ap.parse_args()
    # let's actually translate arguments in variables!
    n_states, n_obs, eps, delta, qb_min, qb_max, plane, theta_min, theta_max, theta_density, qb_min_file, qb_max_file  = args.n_states, args.n_obs, args.eps, args.delta, args.qb_min, args.qb_max, args.plane, args.theta_min, args.theta_max, args.theta_density, args.qb_min_file, args.qb_max_file

    print(f' qb min: {qb_min}, qb max: {qb_max}')
    print(f' {n_states} different states, {n_obs} different observables, accuracy {eps}, precision {delta}')

    # plane POVM choice
    if plane:
        filename = "planeprojXZ_"
        offset = 1
        pname = "_plane_"
        # in this case we only consider Pauli POVM (will fix later)
        print(' Target observables: plane projectors')
    else:
        filename = "paulisum_"
        offset = 2
        pname="_"
        print(' Target observables: sum of local Paulis')

    with open(f'{dir_sdp}{filename}sweep_qb_{qb_min_file}_{qb_max_file}_theta_{round(theta_min,5)}_{round(theta_max,5)}_num_{theta_density}.json', 'r') as file:
        data = json.load(file)
    with open(f'{dir_sdp}{filename}can_qb_{qb_min_file}_{qb_max_file}_theta_{round(theta_min,5)}_{round(theta_max,5)}_num_{theta_density}.json', 'r') as file:
        data_can = json.load(file)
    theta_array = np.linspace(theta_min, theta_max , theta_density)

    # identifies number of different observables to be considered
    max_obs_sym = 5 # maximum number of different observables considered (in order not to take too much time)
    if n_obs < 5:
        n_obs_array = np.arange(max_obs_sym)
    else:
        n_obs_array = np.unique(np.round(np.logspace(np.log10(2),np.log10(theta_density), num=max_obs_sym, endpoint=True)).astype(int))
        # array designed to favour smaller values of number observables estimated at the same time

    time_start = time.time()

    for qb in range(qb_min, qb_max+1):
        # povm definition
        d = 2**qb
        povm = vo.build_nqubit_povm(qb, plane) # automatically builds tensor POVM, includes already reduction to plane POVM

        [pcm,bm] = vo.build_povm_basis(povm) # POVM coefficient matrix
        can_em = sc.linalg.pinv(pcm) # returns the Moore-Penrose pseudo-inverse (canonical inverse)
        n_effs = max(pcm.shape)

        # comes from SDP computation
        var_vec = np.array(data['product observable']['v_opt'][qb-qb_min]).flatten()
        var_indices = np.argsort(var_vec) # we sort the outcomes so that the maximal variance (usually same as canonical) is obtained only for the maximal number of observables

        var_vec_can = np.array(data_can['product observable']['v_opt'][qb-qb_min]).flatten()
        var_ref = np.max(var_vec_can)
        n_meas_ref = sample_size(qb, eps, delta, theta_density, var_ref)

        ### Number of observables simultaneously ###
        # This can also include a shuffle of the available observable coefficients #
        for n_obs_lim in n_obs_array: # let's now change the number of simultaneous observables
            th_single = False
            var_red = var_vec[var_indices[:n_obs_lim]] # we limit the sample size to the maximum among the considered cases
            var = np.max(var_red)

            # definition of sample sizes
            n_meas_oc = sample_size(qb, eps, delta, n_obs_lim, var)

            K = no_batches(delta, n_obs_lim)

            coefs_mat = np.zeros((n_obs_lim, n_effs))     # we start to assign the container for all relevant coefficients
            can_coefs_mat = np.zeros((n_obs_lim, n_effs)) 

            for n in range(n_obs_lim): 
                ind = var_indices[n]
                theta = theta_array[ind]
                oc = np.load(f"{dir_sdp}sdp_coefs/coefs_{filename}{qb}_qb_{round(theta,5)}_theta.npy") # this is a roundabout way to fix my previous mishaps

                coefs_mat[n] = oc
                can_coefs_mat[n] = np.real(can_em.T @ pcm.T @ oc) # improper, but just to be sure here we exclude all imaginary parts (even though there should be none…)
                # since we don't actually have directly the canonical coefficients, we can reconstruct them using the canonical estimator matrix
                # N.B. : there is a slight discrepancy in the actual observable reconstructed (order 10e-7) likely due to the fact that the coefficients have been constructed for 
                # a POVM with an additional noise element (to guarantee that no probability is exactly 0 for any state)

                t_begin = time.time()

                list_files = extract_timeframes(qb, n_meas_ref, f'{dir_sim_est}rand_samples/', 'sample', pname) # total number of steps is considered

                no_files = len(list_files) 
                red_no_file = min(2000, no_files) # in case we want to consider a smaller sample -> to speed things up, especially at lower qbs (arbitrary parameter)
                choice_files = np.random.randint(0, high=no_files,size=red_no_file) # randomly samples files within required range

                err_vec = np.zeros((red_no_file, n_obs_lim))
                err_vec_can = np.zeros((red_no_file, n_obs_lim))

                for i in range(red_no_file):
                    # measured sampled
                    t_index = list_files[choice_files[i]] # finds randomly sampled index within range
                    samples = np.load(f'{dir_sim_est}rand_samples/sample_{qb}{pname}{n_meas_ref}_{t_index}.npy') # reference *different* from canonical number now
                    state = np.load(f'{dir_sim_est}rand_states/state_{qb}{pname}{n_meas_ref}_{t_index}.npy')

                    # actual probability distribution from hidden state
                    probs = np.real(pcm @ np.conj(bm.T)@ bm @ vo.flatten_obs(state, bm)) # takes into consideration non-hermitian bases
                    probs = probs/np.sum(probs) # normalised version to guarantee probability distribution

                    # cycle over all observables
                    for k in range(n_obs_lim):
                        exp_val = probs@coefs_mat[k] # this is the same, whether we use the canonical or optimal coefficients (since we have the actual distribution)
                        err_vec[i,k] = np.abs(median_of_means(coefs_mat[k], samples[:n_meas_oc], K)-exp_val)           # rather than selecting *all* the sampled measurements, we choose a smaller
                        err_vec_can[i,k] = np.abs(median_of_means(can_coefs_mat[k], samples[:n_meas_oc], K)-exp_val)   # sample size, in order to verify if they're enough for 


                print( qb, n_obs_lim, time.time()-t_begin)

                t_index_save = np.round(time.time(),3)
                # if we consider the single theta, the file name is simply the name of the angle (so that we don't mess up everything in the meantime)
                if th_single:
                    th_add = f'{round(theta,5)}_'
                else:
                    th_add = ""

                np.save(f'{dir_sim_est}err_vecs/{filename}{qb}{pname}wcs_{can_add}{n_traj}_{n_meas}_{delta}_oc_{round(theta,5)}_{gauss_add}{t_index_save}',         err_vec) 
                np.save(f'{dir_sim_est}err_vecs/{filename}cancoef_{qb}{pname}wcs_{can_add}{n_traj}_{n_meas}_{delta}_oc_{round(theta,5)}_{gauss_add}{t_index_save}', err_vec_can) 

    print(time.time()-time_start)

