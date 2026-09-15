#!/usr/bin/env python
# coding: utf-8

# # Estimator simulation for fixed state
# Rather than sampling a random state, we choose a particular state with a fixed number of samples 

# In[1]:


import json
import pickle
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


# In[3]:


# homebrewed modules for the actual variance optimisation and handling of different functions
import voclsh as vo

# In[8]:





# ### median-of-means algorithm
# In order to limit the dependence on $\delta$, we use the median-of-means to extract the classical estimator: we divide the whole sample into K sets, extract a value of $\hat{o}=\frac{1}{K} \sum_{j=1}^K x^{(j)}$ and the return the median of these as actual estimation of the expectation value

# In[11]:


# determines in how many different elements the data is subdivided (for median of means)
def no_batches (delta, no_obs):
    return int(np.ceil(2*np.log10(2*no_obs/delta)))

# returns the relative frequencies of an array of sampled outcomes
def relative_frequencies(sample_index, n_outcomes):
    return np.asarray([len(np.where(sample_index==(i))[0])/len(sample_index) for i in range(n_outcomes)])#,dtype=np.float)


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

    dir_sim_est = '../results/sim_est/'
    dir_sdp     = '../results/sdp_results/'

    ap = argparse.ArgumentParser()

    # parameters for the estimation of the sample size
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
    # gaussian distribution  of error or only positive distribution
    ap.add_argument('--gauss',     type=int,     default=0,
                    help='Considers sign-sensitive error (True) or absolute value')

    # specific additional arguments for files of coefficients
    ap.add_argument('--theta_min',    type=float,    default = 0.0,
                    help='minimal angle for target observable')
    ap.add_argument('--theta_max',    type=float,    default = np.pi/2,
                help='maximal angle for target observable')
    ap.add_argument('--theta_density', type=int,    default = 1,
                help='number of different angles considered')

    # number of measurements considered
    ap.add_argument('--n_meas_min',    type=float,    default=10e3,
                    help='minimal number of measurements considered')
    ap.add_argument('--n_batches',    type=float,    default=10e3,
                help='maximal number of different samples')

    args = ap.parse_args()
    # let's actually translate arguments in variables!
    eps, delta, qb_min, qb_max, plane, can_state, gauss, theta_min, theta_max, theta_density, n_meas_min, n_batches  = args.eps, args.delta, args.qb_min, args.qb_max, args.plane, args.can_state, args.gauss, args.theta_min, args.theta_max, args.theta_density, args.n_meas_min, args.n_batches

    print(f' qb min: {qb_min}, qb max: {qb_max}')
    print(f' Accuracy {eps}, precision {delta}')
    print(f' {theta_density} angle parameter(s) considered, between {theta_min} and {theta_max}')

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

    # identifies whether to sample the maximal variance state of the respective observable
    # for the optimal coefficients or, if true, for the canonical coefficients instead 
    if can_state:
        can_add = 'canstate_' # this is then used to find the relevant 
        print(' Maximal variance state for canonical coefficients sampled')
    else:
        can_add = ""
        print(' Maximal variance state for optimal coefficients sampled')

    # determines which angle states are considered for the sampling
    if theta_density ==1:
        theta_array = [theta_min]
    else:
        theta_array = np.linspace(theta_min, theta_max , theta_density)

    n_meas_array = [int(n_meas_min), int(2*n_meas_min), int(3*n_meas_min), int(5*n_meas_min), int(10*n_meas_min)] # std distinction
    n_batches = 1000 
    n_obs = 1 # for this particular case, we only consider sampling of a *single* observable (worst-case scenario)
    K = no_batches(delta, n_obs)

    if gauss:
        gauss_add = "gauss_"
    else:
        gauss_add = ""


    time_start = time.time()

    for qb in range(qb_min, qb_max+1):
        # povm definition
        d = 2**qb
        povm = vo.build_nqubit_povm(qb, plane) # automatically builds tensor POVM, includes already reduction to plane POVM

        [pcm,bm] = vo.build_povm_basis(povm) # POVM coefficient matrix
        can_em = sc.linalg.pinv(pcm) # returns the Moore-Penrose pseudo-inverse (canonical inverse)
        n_effs = max(pcm.shape)

        ### Single observable, variable theta ###
        # This checks one angle at a time, comparing the result for the particular case #
        # This should work as an alternative to n_obs_pp ##
        ## NB: needs to change the file name at the end ##
        for th_ind in range(len(theta_array)): # let's fix number of samples for a single observable but also change the max variance considered

            # extraction of coefficients and of *state*
            theta = theta_array[th_ind]
            state = np.load(f"{dir_sdp}sdp_states/rho_{filename}{can_add}{qb}_qb_{round(theta,5)}_theta.npy") 

            # coefficients chosen are *always* the wcs ones!
            oc = np.load(f"{dir_sdp}sdp_coefs/coefs_{filename}{qb}_qb_{round(theta,5)}_theta.npy") # this is a roundabout way to fix my previous mishaps

            cc = np.real(can_em.T @ pcm.T @ oc) 

            # actual probability distribution from hidden state
            probs = np.real(pcm @ np.conj(bm.T)@ bm @ vo.flatten_obs(state, bm)) # takes into consideration non-hermitian bases
            probs = probs/np.sum(probs) # normalised version to guarantee probability distribution
            exp_val = probs@oc

            t_begin = time.time()

            # samples are taken from a *single* file and split into different tranches
            samples = np.load(f'{dir_sim_est}rand_samples/sample_{can_add}{qb}{pname}{round(theta,5)}.npy') # reference *different* from canonical number now
            #np.random.shuffle(samples)

            for n_meas in n_meas_array:
                n_traj = min(n_batches, int(len(samples)/n_meas)) # number of batches (different trajectories considered)
                err_vec = np.zeros(n_traj)
                err_vec_can = np.zeros(n_traj)

                for i in range(n_traj):
                    # measured sampled
                    samps = samples[i*n_meas:(i+1)*n_meas-1] # subset of selected samples

                    if gauss:
                        err_vec[i] = median_of_means(oc, samps, K)-exp_val
                        err_vec_can[i] = median_of_means(cc, samps, K)-exp_val
                    else:
                        err_vec[i] = np.abs(median_of_means(oc, samps, K)-exp_val)           # rather than selecting *all* the sampled measurements, we choose a smaller
                        err_vec_can[i] = np.abs(median_of_means(cc, samps, K)-exp_val)   # sample size, in order to verify if they're enough for 

                print( qb, theta, n_traj, n_meas, time.time()-t_begin)

                t_index_save = np.round(time.time(),3)

                np.save(f'{dir_sim_est}err_vecs/{filename}{qb}{pname}wcs_{can_add}{n_traj}_{n_meas}_{delta}_oc_{round(theta,5)}_{gauss_add}{t_index_save}',         err_vec) 
                np.save(f'{dir_sim_est}err_vecs/{filename}cancoef_{qb}{pname}wcs_{can_add}{n_traj}_{n_meas}_{delta}_oc_{round(theta,5)}_{gauss_add}{t_index_save}', err_vec_can) 

    print(time.time()-time_start)

