# -*- coding: utf-8 -*-

"""

Functions to simulate data over time.

"""


#### IMPORTS ####

import numpy as np

from particles import distributions as dists

from ctmc_modules.functions import compute_transition_prob_matrix


#### DATA SIMULATION GIVEN TRUE RATES ####


def simulate_data(*, true_rates, n, J, delta_t, y_init):
    """Simulate the data using the true rates."""
    
    K = len(true_rates)
    
    ## k == 1 ##
    
    P_k = compute_transition_prob_matrix(
        true_rates[0].reshape(-1),
        n,
        delta_t
    )
    
    y_k = np.array([
        dists.Categorical(P_k[yp_i]).rvs()[0]
        for yp_i in y_init
    ])
    
    data = [y_k.reshape(1, -1)]
    
    ## 2 <= k <= K ##
    
    for k in range(2, K+1):
        
        P_k = compute_transition_prob_matrix(
            true_rates[k-1].reshape(-1),
            n,
            delta_t
        )
        
        y_k = np.array([
            dists.Categorical(P_k[yp_i]).rvs()[0]
            for yp_i in y_k]
        )
        
        data.append(y_k.reshape(1, -1))
    
    return data

