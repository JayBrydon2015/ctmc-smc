# -*- coding: utf-8 -*-

"""

Functions to simulate data over time.

"""


#### IMPORTS ####

import numpy as np
from particles import distributions as dists
from ctmc_modules.functions import compute_transition_prob_matrix


#### Data simulation functions ####

def simulate_data(*,
        true_rates: list, n: int, delta_t: float, y_init: np.ndarray
    ):
    """Simulate the data using the true rates."""
    
    K = len(true_rates)
    data = []
    y_k = y_init.copy()
    
    for k in range(1, K+1): # k = 1, ..., K
    
        P_k = compute_transition_prob_matrix(
            true_rates[k-1].reshape(-1), n, delta_t
        )
        
        y_k = np.array([
            dists.Categorical(P_k[yp_i]).rvs()[0]
            for yp_i in y_k
        ])
        
        data.append(y_k.reshape(1, -1))
        
    return data

