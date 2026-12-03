# -*- coding: utf-8 -*-

"""

Parakeets state-space models.

"""


#### IMPORTS ####

import numpy as np

from particles import state_space_models as ssms
from particles import distributions as dists

from ctmc_modules.functions import (
    gen_to_lams, lams_to_gen, gen_pos_to_lams_idx,
    get_gamma_params_from_mean_var,
    compute_transition_prob_matrix,
    
)


#### CUSTOM DISTS ####

class MultiDirac1D(dists.ProbDist):
    """ Dirac mass for 1D ndarray.
        loc is of shape (k,) or (N, k).
    """
    
    def __init__(self, loc):
        if not isinstance(loc, np.ndarray):
            raise ValueError("loc should be an np.ndarray.")
        self.loc = loc
        self.dim = self.loc.shape[-1]
    
    def rvs(self, size=None):
        if len(self.loc.shape) > 1:
            return self.loc.copy()
        else:
            N = 1 if size is None else size
            return np.full((N, self.dim), self.loc.copy())
    
    def logpdf(self, x):
        return np.where(
            (x == self.loc).all(axis=1),
            0.0, -np.inf
        )
    
    def ppf(self, u):
        return self.rvs(size=u.shape[0])



#### PARAKEETS SSMS ####


class ParakeetsSimpleSSM(ssms.StateSpaceModel):


    def __init__(self, *,
            J: int = 1, n: int = 4, delta_t: float = 1, C: float = 1,
            rates_of_interest: set, mu0, var0, reg_term: float = 1e-6,
            k_verbose: bool = False, k_verbose_interval: int = 20,
        ):
        
        self.J = J
        self.n = n
        self.delta_t = delta_t
        self.C = C
        self.tv = self.delta_t * self.C
        
        self.rates_of_interest = sorted(list(rates_of_interest))
        self.num_lams = len(rates_of_interest)
        self.lam_indices_of_interest = [
            gen_pos_to_lams_idx(p, q, self.n)
            for p, q in self.rates_of_interest
        ]
        self.lam_indices_of_interest_set = set(
            self.lam_indices_of_interest
        )
        self.lam_idx_to_j = {
            lam_idx: j
            for j, lam_idx in enumerate(self.lam_indices_of_interest)
        }
        
        self.mu0 = mu0
        if len(self.mu0.shape) > 1: # If currently shape (n, n)
            self.mu0 = gen_to_lams(self.mu0)
        if self.mu0.shape[0] == self.n * (self.n - 1):
            self.mu0 = self.mu0[self.lam_indices_of_interest]
        else:
            assert self.mu0.shape[0] == self.num_lams
        
        self.var0 = var0
        if len(self.var0.shape) > 1: # If currently shape (n, n)
            self.var0 = gen_to_lams(self.var0)
        if self.var0.shape[0] == self.n * (self.n - 1):
            self.var0 = self.var0[self.lam_indices_of_interest]
        else:
            assert self.var0.shape[0] == self.num_lams
        
        self.a0, self.b0 = get_gamma_params_from_mean_var(
            self.mu0, self.var0
        )
        
        self.z0_loc = np.full(self.n, 1 / self.n)
        
        self.reg_term = reg_term
        
        self.k_verbose = k_verbose
        self.k_verbose_interval = k_verbose_interval
    
    
    def PX0(self):
        return dists.StructDist({
            "lams": dists.IndepProd(
                *[dists.Gamma(a, b) for a, b in zip(self.a0, self.b0)]
            ),
            "z": MultiDirac1D(self.z0_loc)
        })
    
    
    def get_z_dist(self, lams, zp):
        
        N = lams.shape[0] # Number of particles
        
        lams = np.stack([
            lams[:, self.lam_idx_to_j[i]]
            if i in self.lam_indices_of_interest_set
            else np.full(N, 0)
            for i in range(self.max_num_lams)
        ], axis=1)
        
        P_k = np.stack([
            compute_transition_prob_matrix(lams[i], self.n, self.delta_t)
            for i in range(N)
        ], axis=0)
        
        z = P_k.transpose(0, 2, 1) @ zp
        
        return MultiDirac1D(z)
    
    
    def PX(self, t, xp):
        
        alpha = xp ** 2 / self.tv
        beta  = xp / self.tv + self.reg_term # Forces beta != 0
        
        return dists.StructDist({
            "lams": dists.IndepProd(*[
                dists.Gamma(alpha[:, l], beta[:, l])
                for l in range(self.num_lams)
            ]),
            "z": dists.Cond(lambda x: self.get_z_dist(x["lams"], xp["z"]))
        })
    
    
    def PY(self, t, xp, x):
        
        pass



