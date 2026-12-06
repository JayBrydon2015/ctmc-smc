# -*- coding: utf-8 -*-

"""

State-space models used in the Parakeets study.

"""


#### IMPORTS ####

import numpy as np

from particles import state_space_models as ssms
from particles import distributions as dists

from ctmc_modules.distributions import MultiDirac1D, IndepProdMultivariate

from ctmc_modules.functions import (
    gen_to_lams, gen_pos_to_lams_idx,
    get_gamma_params_from_mean_var,
    compute_transition_prob_matrix
)



#### PARAKEETS SSMS ####


class ParakeetsSSM(ssms.StateSpaceModel):
    
    
    def __init__(self, *,
            n: int = 4, J: int, delta_t: float = 1, C: float = 1,
            rates_of_interest: set, mu0, var0, reg_term: float = 1e-20,
            beta_a, beta_b, fledging_years_norm: list[int],
            k_verbose: bool = False, k_verbose_interval: int = 20,
        ):
        
        self.J = J
        self.n = n
        self.delta_t = delta_t
        self.C = C
        self.tv = self.delta_t * self.C
        
        self.rates_of_interest = sorted(list(rates_of_interest))
        self.num_lams = len(rates_of_interest)
        self.max_num_lams = self.n * (self.n - 1)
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
        
        self.reg_term = reg_term
        
        assert len(beta_a.shape) == 1 and beta_a.shape == beta_b.shape
        self.beta_a = beta_a
        self.beta_b = beta_b
        self.num_detect_probs = self.beta_a.shape[0]
        
        assert len(fledging_years_norm) == self.J
        self.fledging_years_norm = fledging_years_norm
        
        self.k_verbose = k_verbose
        self.k_verbose_interval = k_verbose_interval
    
    
    def get_z_dist(self, lams, zp, k: int):
        
        N = lams.shape[0] # Number of particles
        
        if zp is None: # k == 1
            zp = np.broadcast_to(
                np.array([0.25, 0.25, 0.25, 0.25, 0]),
                (N, self.J, self.n + 1)
            ).copy()
        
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
        
        P_k = np.pad(P_k, ((0, 0), (0, 1), (0, 1)), mode='constant')
        
        z = np.matmul(
            P_k.transpose(0, 2, 1)[:, None, :, :], zp[..., None]
        ).squeeze(-1)
        
        z = z / z.sum(axis=-1, keepdims=True)
        
        z_pb = np.array([1, 0, 0, 0, 0])
        z_nf = np.array([0, 0, 0, 0, 1])
        z[:, k < self.fledging_years_norm, :] = z_nf
        z[:, k == self.fledging_years_norm, :] = z_pb
        
        return IndepProdMultivariate(*[
            MultiDirac1D(loc=z[:, j]) for j in range(self.J)
        ])
    
    
    def PX0(self):
        
        return dists.StructDist({
            
            "p": dists.IndepProd(*[
                dists.Beta(self.beta_a[i], self.beta_b[i])
                for i in range(self.num_detect_probs)
            ]),
            
            "lams": dists.IndepProd(
                *[dists.Gamma(a, b) for a, b in zip(self.a0, self.b0)]
            ),
            
            "z": dists.Cond(
                lambda x: self.get_z_dist(x["lams"], None, 1),
                dim=(self.J, self.n + 1)
            )
            
        })
    
    
    def PX(self, t, xp):
        
        k = t + 1
        
        alpha = xp["lams"] ** 2 / self.tv
        beta  = xp["lams"] / self.tv + self.reg_term # Forces beta != 0
        
        return dists.StructDist({
            
            "p": MultiDirac1D(loc=xp["p"]),
            
            "lams": dists.IndepProd(*[
                dists.Gamma(alpha[:, l], beta[:, l])
                for l in range(self.num_lams)
            ]),
            
            "z": dists.Cond(
                lambda x: self.get_z_dist(x["lams"], xp["z"], k),
                dim=(self.J, self.n + 1)
            )
            
        })
    
    
    def get_obs_probs_vector(self, z_j, p_k):
        
        N = z_j.shape[0]
        
        return np.concatenate((
            z_j[:, :3] * p_k,
            (1 - (z_j[:, :3] * p_k).sum(axis=1))[:, None],
            np.zeros((N, 1))
        ), axis=1)
    
    
    def PY(self, t, xp, x):
        
        if self.k_verbose and t % self.k_verbose_interval == 0:
            print("k:", t+1)
        
        k = t + 1
        z = x["z"]
        p_k = x["p"]
        
        return dists.IndepProd(*[
            dists.Categorical(z[:, j])
            if k <= self.fledging_years_norm[j] else
            dists.Categorical(self.get_obs_probs_vector(z[:, j], p_k))
            for j in range(self.J)
        ])


