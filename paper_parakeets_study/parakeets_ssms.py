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
    """ State-space model for Parakeets study.
    
    Parameters
    ----------
    J: number of Parakeets in dataset.
    delta_t: time between observations. Observations were yearly, so delta_t
        is 1 by default.
    C: transition variance scalar of the CTMC transition rates (see self.PX).
    mu0: ndarray of shape (n, n) or (num_rates,) containing prior means of the
        transition rates. If (n, n), the (p-1, q-1) entry corresponds the
        transition rate from state p to state q. If (num_lams,), and if
        num_lams < n * (n-1), the mu0[i] corresponds with transition rate
        self.rates_of_interest[i] (see below). self.rates_of_interest contains
        (p, q) tuples corresponding to the NON-ZERO transition rates that we
        are interested in inferring.
    var0: ndarray of shape (n, n) or (num_lams,), similar as above but instead
        containing the prior variances. Note that because the prior is a
        Gamma distribution, alpha and beta are calculated from mu0 and var0.
    inferred_detect_probs: ndarray of shape (3,) containing the previously
        estimated detection probabilities p_PB (probability a pure breeder
        is detected in that year), p_B (similarly, but for a breeder), and
        p_NB (similarly, but for a non-breeder).
    fledging_years_norm: ndarray of shape (J,) containing the normalised
        fledging years of each of the parakeets, the values being >= 1. I.e.,
        fledging_years_norm[i] == k' means the parakeet has fledged and become
        a pure breeder when k == k' (k-1 being the number of time steps since
        the first observation at k==1).
    z_dtype: data type of the state probabilities for each of the parakeets.
    reg_term: stops division my 0 (see self.PX).
    k_verbose: if True, print value of k in self.PY every k_verbose_interval
        steps.
    k_verbose_interval: number of steps between prints of k (see self.PY).
    
    """
    
    
    def __init__(self, *,
            J: int, delta_t: float = 1, C: float = 1, mu0, var0,
            inferred_detect_probs: np.ndarray,
            fledging_years_norm: np.ndarray = None,
            z_dtype: str = "float16", reg_term: float = 1e-20,
            k_verbose: bool = False, k_verbose_interval: int = 5,
        ):
        
        self.n = 4
        self.J = J
        self.delta_t = delta_t
        self.C = C
        self.tv = self.delta_t * self.C
        
        self.rates_of_interest = sorted([
            (1, 2), (1, 4), (2, 3), (2, 4), (3, 2), (3, 4)
        ])
        self.num_lams = len(self.rates_of_interest)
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
        
        self.z_dtype = z_dtype
        self.p_detect = inferred_detect_probs.astype(self.z_dtype)
        self.using_inferred_p = True
        
        if fledging_years_norm is None:
            # Default: assumes all parakeets begin as pure breeders at k == 1
            fledging_years_norm = np.full(self.J, 1)
        else:
            assert (
                fledging_years_norm.ndim == 1 and
                fledging_years_norm.shape[0] == self.J
            )
        self.fledging_years_norm = fledging_years_norm
        
        self.k_verbose = k_verbose
        self.k_verbose_interval = k_verbose_interval
    
    
    def get_z_dist(self, lams, zp, k: int):
        
        N = lams.shape[0] # Number of particles
        
        if zp is None: # k == 1
            # This is likely not needed as all rows will be altered (see z_pb
            # and z_nf below). Could just initialise zp with np.empty.
            zp = np.broadcast_to(
                np.array([0.25, 0.25, 0.25, 0.25, 0], dtype=self.z_dtype),
                (N, self.J, self.n + 1)
            )
        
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
        
        # P_k shape (N, 4, 4) ==> shape (N, 5, 5), final row and column being
        # just zeros, corresponding to jumps into or out of the non-fledged
        # state, which are impossible when k > self.fledging_years_norm[j].
        P_k = np.pad(P_k, ((0, 0), (0, 1), (0, 1)), mode='constant')
        
        # z = P_k.T @ zp
        z = np.matmul(
            P_k.transpose(0, 2, 1)[:, None, :, :], zp[..., None],
            dtype=self.z_dtype
        ).squeeze(-1)
        
        # Make sure rows sum to 1
        z = z / z.sum(axis=-1, keepdims=True)
        
        z_pb = np.array([1, 0, 0, 0, 0], dtype=self.z_dtype)
        z_nf = np.array([0, 0, 0, 0, 1], dtype=self.z_dtype)
        z[:, k < self.fledging_years_norm, :] = z_nf
        z[:, k == self.fledging_years_norm, :] = z_pb
        
        assert z.dtype == self.z_dtype
        
        # Diracs as we don't want entries in z varying in the prior or in
        # the transitions.
        return IndepProdMultivariate(*[
            MultiDirac1D(loc=z[:, j]) for j in range(self.J)
        ], dtype=self.z_dtype)
    
    
    def PX0(self):
        
        return dists.StructDist({
            
            "lams": dists.IndepProd(
                *[dists.Gamma(a, b) for a, b in zip(self.a0, self.b0)]
            ),
            
            "z": dists.Cond(
                lambda x: self.get_z_dist(x["lams"], None, 1),
                dim=(self.J, self.n + 1), dtype=self.z_dtype
            )
            
        })
    
    
    def PX(self, t, xp):
        
        k = t + 1
        
        alpha = xp["lams"] ** 2 / self.tv
        beta  = xp["lams"] / self.tv + self.reg_term # Forces beta != 0
        
        return dists.StructDist({
            
            "lams": dists.IndepProd(*[
                dists.Gamma(alpha[:, l], beta[:, l])
                for l in range(self.num_lams)
            ]),
            
            "z": dists.Cond(
                lambda x: self.get_z_dist(x["lams"], xp["z"], k),
                dim=(self.J, self.n + 1), dtype=self.z_dtype
            )
            
        })
    
    
    def get_obs_probs_vector(self, z_j):
        N = z_j.shape[0] # Number of particles
        # Result is of shape (N, 5). Each row looks like
        # [prob. PB observed, p B observed, p NB obs., p not seen, 0].
        # Final 0 is the prob. of not fledged, which is either 0 or 1, and is
        # already handled in the if-else statement in self.PY.
        return np.concatenate([
            z_j[:, :3] * self.p_detect,
            (1 - (z_j[:, :3] * self.p_detect).sum(axis=1))[:, None],
            np.zeros((N, 1))
        ], axis=1)
    
    
    def PY(self, t, xp, x):
        
        k = t + 1
        
        if self.k_verbose and (t) % self.k_verbose_interval == 0:
            print("k:", k)
        
        # If k < self.fledging_years_norm[j], we know parakeet is not fledged,
        # and each row in x["z"][:, j] will be [0, 0, 0, 0, 1].
        # if k == self.fledging_years_norm[j], we know parakeet is a pure
        # breeder, and each row in x["z"][:, j] will be [1, 0, 0, 0, 0].
        # See self.get_z_dist for more details on how z is computed.
        # x["z"][:, j] is of shape (N, 5), N being the # of particles.
        return dists.IndepProd(*[
            dists.Categorical(x["z"][:, j].astype(np.float64))
            if k <= self.fledging_years_norm[j] else
            dists.Categorical(
                self.get_obs_probs_vector(x["z"][:, j]).astype(np.float64)
            )
            for j in range(self.J)
        ])


