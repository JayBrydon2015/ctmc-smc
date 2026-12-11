# -*- coding: utf-8 -*-

"""

Custom distributions.

"""


#### IMPORTS ####

import numpy as np

from particles.distributions import ProbDist, DiscreteDist



#### Distributions ####


class MultiDirac1D(ProbDist):
    """ Dirac mass for 1D ndarray.
    
    Effectively the same as dists.IndepProd of multiple dists.Dirac
    distributions, but cleaner.
    
    Parameters
    ----------
    loc: ndarray of shape (k,) or (N, k).
    """
    
    def __init__(self, loc):
        if not isinstance(loc, np.ndarray):
            raise ValueError("loc must be an np.ndarray.")
        if len(loc.shape) != 1 and len(loc.shape) != 2:
            raise ValueError("loc must have shape (k,) or (N, k).")
        self.loc = loc
    
    @property
    def dim(self):
        return self.loc.shape[-1]
    
    @property
    def dtype(self):
        return self.loc.dtype
    
    def rvs(self, size=None):
        if len(self.loc.shape) > 1:
            return self.loc.copy()
        else:
            N = 1 if size is None else size
            return np.full((N, self.dim), self.loc.copy())
    
    def logpdf(self, x):
        return np.where((x == self.loc).all(axis=1), 0.0, -np.inf)
    
    def ppf(self, u):
        return self.rvs(size=u.shape[0])


class IndepProdMultivariate(ProbDist):
    """Product of independent multivariate distributions.

    The inputs/outputs of IndeProd are numpy ndarrays of shape (N, d, k), or
    (d, k), where d is the number of multivariate distributions that are
    passed as arguments and k is the dimension of each distribution.
    
    Parameters
    ----------
    dists: list of `ProbDist` objects
        The probability distributions of each component
    """
    
    def __init__(self, *dists, dtype=None):
        self.dists = dists
        self.dim = len(dists)
        self.dist_dim = self.dists[0].dim
        if not all(d.dim == self.dist_dim for d in self.dists):
            # Not sure if this is necessary
            # Could be generalised so the dists can have different dims
            raise ValueError("Each distribution should have the same dim.")
        if dtype is None:
            if all(d.dtype == DiscreteDist.dtype for d in dists):
                self.dtype = DiscreteDist.dtype
            else:
                self.dtype = ProbDist.dtype
        else:
            self.dtype = dtype
    
    def logpdf(self, x):
        return sum(
            [d.logpdf(x[..., i, :]) for i, d in enumerate(self.dists)]
        )
    
    def rvs(self, size=None):
        return np.stack([d.rvs(size=size) for d in self.dists], axis=1)
    
    def ppf(self, u):
        return np.stack(
            [d.ppf(u[..., i, :]) for i, d in enumerate(self.dists)], axis=1
        )

