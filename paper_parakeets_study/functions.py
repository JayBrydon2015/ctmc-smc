# -*- coding: utf-8 -*-

"""

Parakeets study functions.

"""


#### IMPORTS ####

import numpy as np
import xarray as xr
import pandas as pd

import particles
from particles import state_space_models as ssms

from ctmc_modules.functions import (
    get_k_series, get_time_series, weighted_quantile
)

from paper_parakeets_study.parakeets_config import (
    PARAKEETS_DATASET_PATH, MIN_YEAR, MAX_YEAR
)

from paper_parakeets_study.parakeets_ssms import ParakeetsSSM



#### Functions ####


def get_beta_params_from_mean_var(mean, var):
    """ Given mean (0 < mean < 1) and variance (var < mean(1-mean)),
        return alpha and beta parameters of Beta distribution.
    """
    part = (mean * (1 - mean) / var - 1)
    return mean * part, (1 - mean) * part


def extract_data_and_fledging_years():
    """
    Extracts the data and fledging years from the Parakeets dataset to
    be used in the SSM and particle filter.
    
    The data is transformed as follows:
        0: seen as pre-breeder
        1: seen as breeder
        2: seen as non-breeder
        3: fledged and not seen
        4: not yet fledged (based on given fledging years)
    and is returned as a list with each element a np.ndarray of shape
    (1, J) containing the data of a particular year.
    
    Outputs
    -------
    fledging_years: 1D ndarray containing fledging years for each
        parakeet.
    fleding_years_norm: similar, but with entries starting at 1 instead
        of MIN_YEAR.
    data: the data to be fed into the particle filter.
    J: number of parakeets.
    K: number of years data was collected in.
    """
    
    # States start at 0 instead of 1 because dists.Categorical returns 0 to n-1
    mapping = {"PB": 0, "B": 1, "NB": 2, "0": 3}
    
    parakeets_df = pd.read_csv(PARAKEETS_DATASET_PATH)
    
    fledging_years = parakeets_df["cohort"].to_numpy().copy()
    
    year_cols = (
        parakeets_df.loc[:, str(MIN_YEAR):str(MAX_YEAR)]
        .replace(mapping).astype(int)
    )
    
    data = [
        year_cols[col].to_numpy().copy().reshape(1, -1)
        for col in year_cols.columns
    ]
    
    fledging_years_norm = fledging_years - (MIN_YEAR - 1)
    
    # Change states that correspond to a parakeet being non-fledged
    # from 0 to 4
    for k in range(len(data)):
        data[k][0, k + 1 < fledging_years_norm] = 4
    
    return {
        "fledging_years": fledging_years,
        "fledging_years_norm": fledging_years_norm,
        "data": data,
        "J": len(fledging_years),
        "K": len(data),
    }


def run_particle_filter(*,
        parakeets_ssm,
        data,
        N,
        k_series,
        qs = None,
        also_return_pf_boot: bool = False,
        skip_storing_z: bool = True
    ):
    
    """
    Runs the bootstrap particle filter and stores the results
    into an xarray.Dataset.
        
    If quantiles is None, calculate and store the quantiles 5%, 50%, and
    95% of the weighted filtering particles.
        
    Inputs
    ------
    parakeets_ssm: Parakeets state-space model.
    data: a list of length K containing the data/observations.
    N: number of particles in the particle filter.
    k_series: [1, 2, ..., K-1, K], a list, NumPy 1D ndarray, etc.
    qs: NumPy ndarray of shape (Q,) containing Q quantiles to compute, each
        between 0 and 1. Set to None if using default (see below).
    also_return_pf_boot: True if also returning pf_boot; False otherwise.
    skip_storing_z: skips storing z within ds_boot (eats up a lot of memory).
    """
    
    if qs is None:
        qs = np.array([0.05, 0.5, 0.95])
    
    
    ### Run the bootstrap particle filter ###
    
    fk_boot = ssms.Bootstrap(ssm=parakeets_ssm, data=data)
    pf_boot = particles.SMC(
        fk=fk_boot, N=N, resampling='stratified', store_history=True
    )
    print()
    print("Beginning the bootstrap particle filter.")
    pf_boot.run()
    print("Bootstrap particle filter finished.")
    print()
    print()
    
    
    ### Store lambda particles and weights in an xarray.Dataset ###
    
    lams_gen_positions = parakeets_ssm.rates_of_interest
    
    lam_names = [f"L_{p}_{q}" for p, q in lams_gen_positions]
    
    ds_boot = xr.Dataset({
        
        'p': xr.DataArray(
            np.stack([pf_boot.hist.X[k-1]["p"] for k in k_series]),
            dims=("k", "particle", "p_state"),
            coords={
                "k": k_series,
                "p_state": ["p_PB", "p_B", "p_NB"],
            },
            name="Bootstrap PF p"
        ),
        
        'lams': xr.DataArray(
            np.stack([pf_boot.hist.X[k-1]["lams"] for k in k_series]),
            dims=("k", "particle", "lam"),
            coords={
                "k": k_series,
                "lam": lam_names,
            },
            name="Bootstrap PF lams"
        ),
        
        'z': None if skip_storing_z else xr.DataArray(
            np.stack([pf_boot.hist.X[k-1]["z"] for k in k_series]),
            dims=("k", "particle", "j", "zj"),
            coords={
                "k": k_series,
                "zj": ["z_PB", "z_B", "z_NB", "z_D", "z_NF"],
            },
            name="Bootstrap PF z"
        ),
        
        'W': xr.DataArray(
            np.stack([pf_boot.hist.wgts[k-1].W for k in k_series]),
            dims=("k", "weight"),
            coords={
                "k": k_series
            },
            name="Bootstrap PF weights"
        ),
        
        'ESS': xr.DataArray(
            pf_boot.summaries.ESSs,
            dims="k",
            coords={
                "k": k_series
            },
            name="Bootstrap PF ESSs"
        )
    })
    
    
    ### Calculate quantiles and add into ds_boot ###
    
    ds_boot["p_quantiles"] = xr.apply_ufunc(
        weighted_quantile,
        ds_boot["p"],
        ds_boot["W"],
        input_core_dims=[["particle"], ["weight"]],
        output_core_dims=[["quantile"]],
        vectorize=True,
        kwargs={"quantiles": qs},
        dask="parallelized",
        output_dtypes=[float],
    ).assign_coords(quantile=qs).rename("p quantiles")
    
    ds_boot["lams_quantiles"] = xr.apply_ufunc(
        weighted_quantile,
        ds_boot["lams"],
        ds_boot["W"],
        input_core_dims=[["particle"], ["weight"]],
        output_core_dims=[["quantile"]],
        vectorize=True,
        kwargs={"quantiles": qs},
        dask="parallelized",
        output_dtypes=[float],
    ).assign_coords(quantile=qs).rename("lams quantiles")
    
    if not skip_storing_z:
        
        ds_boot["z_quantiles"] = xr.apply_ufunc(
            weighted_quantile,
            ds_boot["z"],
            ds_boot["W"],
            input_core_dims=[["particle"], ["weight"]],
            output_core_dims=[["quantile"]],
            vectorize=True,
            kwargs={"quantiles": qs},
            dask="parallelized",
            output_dtypes=[float],
        ).assign_coords(quantile=qs).rename("z quantiles")
    
    
    return ds_boot, pf_boot if also_return_pf_boot else ds_boot


def run_particle_smoother(*,
        pf, M: int, k_series, quantiles=None, lam_coords
    ):
    """
    Runs the O(M) MCMC FFBS particle smoother. Computes the smoothing
    trajectories; only returns the smoothing quantiles.
    """
    
    if quantiles is None:
        quantiles = np.array([0.05, 0.50, 0.95])
    
    print("Beginning particle smoother.")
    smooth_trajectories = pf.hist.backward_sampling_mcmc(M)
    print("Particle smoother finished.")
    print()
    
    smooth_quantiles_p = xr.DataArray(
        np.array([
            np.quantile(x["p"], quantiles, axis=0)
            for x in smooth_trajectories
        ]).transpose(0, 2, 1),
        dims=("k", "p_state", "quantile"),
        coords={
            "k": k_series,
            "p_state": ["p_PB", "p_B", "p_NB"],
            "quantile": quantiles
        },
        name="Smoothing quantiles"
    )
    
    smooth_quantiles_lams = xr.DataArray(
        np.array([
            np.quantile(x["lams"], quantiles, axis=0)
            for x in smooth_trajectories
        ]).transpose(0, 2, 1),
        dims=("k", "lam", "quantile"),
        coords={
            "k": k_series,
            "lam": lam_coords,
            "quantile": quantiles
        },
        name="Smoothing quantiles"
    )
    
    return {
        "p": smooth_quantiles_p,
        "lams": smooth_quantiles_lams,
    }


def generate_group_results(run_params_dict: dict, ignore_smoothing: bool):
    """ Generates and returns the results of a group of runs.
        Skip smoothing if ignore_smoothing.
    """
    
    ### Extract stuff from dataset and define parameters ###
    
    extraction = extract_data_and_fledging_years()
    
    n = 4 # Not counting the non-fledged state (state 5)
    J = extraction["J"]
    delta_t = 1 # years; data was obtained yearly
    
    rates_of_interest = {
        (1, 2), (1, 4), (2, 3), (2, 4), (3, 2), (3, 4)
    }
    
    fledging_years_norm = extraction["fledging_years_norm"]
    
    K = extraction["K"]
    k_series = get_k_series(K)
    time_series = get_time_series(delta_t, k_series)
    
    data = extraction["data"]
    
    
    ### Generate results of reach run ###
    
    num_runs = len(run_params_dict["N"])
    assert all(len(value) == num_runs for value in run_params_dict.values())
    
    group_results = {}
    
    for run_idx in range(num_runs):
        
        print()
        print(f"Executing Run #{run_idx+1}")
        print()
        
        ## Extract parameters of run & create SSM ##
        
        C = run_params_dict["C"][run_idx]
        mu0 = run_params_dict["mu0"][run_idx]
        var0 = run_params_dict["var0"][run_idx]
        beta_a = run_params_dict["beta_a"][run_idx]
        beta_b = run_params_dict["beta_b"][run_idx]
        N = run_params_dict["N"][run_idx]
        
        parakeets_ssm = ParakeetsSSM(
            n=n, J=J, delta_t=delta_t, C=C,
            rates_of_interest=rates_of_interest,
            mu0=mu0, var0=var0, beta_a=beta_a, beta_b=beta_b,
            fledging_years_norm=fledging_years_norm,
            k_verbose=True, k_verbose_interval=5
        )
        
        ## Run bootstrap particle filter ##
        
        ds_boot, pf_boot = run_particle_filter(
            parakeets_ssm=parakeets_ssm, data=data, N=N,
            k_series=k_series, also_return_pf_boot=(not ignore_smoothing)
        )
        
        ## Run particle smoother ##
        
        smooth_quantiles = None
        
        if not ignore_smoothing:
            
            smooth_quantiles = run_particle_smoother(
                pf=pf_boot, M=N, k_series=k_series,
                lam_coords=ds_boot["lams"].coords["lam"].values
            )
        
        
        group_results[run_idx] = {
            "k_series": k_series,
            "time_series": time_series,
            "data": data,
            "ds_boot": ds_boot,
            "smooth_quantiles": smooth_quantiles
        }
    
    
    return group_results

