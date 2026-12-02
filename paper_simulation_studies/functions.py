# -*- coding: utf-8 -*-

"""

Functions for the paper simulation studies.

"""


#### IMPORTS ####

import numpy as np

from ctmc_modules.functions import (
    get_k_series, get_time_series,
    make_true_rates_dataframe,
    get_rw_all_state_p_initial_config,
    run_particle_filter,
    run_particle_smoother,
)

from ctmc_modules.ctmc_ssms import (
    CTMC
)

from true_rates_data_simulation.true_rates_simulation_functions import (
    simulate_sigmoid_and_abrupt_rates,
    get_true_volumes,
    simulate_ehrenfest_rates
)

from true_rates_data_simulation.data_simulation_functions import (
    simulate_data
)

from ctmc_modules.ehrenfest_functions_ssm import (
    run_particle_filter_bv,
    run_particle_smoother_bv,
    EhrenfestSSM_BV
)



#### FUNCTIONS ####


def generate_group_results(*,
        run_params_dict: dict,
        if_ehrenfest: bool,
        **kwargs
    ):
    """ Generates and returns the results of a group of runs. """
    
    num_runs = len(run_params_dict["K"])
    assert all(len(value) == num_runs for value in run_params_dict.values())
    
    group_results = {}
    
    for run_idx in range(num_runs):
        
        print()
        print(f"Executing Run #{run_idx+1}")
        print()
        
        
        ### Extract parameters ###
        
        delta_t = run_params_dict["delta_t"][run_idx]
        C = run_params_dict["C"][run_idx]
        J = run_params_dict["J"][run_idx]
        
        N = run_params_dict["N"][run_idx]
        K = run_params_dict["K"][run_idx]
        k_series = get_k_series(K)
        time_series = get_time_series(delta_t, k_series)
        
        
        if if_ehrenfest: # Ehrenfest Simulation Study
            
            L = run_params_dict["L"][run_idx]
            n = L + 1
            
            V_A = kwargs["V_A"]
            V_B = kwargs["V_B"]
            omega = kwargs["omega"]
            
            
            ### Simulate true volumes and rates ###
            
            true_volumes = get_true_volumes(K, V_A, V_B)
            
            true_rates = simulate_ehrenfest_rates(
                omega=omega, V_A=V_A, V_B=V_B, L=L, K=K
            )
            
            
            ### Define Ehrenfest SSM ###
            
            mu0  = true_volumes[0].reshape(-1)
            var0 = np.array([0.25, 0.25])
            
            y_init = get_rw_all_state_p_initial_config(J=J, p=n, n=n)
            
            ehrenfest_ssm = EhrenfestSSM_BV(
                L=L, delta_t=delta_t, J=J, C=C,
                mu0=mu0, var0=var0, omega=omega,
                y_init=y_init,
                k_verbose=True, k_verbose_interval=20, 
            )
            
            y_init = ehrenfest_ssm.y_init
            
            
            ### Simulate data ###
            
            data = simulate_data(
                true_rates=true_rates, n=n, J=J, delta_t=delta_t,
                y_init=y_init
            )
            
            
            ### Run bootstrap particle filter ###
            
            ds_boot, pf_boot = run_particle_filter_bv(
                ehrenfest_ssm=ehrenfest_ssm,
                data=data,
                N=N,
                k_series=k_series,
                also_return_pf_boot=True,
            )
            
            
            ### Run particle smoother ###
            
            smooth_trajectories, smooth_quantiles = run_particle_smoother_bv(
                pf_boot, M=N
            )
            
            
            ### Store run results ###
            
            group_results[run_idx] = {
                "k_series": k_series,
                "time_series": time_series,
                "true_volumes": true_volumes,
                "true_rates": true_rates,
                "data": data,
                "ds_boot": ds_boot,
                "smooth_trajectories": smooth_trajectories,
                "smooth_quantiles": smooth_quantiles
            }
            
            
        else: # 2-State CTMC Simulation Study
            
            n = 2
            
            ### Simulate true rates ###
            
            true_rates = simulate_sigmoid_and_abrupt_rates(K=K, b2=5)
            
            
            ### Define CTMC SSM ###
            
            mu0  = true_rates[0].reshape(-1) + np.array([-0.4, 0.3])
            var0 = np.array([1, 1])
            
            ctmc_ssm = CTMC(
                mu0=mu0, var0=var0, n=n, delta_t=delta_t, J=J, C=C,
                k_verbose=True, k_verbose_interval=10
            )
            
            y_init = ctmc_ssm.y_init
            
            
            ### Simulate data ###
            
            data = simulate_data(
                true_rates=true_rates, n=n, J=J, delta_t=delta_t,
                y_init=y_init
            )
            
            
            ### Store true transition rates in pandas dataframe ###
            
            true_rates_df = make_true_rates_dataframe(
                true_rates=true_rates, n=n
            )
            
            
            ### Run bootstrap particle filter ###
            
            ds_boot, pf_boot = run_particle_filter(
                ctmc_ssm=ctmc_ssm,
                data=data,
                N=N,
                k_series=k_series,
                also_return_pf_boot=True,
            )
            
            
            ### Run particle smoother ###
            
            smooth_trajectories, smooth_quantiles = run_particle_smoother(
                pf=pf_boot, M=N, k_series=k_series,
                lam_coords=ds_boot["X"].coords["lam"].values
            )
            
            
            ### Store run results ###
            
            group_results[run_idx] = {
                "k_series": k_series,
                "time_series": time_series,
                "true_rates_df": true_rates_df,
                "data": data,
                "ds_boot": ds_boot,
                "smooth_trajectories": smooth_trajectories,
                "smooth_quantiles": smooth_quantiles
            }
    
    
    return group_results

