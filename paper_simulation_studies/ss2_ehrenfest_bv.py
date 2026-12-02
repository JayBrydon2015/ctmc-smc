# -*- coding: utf-8 -*-

"""

Simulation Study #2: Ehrenfest Model

Particle filtering and smoothing for inferring the box volumes over time.

"""


#### IMPORTS ####

import numpy as np

from true_rates_data_simulation.true_rates_simulation_functions import (
    get_true_volumes,
    simulate_ehrenfest_rates
)

from ctmc_modules.functions import (
    get_k_series, get_time_series,
    make_true_rates_dataframe,
)

from paper_simulation_studies.functions import (
    generate_group_results
)

from plotting_modules.paper_plotting import (
    plot_volumes_and_true_rates,
    plot_filtering_or_smoothing_bandplots_all_runs,
    plot_state_proportions
)


#### CONSTANTS ####

PLOT_EXTRAS = False


#### Box volume functions and parameters ####

def V_A(k, K):
    return np.ones_like(K) * (
        (k <= K / 3) +
        (k > 2 * K / 3) * 0.5 +
        (k > K / 3) * (k <= 2 * K / 3) * (1.5 - 1.5 * k / K)
    )

def V_B(k, K):
    return np.ones_like(k)

omega = np.array([1, 1])

# Number of particles & smoothing trajectories in every run
N_GLOB = 500000

# Each column refers to the parameters of a particular run
# t_K - t_1 == 3 <==> (K - 1) * delta_t == 3
run_params_dict = {
    "L":       [18,     4,      4,      ],
    "K":       [101,    101,    31,     ],
    "J":       [100,    100,    100,    ],
    "delta_t": [0.03,   0.03,   0.1,    ],
    "C":       [0.1,    0.1,    0.1,    ],
    "N":       [N_GLOB, N_GLOB, N_GLOB, ],
}

num_runs = len(run_params_dict["K"])
assert all(len(value) == num_runs for value in run_params_dict.values())


#### Plot true rates and box volumes ####

if True:
    
    L = 4
    K = 301
    delta_t = 0.01
    k_series = get_k_series(K)
    time_series = get_time_series(delta_t, k_series)
    
    true_volumes = get_true_volumes(K, V_A, V_B)
    
    true_rates = simulate_ehrenfest_rates(
        omega=omega, V_A=V_A, V_B=V_B, L=L, K=K
    )
    
    true_rates_df = make_true_rates_dataframe(true_rates=true_rates, n=L+1)
    
    rate_labels_of_interest = set((
        [f"L_{p}_{p+1}" for p in range(1, L+1)] +
        [f"L_{p+1}_{p}" for p in range(1, L+1)]
    ))
    
    true_rates_df = true_rates_df[[
        col for col in true_rates_df.columns
        if col in rate_labels_of_interest
    ]]
    
    plot_volumes_and_true_rates(
        true_rates_df=true_rates_df,
        k_series=k_series,
        time_series=time_series,
        K=K, V_A=V_A, V_B=V_B
    )


#### Generate results of the group of runs ####

group_results = generate_group_results(
    run_params_dict=run_params_dict,
    if_ehrenfest=True,
    V_A=V_A, V_B=V_B, omega=omega
)


#### Filtering and smoothing band plots ####

group_filt_quantiles = []
group_smooth_quantiles = []
group_time_series = []
group_true_volumes = []

for run_idx in group_results.keys():
    
    group_filt_quantiles.append(
        group_results[run_idx]["ds_boot"]["X_quantiles"]
    )
    
    group_smooth_quantiles.append(
        group_results[run_idx]["smooth_quantiles"]
    )
    
    group_time_series.append(
        group_results[run_idx]["time_series"]
    )
    
    group_true_volumes.append(
        group_results[run_idx]["true_volumes"]
    )

plot_filtering_or_smoothing_bandplots_all_runs(
    group_quantiles=group_filt_quantiles,
    group_time_series=group_time_series,
    if_smoothing=False,
    if_ehrenfest=True,
    group_true_volumes=group_true_volumes
)

plot_filtering_or_smoothing_bandplots_all_runs(
    group_quantiles=group_smooth_quantiles,
    group_time_series=group_time_series,
    if_smoothing=True,
    if_ehrenfest=True,
    group_true_volumes=group_true_volumes
)


### Plot state proportions (one run) ###

idx = 1

plot_state_proportions(
    data=group_results[idx]["data"],
    time_series=group_results[idx]["time_series"],
    n=run_params_dict["L"][idx] + 1,
    ss_num=2, run_num=idx+1
)

