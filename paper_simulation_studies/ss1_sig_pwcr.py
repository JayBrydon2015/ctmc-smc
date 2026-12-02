# -*- coding: utf-8 -*-

"""

Simulation Study #1: Two-State CTMC

Particle filtering and smoothing for inferring the Sigmoid & PWC transition
rates.

"""


#### IMPORTS ####

from true_rates_data_simulation.true_rates_simulation_functions import (
    simulate_sigmoid_and_abrupt_rates
)

from ctmc_modules.functions import (
    get_k_series, get_time_series, make_true_rates_dataframe
)

from paper_simulation_studies.functions import (
    generate_group_results
)

from plotting_modules.paper_plotting import (
    plot_true_rates_ss1,
    plot_filtering_or_smoothing_bandplots_all_runs,
    plot_ess_sidebyside,
    plot_state_proportions
)


#### CONSTANTS ####

PLOT_EXTRAS = False


#### Define parameters used in each run ####

n = 2

# Number of particles & smoothing trajectories in every run
N_GLOB = 500000

# Each column refers to the parameters of a particular run
# t_K - t_1 == 3 <==> (K - 1) * delta_t == 3
run_params_dict = {
    "K":       [101,    101,    101,    101,    ],
    "J":       [1,      10,     1000,   1000,   ],
    "delta_t": [0.03,   0.03,   0.03,   0.03,   ],
    "C":       [2,      2,      2,      0.5,    ],
    "N":       [N_GLOB, N_GLOB, N_GLOB, N_GLOB, ],
}

num_runs = len(run_params_dict["K"])
assert all(len(value) == num_runs for value in run_params_dict.values())


#### Plot true rates ####

if False:
    
    K = 301
    delta_t = 0.01
    time_series = get_time_series(delta_t, get_k_series(K))
    
    true_rates = simulate_sigmoid_and_abrupt_rates(K=K, b2=5)
    true_rates_df = make_true_rates_dataframe(true_rates=true_rates, n=n)
    
    plot_true_rates_ss1(true_rates_df, time_series)


#### Generate results of the group of runs ####

group_results = generate_group_results(
    run_params_dict=run_params_dict,
    if_ehrenfest=False
)


#### Filtering and smoothing band plots ####

group_filt_quantiles = []
group_smooth_quantiles = []
group_time_series = []
group_true_rates_df = []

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
    
    group_true_rates_df.append(
        group_results[run_idx]["true_rates_df"]
    )

plot_filtering_or_smoothing_bandplots_all_runs(
    group_quantiles=group_filt_quantiles,
    group_time_series=group_time_series,
    if_smoothing=False,
    if_ehrenfest=False,
    group_true_rates_df=group_true_rates_df
)

plot_filtering_or_smoothing_bandplots_all_runs(
    group_quantiles=group_smooth_quantiles,
    group_time_series=group_time_series,
    if_smoothing=True,
    if_ehrenfest=False,
    group_true_rates_df=group_true_rates_df
)


#### Plot ESS side-by-side for two runs ####

idx1 = 2
idx2 = 3

plot_ess_sidebyside(
    ess1=group_results[idx1]["ds_boot"]["ESS"],
    ess2=group_results[idx2]["ds_boot"]["ESS"],
    time_series1=group_results[idx1]["time_series"],
    time_series2=group_results[idx2]["time_series"],
    N1=N_GLOB, N2=N_GLOB, ss_num=1,
    left_run_num=idx1+1, right_run_num=idx2+1,
    left_run_title=rf"$C={{{run_params_dict['C'][idx1]}}}$",
    right_run_title=rf"$C={{{run_params_dict['C'][idx2]}}}$",
)


### Plot state proportions (one run) ###

idx = 2

plot_state_proportions(
    data=group_results[idx]["data"],
    time_series=group_results[idx]["time_series"],
    n=n, ss_num=1, run_num=idx+1
)

