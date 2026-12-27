# -*- coding: utf-8 -*-

"""

Simulation Study #1: Two-State CTMC

"""


#### IMPORTS ####

from ctmc_modules.transition_rates_simulation import (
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
    plot_state_proportions,
    plot_2d_kde_contour_3_lots
)


#### CONSTANTS ####

PLOT_EXTRAS = False


#### Define parameters in each run ####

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

if True:
    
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
        group_results[run_idx]["ds_smooth"]["X_quantiles"]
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

run_num1 = 3
run_num2 = 4

plot_ess_sidebyside(
    ess1=group_results[run_num1-1]["ds_boot"]["ESS"],
    ess2=group_results[run_num2-1]["ds_boot"]["ESS"],
    time_series1=group_results[run_num1-1]["time_series"],
    time_series2=group_results[run_num2-1]["time_series"],
    N1=N_GLOB, N2=N_GLOB, ss_num=1,
    left_run_num=run_num1, right_run_num=run_num2,
    left_run_title=rf"$C={{{run_params_dict['C'][run_num1-1]}}}$",
    right_run_title=rf"$C={{{run_params_dict['C'][run_num2-1]}}}$",
)


#### Plot state proportions (one run) ####

run_num = 3

plot_state_proportions(
    data=group_results[run_num-1]["data"],
    time_series=group_results[run_num-1]["time_series"],
    n=n, ss_num=1, run_num=run_num
)


#### 3x 2D KDE plots (one run) ####

X1_label = "L_1_2"
X2_label = "L_2_1"

run_num = 3

K = run_params_dict["K"][run_num-1]; assert K == 101
k_series = get_k_series(K)
k_list = [8, 13, 27] # k values corresponding to each plot

plot_2d_kde_contour_3_lots(
    X1=[
        group_results[run_num-1]["ds_smooth"]["X"].sel(lam=X1_label, k=k)
        for k in k_list
    ],
    X2=[
        group_results[run_num-1]["ds_smooth"]["X"].sel(lam=X2_label, k=k)
        for k in k_list
    ],
    W=None,
    true_values=[
        group_results[run_num-1]["true_rates_df"].iloc[k-1].values
        for k in k_list
    ],
    X1_label=X1_label, X2_label=X2_label, k=k_list, run_num=run_num,
    if_smoothing=True, if_ehrenfest=False
)

