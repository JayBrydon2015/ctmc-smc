# -*- coding: utf-8 -*-

"""

Generate results for parakeets study.

"""


#### IMPORTS ####

import numpy as np

from paper_parakeets_study.functions import generate_group_results

from paper_parakeets_study.plotting_functions import band_plots_fs_one_run


#### Run parameters ####

IGNORE_SMOOTHING = True

N_GLOB = 10000

mu0 = np.array([0.5, 0.1, 0.5, 0.1, 0.5, 0.1])
var0 = np.array([0.25, 0.01, 0.25, 0.01, 0.25, 0.01])

beta_a = np.array([3, 3, 3])
beta_b = np.array([2, 2, 2])

run_params_dict = {
    "N":      [N_GLOB, ],
    "C":      [0.1,    ],
    "mu0":    [mu0,    ],
    "var0":   [var0,   ],
    "beta_a": [beta_a, ],
    "beta_b": [beta_b, ],
}

num_runs = len(run_params_dict["N"])
assert all(len(value) == num_runs for value in run_params_dict.values())


#### Generate group results ####

group_results = generate_group_results(
    run_params_dict, ignore_smoothing=IGNORE_SMOOTHING
)


#### Filtering and smoothing band plots: transition rates ####

for run_idx in range(num_runs):
    
    ## Filtering ##
    
    band_plots_fs_one_run(
        quantiles=group_results[run_idx]["ds_boot"]["lams_quantiles"],
        time_series=group_results[run_idx]["time_series"],
        if_smoothing=False, if_detection_probs=False
    )
    
    ## Smoothing ##
    
    if not IGNORE_SMOOTHING:
    
        band_plots_fs_one_run(
            quantiles=group_results[run_idx]["smooth_quantiles"]["lams"],
            time_series=group_results[run_idx]["time_series"],
            if_smoothing=True, if_detection_probs=False
        )


#### Filtering and smoothing band plots: detection probabilities ####

for run_idx in range(num_runs):
    
    ## Filtering ##
    
    band_plots_fs_one_run(
        quantiles=group_results[run_idx]["ds_boot"]["p_quantiles"],
        time_series=group_results[run_idx]["time_series"],
        if_smoothing=False, if_detection_probs=True
    )
    
    ## Smoothing ##
    
    if not IGNORE_SMOOTHING:
    
        band_plots_fs_one_run(
            quantiles=group_results[run_idx]["smooth_quantiles"]["p"],
            time_series=group_results[run_idx]["time_series"],
            if_smoothing=True, if_detection_probs=True
        )


#### ESS plot ####









# %%

from plotting_modules.simple_plotting import plot_ess

plot_ess(group_results[0]["ds_boot"]["ESS"])





