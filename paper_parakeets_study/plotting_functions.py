# -*- coding: utf-8 -*-

"""

Plotting functions for Parakeets study.

"""


#### IMPORTS ####

import matplotlib.pyplot as plt
import xarray as xr

from ctmc_modules.functions import get_p_q_from_lam_col_name

from plotting_modules.plotting_config import (
    PAPER_PLOTS_ROOT_DIR, TEXTWIDTH_IN, FONT_SIZE, TICK_FONT_SIZE
)
from plotting_modules.plotting_helper_functions import (
    get_latex_rate_symbol, apply_font_sizes
)


#### CONSTANTS ####

PARAKEETS_PLOTS_DIR = PAPER_PLOTS_ROOT_DIR / "parakeets"
PARAKEETS_PLOTS_DIR.mkdir(exist_ok=True, parents=True)



#### Plotting functions ####


def band_plots_fs_one_run(*,
        quantiles: xr.DataArray, time_series, if_smoothing: bool,
        if_detection_probs: bool
    ):
    
    if not if_detection_probs:
        num_lams = 6 # Should be 6 CTMC transition rates
        lams = quantiles.lam.values
        assert lams.shape[0] == num_lams
    else:
        num_detect_probs = 3
        detect_probs = quantiles.p_state.values
        assert detect_probs.shape[0] == num_detect_probs
    
    n_cols = 1 if if_detection_probs else 2
    fig_width_scalar = 0.6 if if_detection_probs else 1
    
    fig, axes = plt.subplots(
        3, n_cols, figsize=(fig_width_scalar * TEXTWIDTH_IN, 4.5)
    )
    
    band_colour = "blue" if if_smoothing else "green"
    median_label = "Smoothing median" if if_smoothing else "Filtering median"
    
    t_min, t_max = time_series[0], time_series[-1]
    
    for idx, ax in enumerate(axes.flatten()):
        
        if not if_detection_probs:
            
            cur_lam = lams[idx]
            p, q = get_p_q_from_lam_col_name(cur_lam)
            subplot_title, _ = get_latex_rate_symbol(p, q)
            
            lq     = quantiles.sel(lam=cur_lam, quantile=0.05)
            median = quantiles.sel(lam=cur_lam, quantile=0.5)
            uq     = quantiles.sel(lam=cur_lam, quantile=0.95)
        
        else:
            
            cur_prob = detect_probs[idx]
            subplot_title = rf"$p_{{\text{{{cur_prob[2:]}}}}}$"
            
            lq     = quantiles.sel(p_state=cur_prob, quantile=0.05)
            median = quantiles.sel(p_state=cur_prob, quantile=0.5)
            uq     = quantiles.sel(p_state=cur_prob, quantile=0.95)
        
        ax.plot(
            time_series,
            median,
            label=median_label,
            color=band_colour,
            alpha=0.7
        )
        
        ax.fill_between(
            time_series,
            y1=lq,
            y2=uq,
            color=band_colour,
            alpha=0.3
        )
        
        ax.set_title(subplot_title, pad=(3 if if_detection_probs else 1))
        ax.set_xlim(t_min, t_max)
        if not if_detection_probs:
            ax.set_ylim(bottom=-0.1)
        else:
            ax.set_ylim((-0.1, 1.1))
            ax.set_yticks([0.0, 0.5, 1.0])
    
    if not if_detection_probs:
    
        for ax in axes[2, :]:
            ax.set_xlabel("time")
        
        for ax in axes[:, 0]:
            ax.set_ylabel("rate")
    
    else:
        axes[2].set_xlabel("time")
        for ax in axes:
            ax.set_ylabel("probability")
    
    # handles, labels = axes[0, 0].get_legend_handles_labels()

    # fig.legend(
    #     handles, labels,
    #     loc='lower center',
    #     bbox_to_anchor=(0.5, 0.03),
    #     ncol=2,
    #     fontsize=FONT_SIZE
    # )
    
    # plt.tight_layout(rect=[0, 0.06, 1, 1])
    
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    plt.subplots_adjust(
        wspace=0.18,
        hspace=0.5
    )
    
    if not if_detection_probs:
        plot_name = (
            "smoothing_bp.pdf" if if_smoothing else "filtering_bp.pdf"
        )
    else:
        plot_name = (
            "smoothing_bp_dp.pdf" if if_smoothing else "filtering_bp_dp.pdf"
        )
    
    plot_path = (
        PARAKEETS_PLOTS_DIR / plot_name
    )
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

