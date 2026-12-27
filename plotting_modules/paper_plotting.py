# -*- coding: utf-8 -*-

"""

Plot generation for the paper.

"""


#### IMPORTS ####

import numpy as np
from math import log10
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import seaborn as sns
from plotting_modules.plotting_config import (
    PAPER_PLOTS_ROOT_DIR, TEXTWIDTH_IN, FONT_SIZE, TICK_FONT_SIZE
)
from plotting_modules.plotting_helper_functions import (
    get_latex_rate_symbol, apply_font_sizes
)
from ctmc_modules.functions import get_p_q_from_lam_col_name


#### CONSTANTS ####

SS1_PLOTS_ROOT_DIR = PAPER_PLOTS_ROOT_DIR / "ss1"
SS2_PLOTS_ROOT_DIR = PAPER_PLOTS_ROOT_DIR / "ss2"
SS1_PLOTS_ROOT_DIR.mkdir(exist_ok=True, parents=True)
SS2_PLOTS_ROOT_DIR.mkdir(exist_ok=True, parents=True)


#### Plotting functions ####


def plot_true_rates_ss1(true_rates_df, time_series, fig_size_scalar=0.72):
    """Plot true rates from the first simulation study."""
    
    lw=2
    alpha=1
    
    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(fig_size_scalar * TEXTWIDTH_IN, fig_size_scalar * 2)
    )
    
    ## Left plot: L_1_2 ##
    left_col = true_rates_df.columns[0]
    p, q = get_p_q_from_lam_col_name(left_col)
    cur_color = "royalblue"
    ax1.plot(
        time_series,
        true_rates_df[left_col],
        label=get_latex_rate_symbol(
            p, q
        )[0],
        color=cur_color,
        lw=lw,
        alpha=alpha
    )
    ax1.set_xlabel("time")
    ax1.set_ylim(0, 5.5)
    ax1.set_yticks([0, 1, 2, 3, 4, 5])
    ax1.legend()
    
    ## Right plot: L_2_1 ##
    right_col = true_rates_df.columns[1]
    p, q = get_p_q_from_lam_col_name(right_col)
    cur_color = "orange"
    ax2.plot(
        time_series,
        true_rates_df[right_col],
        label=get_latex_rate_symbol(
            p, q
        )[0],
        color=cur_color,
        lw=lw,
        alpha=alpha
    )
    ax2.set_xlabel("time")
    ax2.set_ylim(0, 5.5)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.legend()
    
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    plot_path = SS1_PLOTS_ROOT_DIR / "true_rates.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_volumes_and_true_rates(
        *, true_rates_df, k_series, time_series, K, V_A, V_B
    ):
    """Plot box volumes and true rates side-by-side (second SS)."""
    
    lw = 2
    alpha = 0.8
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2))

    ## Left: box volumes ##
    V_A_points = V_A(k_series, K)
    V_B_points = V_B(k_series, K)
    ax1.plot(
        time_series,
        V_A_points,
        label="Box A",
        color="orange",
        lw=lw,
        ls="--",
        alpha=alpha
    )
    ax1.plot(
        time_series,
        V_B_points,
        label="Box B",
        color="royalblue",
        lw=lw,
        ls=":",
        alpha=alpha
    )
    ax1.set_xlabel("time")
    ax1.set_ylabel("Volume")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Box volumes")
    ax1.legend()
    
    ## Right: true transition rates ##
    for col in true_rates_df.columns:
        p, q = get_p_q_from_lam_col_name(col)
        if p > q:
            cur_color = "orange"
            ls="--"
        else:
            cur_color = "royalblue"
            ls=":"
        ax2.plot(
            time_series,
            true_rates_df[col],
            label=get_latex_rate_symbol(
                p, q
            )[0],
            color=cur_color,
            lw=lw,
            ls=ls,
            alpha=alpha
        )
    legend_handles = [
        Line2D(
            [0], [0],
            color="orange",
            lw=lw,
            ls="--",
            alpha=alpha,
            label=r"$\lambda^{p \to (p-1)}$"
        ),
        Line2D(
            [0], [0],
            color="royalblue",
            lw=lw,
            ls=":",
            alpha=alpha,
            label=r"$\lambda^{p \to (p+1)}$"
        )
    ]
    ax2.legend(handles=legend_handles)
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("time")
    ax2.set_ylabel("Rate")
    ax2.set_title("Transition rates")
    
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    plot_path = SS2_PLOTS_ROOT_DIR / "true_volumes_and_rates.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_filtering_or_smoothing_bandplots_all_runs(*,
        group_quantiles: list,
        group_time_series: list,
        if_smoothing: bool,
        if_ehrenfest: bool,
        group_true_rates_df: list = None, # Pass in iff if_ehrenfest == False
        group_true_volumes:  list = None, # Pass in iff if_ehrenfest == True
    ):
    """
    Plots the filtering (or smoothing) central 90% band plots for each run.
    Each row corresponds with a run; each column with one of the two
    transition rates in the first simulation study or one of the box volumes
    in the second.
    """
    
    num_runs = len(group_quantiles)
    
    fig, axes = plt.subplots(
        num_runs, 2,
        figsize=(TEXTWIDTH_IN, 1.5*num_runs)
    )
    
    col1_title = (
        r"$V^{(A)}$"
        if if_ehrenfest else
        get_latex_rate_symbol(1, 2)[0]
    )
    col2_title = (
        r"$V^{(B)}$"
        if if_ehrenfest else
        get_latex_rate_symbol(2, 1)[0]
    )
    
    band_colour = "blue" if if_smoothing else "green"
    median_label = "Smoothing median" if if_smoothing else "Filtering median"
    
    for run_idx in range(num_runs):
        
        run_quantiles = group_quantiles[run_idx]
        time_series = group_time_series[run_idx]
        t_max = time_series[-1]
        
        for i in range(2):
        
            if if_ehrenfest:
                
                vol = "V_A" if i == 0 else "V_B"
                
                lq =     run_quantiles.sel(volume=vol, quantile=0.05)
                median = run_quantiles.sel(volume=vol, quantile=0.5)
                uq =     run_quantiles.sel(volume=vol, quantile=0.95)
                
                true_val_label = "True volume"
                
                cur_true_volumes = np.vstack(group_true_volumes[run_idx])
                
            else:
                
                lam = "L_1_2" if i == 0 else "L_2_1"
                
                lq     = run_quantiles.sel(lam=lam, quantile=0.05)
                median = run_quantiles.sel(lam=lam, quantile=0.5)
                uq     = run_quantiles.sel(lam=lam, quantile=0.95)
                
                true_val_label = "True rate"
            
            cur_true_values_to_plot = (
                cur_true_volumes[:, i]
                if if_ehrenfest else
                group_true_rates_df[run_idx][lam].values
            )
            
            axes[run_idx, i].plot(
                time_series,
                cur_true_values_to_plot,
                label=true_val_label,
                color="red",
                alpha=0.7
            )
            
            axes[run_idx, i].plot(
                time_series,
                median,
                label=median_label,
                color=band_colour,
                alpha=0.7
            )
            
            axes[run_idx, i].fill_between(
                time_series,
                y1=lq,
                y2=uq,
                color=band_colour,
                alpha=0.3
            )
    
    axes[0, 0].set_title(col1_title)
    axes[0, 1].set_title(col2_title)
    
    for ax in axes.flat:
        ax.set_xlim(0, t_max)
        ax.set_xticks(
            [0, t_max / 3, 2 * t_max / 3, t_max]
        )
        ax.set_ylim(bottom=-0.2)
        ax.yaxis.set_major_locator(MultipleLocator((
            1 if if_ehrenfest else 2
        )))
    
    for ax in axes[-1]:
        ax.set_xlabel("time")
    
    y_label = "Volume" if if_ehrenfest else "Rate"
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label)
    
    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        fontsize=FONT_SIZE
    )
    
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    plt.subplots_adjust(
        wspace=0.12,
        hspace=0.3
    )
    
    plot_path = (
        (SS2_PLOTS_ROOT_DIR if if_ehrenfest else SS1_PLOTS_ROOT_DIR)
        /
        ("smoothing_bp.pdf" if if_smoothing else "filtering_bp.pdf")
    )
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_ess(*,
        ess, time_series, N, fig_width_scaler=0.8,
        ss_num: int, run_num: int
    ):
    """Plots filtering ESS over time."""
    Y = int(log10(N))
    X = int(N / (10**Y))
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN * fig_width_scaler, 1.4))
    ax.plot(time_series, ess, color="red")
    ax.set_xlabel("time")
    ax.set_ylabel("ESS")
    padding = 0.3 * 10**Y  # 5% of one tick interval
    ax.set_ylim(-padding, (X + 0.2) * 10**Y)
    ax.set_yticks(np.arange(0, X + 1, 2) * 10**Y)
    ax.set_yticklabels(range(0, X + 1, 2))
    ax.text(
        0, 1.02, rf"$\times 10^{{{Y}}}$",
        transform=ax.transAxes,
        ha="left", va="bottom"
    )
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    if ss_num == 1:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    else:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    plot_path = ss_plots_root_dir / f"ess_run{run_num}.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_ess_sidebyside(*,
        ess1, ess2, time_series1, time_series2, N1, N2,
        ss_num: int, left_run_num: int, right_run_num: int,
        left_run_title: str, right_run_title: str
    ):
    """Plots two filtering ESS's over time side-by-side."""
    
    Y1 = int(log10(N1))
    X1 = int(N1 / (10**Y1))
    Y2 = int(log10(N2))
    X2 = int(N2 / (10**Y2))
    
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXTWIDTH_IN, 1.4)
    )
    
    ## Left ESS: run_num1 ##
    ax1.plot(time_series1, ess1, color="red")
    ax1.set_xlabel("time")
    ax1.set_ylabel("ESS")
    ax1.set_ylim(-0.3 * 10**Y1, (X1 + 0.2) * 10**Y1)
    ax1.set_yticks(np.arange(0, X1 + 1, 2) * 10**Y1)
    ax1.set_yticklabels(range(0, X1 + 1, 2))
    ax1.text(
        0, 1.02, rf"$\times 10^{{{Y1}}}$",
        transform=ax1.transAxes,
        ha="left", va="bottom"
    )
    ax1.set_title(left_run_title)
    
    ## Right ESS: run_num2 ##
    ax2.plot(time_series2, ess2, color="red")
    ax2.set_xlabel("time")
    ax2.set_ylim(-0.3 * 10**Y2, (X2 + 0.2) * 10**Y2)
    ax2.set_yticks(np.arange(0, X2 + 1, 2) * 10**Y2)
    ax2.set_yticklabels(range(0, X2 + 1, 2))
    ax2.text(
        0, 1.02, rf"$\times 10^{{{Y2}}}$",
        transform=ax2.transAxes,
        ha="left", va="bottom"
    )
    ax2.set_title(right_run_title)
    
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    if ss_num == 1:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    else:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    plot_path = (
        ss_plots_root_dir / f"ess_runs_{left_run_num}_{right_run_num}.pdf"
    )
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_state_proportions(*,
        data, time_series, n,
        ss_num: int, run_num: int
    ):
    """Plot the state proportions over time."""
    
    counts = np.array([
        np.bincount(data_k.reshape(-1), minlength=n)
        for data_k in data
    ])
    proportions = (
        counts /
        np.array([len(data_k.reshape(-1)) for data_k in data])[:, None]
    )
    t_max = time_series[-1]
    labels = [f"{value + 1}" for value in range(n)]
    
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.2))
    ax.stackplot(
        time_series,
        proportions.T,
        labels=labels,
        alpha=0.7,
        edgecolor="white",
        linewidth=1
    )
    ax.set_xlabel("time")
    ax.set_ylabel("Proportion")
    ax.set_xlim(0, t_max)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.legend(
        ncols=n,
        title="State",
        loc="lower right",
        framealpha=0.5
    )
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    if ss_num == 1:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    elif ss_num == 2:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    else:
        raise ValueError("ss_num should be 1 or 2.")
    plot_path = ss_plots_root_dir / f"sp_run{run_num}.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_data(*,
        data, time_series, n, fig_width_scaler=1,
        ss_num: int, run_num: int
    ):
    """Plots data over time."""
    
    data = np.vstack(data) + 1
    
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN * fig_width_scaler, 2))
    ax.plot(time_series, data, color="blue")
    ax.set_xlabel("time")
    ax.set_ylabel("State")
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    if ss_num == 1:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    elif ss_num == 2:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    else:
        raise ValueError("ss_num should be 1 or 2.")
    plot_path = ss_plots_root_dir / f"data_run{run_num}.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_2d_kde_contour(*,
        X1, X2, W=None, X1_label: str, X2_label: str, k:int,
        if_ehrenfest: bool = False, fig_size_scalar: float = 0.5
    ):
    """ 2D (weighted) KDE contour plot. """
    
    if not if_ehrenfest:
        # Convert X1 and X2 labels from L_p_q to Latex expression
        X1_label, _ = get_latex_rate_symbol(
            *get_p_q_from_lam_col_name(X1_label)
        )
        X2_label, _ = get_latex_rate_symbol(
            *get_p_q_from_lam_col_name(X2_label)
        )
    else:
        # V_A, V_B to Latex expressions
        X1_label = rf"$V^{{({X1_label[-1]})}}$"
        X2_label = rf"$V^{{({X2_label[-1]})}}$"
    
    fig, ax = plt.subplots(1, 1, figsize=(
        fig_size_scalar * TEXTWIDTH_IN, fig_size_scalar * TEXTWIDTH_IN
    ))
    sns.kdeplot(
        x=X1, y=X2, weights=W, fill=True, levels=15,
        cmap="Blues", alpha=1, ax=ax,
    )
    ax.set_xlabel(X1_label)
    ax.set_ylabel(X2_label)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    if not if_ehrenfest:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    else:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    plot_path = ss_plots_root_dir / f"2d_kde_k{k}.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_2d_kde_contour_3_lots(*,
        X1: list, X2: list, W: list = None, true_values: list,
        X1_label: str, X2_label: str, k: list[int], run_num: int,
        if_smoothing: bool, if_ehrenfest: bool
    ):
    """
    Three lots of 2D (weighted) KDEs, side-by-side.
    
    Inputs
    ------
    X1/X2: list of length 3 containing the X1/X2 values.
    W: list of length 3 containing the weights (None if no weights).
    true_values: list of length 3 containing the true values.
    X1_label/X2_label: "L_p_q" or "V_A"/"V_B" (for Ehrenfest model study).
    k: list of length 3 containing the k values corresponding to each plot.
    run_num: the run number.
    if_smoothing: True if X1/X2 are smoothing values; False if filtering.
    if_ehrenfest: True if Ehrenfest model study; False otherwise.
    """
    
    if W is None:
        W = [None for _ in range(len(k))]
    assert len(X1) == len(X2) == len(W) == len(k)
    if not if_ehrenfest:
        # L_p_q to Latex expression
        X1_label, _ = get_latex_rate_symbol(
            *get_p_q_from_lam_col_name(X1_label)
        )
        X2_label, _ = get_latex_rate_symbol(
            *get_p_q_from_lam_col_name(X2_label)
        )
    else:
        # V_A, V_B to Latex expressions
        X1_label = rf"$V^{{({X1_label[-1]})}}$"
        X2_label = rf"$V^{{({X2_label[-1]})}}$"
    
    fig, axes = plt.subplots(1, 3, figsize=(
        TEXTWIDTH_IN, TEXTWIDTH_IN / 3.5
    ), sharex=True, sharey=True)
    for i, ax in enumerate(axes):
        sns.kdeplot(
            x=X1[i], y=X2[i], weights=W[i], fill=True, levels=15,
            cmap="Blues", alpha=1, ax=ax,
        )
        ax.scatter(
            x=[true_values[i][0]], y=[true_values[i][1]], color="red",
            alpha=0.7, marker="x", s=50, linewidths=1, zorder=5
        )
        ax.set_xlabel(X1_label)
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_title(f"$k={k[i]}$")
    axes[0].set_ylabel(X2_label)
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    
    if not if_ehrenfest:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    else:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    smc_type = "smooth" if if_smoothing else "filt"
    plot_path = (
        ss_plots_root_dir /
        f"2d_kde_{smc_type}_run{run_num}_k_{k[0]}_{k[1]}_{k[2]}.pdf"
    )
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def plot_corr_and_2d_kde_contour_sidebyside(*,
        corr, time_series, X1, X2, W=None, X1_label: str, X2_label: str,
        k: int, if_ehrenfest: bool = False
    ):
    """
    Correlations of lams/volumes over time & (weighted) 2D KDE
    contour plot at k.
    """
    
    if not if_ehrenfest:
        # Convert X1 and X2 labels from L_p_q to Latex expression
        X1_label, _ = get_latex_rate_symbol(
            *get_p_q_from_lam_col_name(X1_label)
        )
        X2_label, _ = get_latex_rate_symbol(
            *get_p_q_from_lam_col_name(X2_label)
        )
    else:
        # V_A, V_B to Latex expressions
        X1_label = rf"$V^{{({X1_label[-1]})}}$"
        X2_label = rf"$V^{{({X2_label[-1]})}}$"
    
    fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.6, 1], figsize=(
        TEXTWIDTH_IN, TEXTWIDTH_IN / 3
    ))
    
    ## Left: correlation over time ##
    ax1.plot(time_series, corr, color="mediumorchid")
    ax1.set_xlabel("time")
    ax1.set_ylabel("linear correlation")
    
    ## Right: 2D KDE contour plot ##
    sns.kdeplot(
        x=X1,
        y=X2,
        weights=W,
        fill=True,
        levels=15,
        cmap="Blues",
        alpha=1,
        ax=ax2,
    )
    ax2.set_xlabel(X1_label)
    ax2.set_ylabel(X2_label)
    
    for ax in (ax1, ax2): ax.set_ylim(bottom=0)
    ax1.set_xlim(time_series[0], time_series[-1])
    ax2.set_xlim(left=0)
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    plt.subplots_adjust(wspace=0.26)
    
    if not if_ehrenfest:
        ss_plots_root_dir = SS1_PLOTS_ROOT_DIR
    else:
        ss_plots_root_dir = SS2_PLOTS_ROOT_DIR
    plot_path = ss_plots_root_dir / f"corr_2d_kde_k{k}.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

