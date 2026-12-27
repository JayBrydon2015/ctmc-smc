# -*- coding: utf-8 -*-

"""

Testing.

"""

import numpy as np
import matplotlib.pyplot as plt
from ctmc_modules.functions import (
    get_k_series, get_time_series, make_true_rates_dataframe
)
from paper_parakeets_study.functions import (
    simulate_const_rates_parakeets_study,
    simulate_data_parakeets_study,
    run_particle_filter
)
from paper_parakeets_study.parakeets_ssms import ParakeetsSSM
from plotting_modules.simple_plotting import (
    plot_ess, plot_central_90_bandplots
)

N = 20000

n = 4
J = 5000
delta_t = 1
C = 0.01
mu = np.array([1, 0.1, 1, 0.1, 1, 0.1])
K = 21
k_series = get_k_series(K)
time_series = get_time_series(delta_t, k_series)

mu0 = mu.copy()
var0 = np.array([0.25, 0.01, 0.25, 0.01, 0.25, 0.01])

# p_PB, p_B, p_NB
p_detect = np.array([1, 1, 1])

# Half have fledging year k=1; half have fledging year k=2
fledging_years_norm = np.concat(
    [np.full(J // 2, 1), np.full(J // 2 + J % 2, 2)]
)

true_rates = simulate_const_rates_parakeets_study(mu=mu, K=K)
data = simulate_data_parakeets_study(
    true_rates=true_rates, J=J, p_detect=p_detect,
    fledging_years_norm=fledging_years_norm
)
true_rates_df = make_true_rates_dataframe(
    true_rates=true_rates, n=n
)

parakeets_ssm = ParakeetsSSM(
    J=J, C=C, mu0=mu0, var0=var0, inferred_detect_probs=p_detect,
    fledging_years_norm=fledging_years_norm, k_verbose=True
)

rates_of_interest = parakeets_ssm.rates_of_interest
true_rates_df = true_rates_df[[f"L_{p}_{q}" for p, q in rates_of_interest]]

ds_boot, pf_boot = run_particle_filter(
    parakeets_ssm=parakeets_ssm, data=data, N=N, k_series=k_series,
    also_return_pf_boot=True
)

# %%

## Band plots: filtering ##

plot_central_90_bandplots(
    ds_boot["lams_quantiles"], true_rates_df, time_series
)

## ESS ##

plot_ess(ds_boot["ESS"])

## State proportions over time ##

counts = np.array([
    np.bincount(data_k.reshape(-1), minlength=n+1)
    for data_k in data
])
proportions = (
    counts /
    np.array([len(data_k.reshape(-1)) for data_k in data])[:, None]
)

fig, ax = plt.subplots()
labels = [f"{value + 1}" for value in range(n+1)]
ax.stackplot(
    time_series, proportions.T, labels=labels,
    alpha=0.7, edgecolor="white", linewidth=1
)
ax.set_xlabel("time")
ax.set_ylabel("Proportion")
t_max = time_series[-1]
ax.set_xlim(0, t_max)
ax.set_ylim(0, 1)
ax.set_yticks([0.0, 0.5, 1.0])
ax.legend(ncols=n+1, title="State", loc="lower right", framealpha=0.5)
plt.show()

