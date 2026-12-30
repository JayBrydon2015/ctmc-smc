![logo_ctmc](logo_ctmc.png)

# ctmc-smc

Bayesian inference of time-dependent generator paths of continuous-time Markov chains via sequential Monte Carlo methods.

## About this branch

This branch contains the code for the parakeet dataset study, which was explored as part of the research but is not included in the current paper. The extra code for this study is in `paper_parakeets_study/`.

The dataset is available from [Dryad](https://doi.org/10.5061/dryad.dz08kpsdk) and is described in the following publication:

Gellé, A., Nicoll, M. A., Kettel, E. F., Pernetta, A. P., Gath, H., Groombridge, J., ... & Tollington, S. (2026). *Demographic responses to population recovery illustrated by 30 years of monitoring a once critically endangered parrot*. Journal of Applied Ecology, 63(8), e70523.

## Dependencies and installation

All required dependencies are listed in `environment.yml`.

To recreate the Conda environment:

```bash
conda env create -f environment.yml
conda activate ctmc-smc
```
