# Timescape vs. Dark Energy

The following repo is my dissertation research project comparing the Timescape and (Dynamical) Dark Energy models of cosmology - one explains the expansion of the universe as the compounding effect of spatial curvature differences in different domains (hence causing time dilation and distorted observations), and the other reasons that the expansion is instead driven by some other component of the universe that is not described by the behaviour of matter or light, either constant or changing in time. These dark energy models are termed $`\Lambda`$CDM or LCDM for the standard constant dark energy case, or $`w`$CDM and $`w_0w_a`$CDM for the dynamical cases (where these $w$'s are other fitting parameters).

To compare the models, I examine their Bayesian evidence when fitting to two probes: Supernovae (SNe) and Baryonic Acoustic Oscillations (BAO). I score these fits according to Jeffreys' scale of evidential strength. For the full project paper, which I highly encourage you to read, see `paper.pdf`. 

## Key Results

I find the Timescape model is able to outperform the standard Flat $`\Lambda`$CDM model in fitting SNe or BAO individually, though is still often outperformed by $`w_0w_a`$CDM. This performance collapses when moving to multi-probe fits, where Timescape is unable to reach a quality comparable to dark energy models. This is best seen in the figure below (figure 15 from the paper), showing relative strength of Bayesian evidence to $`\Lambda`$CDM with each choice of datasets to fit to: 

![figure15](https://github.com/lucykappai/timescape_vs_dark_energy/blob/main/paper%20plots/evidence%20with%20data%20length.png?raw=true)

## Project Structure

All the fitting code is in the `src/` directory, where I use two fitting algorithms: `emcee` (Metropolis-Hastings MCMC) and `nautilus` (nested sampling), correspondingly in `run_emcee.py` and `run_nautilus.py`. To prepare the data for fitting, I use `prep_data.py`. Statistical analysis of the fitting is performed in `analysis.py`. 

The code for each model is given in `timescapy.py`. Since the models are rather complex, and fitting parameters in full precision would be highly costly, I run a bulk simulation of many parameters ahead of time, then store the results to interpolate when fitting. This is done in `timescapy_interpolate.py`. 

## Reproduce

To compare the two, I use the [DES 5-Year](https://github.com/des-science/DES-SN5YR) and [Pantheon+SH0ES](https://github.com/PantheonPlusSH0ES/DataRelease) SNe catalogues, as well as the [DESI DR2 BAO data](https://arxiv.org/abs/2503.14738). The BAO data is much smaller, and is included manually written into the repository. The SNe data are hosted on their corresponding repositories, and should be placed in the `data` directory with the following structure:

```.
└── data/
    ├── DES/
    │   └── DES-SN5YR-main/
    │       ├── 0_DATA/
    │       └── ...
    └── Pantheon+SH0ES/
        └── DataRelease/
            ├── Pantheon+_Data
            └── ...
```

When everything is setup, run `fitting.ipynb` to fit the parameters of each model, according to different run configurations - these configurations include fitting different choices of parameters which are degenrate with one another, or using different combinations of datasets. Results will store in `results/`, after which you can run `ts_lcdm_comparisons.ipynb` for the paper plots, or `corner_comparisons.ipynb` for some select cases of overlaid corner plots of some of the parameters. Most of the paper plots are contained in `paper plots/`, with some corner plots from the fitting in the `plots/` directory. 

