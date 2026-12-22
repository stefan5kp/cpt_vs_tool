# Model 5 regression

Scripts that build the regression data, fit the model of Zhang, Brandenberg and Stewart (2026) and produce the results in
`results/`. They replace the notebooks used previously. The coefficients in `src/cpt_vs_tool/model.py` and
`web/model.js` are the posterior means of `results/model5_samples.csv`; the tests check that they stay in step.

From the repository root:

```
pip install -e ".[regression]"
cd dev/model5
python build_inputs.py              # data/ (about 2 minutes, all CPU cores)
python fit_model5.py                # results/map_estimates.csv, results/model5_samples.csv
python compute_profile_terms.py     # results/profile_terms.csv, results/interval_terms.csv
python estimate_lambda_prior.py     # nu0 and s0^2 (printed)
python spatial_correlation.py       # results/spatial_correlation_bins.csv, figures/spatial_correlation.png
python psis_loo.py                  # results/psis_loo_profiles.csv
python fig_kc_m_vs_ic.py
python fig_posteriors.py
python fig_profile_update_examples.py
```

`fit_model5.py --map-only` skips the sampling. `data/` is generated (about 35 MB) and is not under version control. All
inputs are in `dev/src_files`, `dev/data_observation` and `groundwater_depths.csv`.

## Results

| File | Contents |
| --- | --- |
| `model5_samples.csv` | 4,000 posterior draws; `theta_v` is in m |
| `map_estimates.csv` | MAP estimates of Models 1-5 |
| `profile_terms.csv` | profile term (delta_P) of each profile |
| `interval_terms.csv` | residual, delta_P, delta_I and within-interval residual of each travel-time interval |
| `psis_loo_profiles.csv` | leave-one-profile-out expected log predictive density |
| `spatial_correlation_bins.csv` | binned correlation of delta_P and lambda with separation |

Column names from the fitting code map to the paper as `b1` = b, `Kc_slope`, `Kc_center` = b2, b3, `fIc_slope`,
`fIc_center` = b4, b5, `phi_p2p` = phi_P2P, `phi_l2l` = phi_I2I, `phi_wl` = phi_WI.

## Groundwater depths

`groundwater_depths.csv` holds the depths used in the fit. They equal `dev/src_files/gwt_master_table.csv` to rounding,
except for profiles 354 (HTH007) and 357 (HTN003): that table has about 184 m, the ground elevation, and the depth
used here is the elevation above Lake Superior (1.2 and 1.3 m).
