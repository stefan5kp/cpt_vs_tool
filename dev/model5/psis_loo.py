"""
Leave-one-profile-out cross-validation of Model 5 by Pareto-smoothed importance sampling (Vehtari et al. 2017), from
the posterior draws in results/model5_samples.csv. The profile terms are integrated out, so the likelihood is a product
over profiles and each profile's marginal likelihood is the pointwise value. Needs arviz.

Output: results/psis_loo_profiles.csv.
Usage: python psis_loo.py
"""
import arviz as az
import numpy as np
import pandas as pd

from common import A_COLS, B_NAMES, PHI_NAMES, RESULTS, FitData, gamma2, load_samples

D = FitData()
s = load_samples()
n_chain, n_draw = s.chain.nunique(), s.draw.nunique()
b, a, phi = s[B_NAMES].to_numpy(), s[A_COLS].to_numpy(), s[PHI_NAMES].to_numpy()

loglik = np.empty((len(s), D.n_prof))
for i in range(len(s)):
    r = D.residuals(b[i], a[i])
    d = phi[i, 1]**2 + phi[i, 2]**2 * gamma2(D.L, phi[i, 3])
    w = np.bincount(D.pidx, 1 / d)
    rbar = np.bincount(D.pidx, r / d) / w
    v = phi[i, 0]**2 + 1 / w
    loglik[i] = -0.5 * (D.N * np.log(2 * np.pi) + np.log(v) + rbar**2 / v + np.log(w)
                        + np.bincount(D.pidx, np.log(d) + (r - rbar[D.pidx])**2 / d))

post = {c: s[c].to_numpy().reshape(n_chain, n_draw) for c in B_NAMES + A_COLS + PHI_NAMES}
loo = az.loo(az.from_dict({"posterior": post, "log_likelihood": {"profile": loglik.reshape(n_chain, n_draw, -1)}}),
             pointwise=True)
lppd = np.log(np.mean(np.exp(loglik - loglik.max(0)), axis=0)) + loglik.max(0)
elpd, k = np.asarray(loo.elpd_i).ravel(), np.asarray(loo.pareto_k).ravel()
print(f"in-sample lppd {lppd.sum():.1f}; elpd_loo {elpd.sum():.1f}; p_loo {lppd.sum() - elpd.sum():.1f}; "
      f"Pareto k max {k.max():.2f}, {np.sum(k > 0.7)} above 0.7")
pd.DataFrame({"travelTimeMeta_ID": D.profile_ids.astype(int), "n_intervals": D.N, "lppd": lppd, "elpd_loo": elpd,
              "p_loo": lppd - elpd, "pareto_k": k}).to_csv(RESULTS / "psis_loo_profiles.csv", index=False,
                                                          float_format="%.6f")
