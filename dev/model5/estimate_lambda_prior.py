"""
Prior for the within-profile variance scale lambda (nu0 and s0^2 of the scaled inverse chi-square distribution).

F_i = Q_i / (N_i - 1) with Q_i = sum_j (r_ij - rbar_i)^2 / d_ij. If lambda_i ~ scaled inverse chi-square(nu0, s0^2) and
Q_i | lambda_i ~ lambda_i chi-square(N_i - 1), then F_i / s0^2 ~ F(N_i - 1, nu0). Both parameters are fitted by
maximum likelihood over all profiles with N_i >= 2.

Usage: python estimate_lambda_prior.py
"""
import numpy as np
from scipy import optimize, stats

from common import FitData, posterior_mean_fit, profile_scatter

D = FitData()
r, d, _ = posterior_mean_fit(D)
P = profile_scatter(D, r, d)


def nll(q):
    return -np.sum(stats.f.logpdf(P.F / np.exp(q[1]), P.N - 1, np.exp(q[0])) - q[1])


res = optimize.minimize(nll, [np.log(3.0), 0.0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8})
nu0, s2 = np.exp(res.x)
print(f"{len(P)} profiles: nu0 = {nu0:.2f}, s0^2 = {s2:.3f}; prior median of lambda "
      f"{s2 * nu0 / stats.chi2.ppf(0.5, nu0):.2f}, prior mean {s2 * nu0 / (nu0 - 2):.2f}")
