"""
Correlation of the profile term delta_P and the within-profile variance scale lambda between profiles, as a function of
their separation h, with the adopted model  rho(h) = c exp(-h/a) + c_r.

Empirical correlation is 1 - semivariogram / variance in log-spaced separation bins. For lambda it is computed on ln F
and divided by the reliability of ln F (1 - sampling variance / total variance). The model is fitted to bins up to
20 km, each weighted equally. For lambda, c = 0.54 and c_r = 0.46 are fixed so that rho(0) = 1 and only a is fitted.
c_r is a minimum threshold: correlation that does not decay within 20 km.

Outputs: results/spatial_correlation_bins.csv and figures/spatial_correlation.png.
Usage: python spatial_correlation.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special

from common import FIGURES, RESULTS, FitData, posterior_mean_fit, profile_scatter

HMAX = 20e3
EDGES = np.r_[0, np.logspace(np.log10(50), np.log10(1e5), 17)]

D = FitData()
r, d, _ = posterior_mean_fit(D)
P = profile_scatter(D, r, d)
P = P[P.F > 0].join(pd.read_csv(RESULTS / "profile_terms.csv").set_index("travelTimeMeta_ID"))
P["lnF"] = np.log(P.F)
reliability = 1 - special.polygamma(1, (P.N - 1) / 2).mean() / P.lnF.var()

lat, lon = np.radians(P.test_latitude.to_numpy()), np.radians(P.test_longitude.to_numpy())
hav = (np.sin((lat[:, None] - lat[None]) / 2)**2
       + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2)**2)
iu = np.triu_indices(len(P), 1)
h = (2 * 6371e3 * np.arcsin(np.sqrt(hav)))[iu]


def binned(x, scale):
    sq = (0.5 * (x[:, None] - x[None])**2)[iu]
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (h >= lo) & (h < hi)
        if k.sum() >= 10:
            rows.append((np.exp(np.mean(np.log(np.maximum(h[k], 1.0)))), k.sum(),
                         len(np.unique(np.r_[iu[0][k], iu[1][k]])), (1 - sq[k].mean() / x.var()) / scale))
    return pd.DataFrame(rows, columns=["h_m", "n_pairs", "n_profiles", "rho"])


def rho(h, c, a, cr):
    return c * np.exp(-h / a) + cr


fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
hh = np.logspace(np.log10(5), np.log10(HMAX), 300)
bins = []
for ax, (var, title, scale, sym) in zip(axs, [("profile_term", r"(a) Profile term $\delta P_i$", 1.0, r"\delta P"),
                                              ("lnF", r"(b) Within-profile scatter $\lambda_i$", reliability, r"\lambda")]):
    x = P[var].to_numpy()
    B = binned(x, scale)
    bins.append(B.assign(quantity="lambda" if var == "lnF" else "delta_P"))
    F = B[B.h_m <= HMAX]
    if var == "lnF":
        a = optimize.least_squares(lambda q: rho(F.h_m, 0.54, q[0], 0.46) - F.rho, [1300.0], bounds=([1], [1e6])).x[0]
        p = (0.54, a, 0.46)
    else:
        p = optimize.least_squares(lambda q: rho(F.h_m, *q) - F.rho, [0.5, 1000.0, 0.2],
                                   bounds=([0, 1, 0], [1.5, 1e6, 1])).x
    print(f"{var}: rho(h) = {p[0]:.2f} exp(-h / {p[1]:.0f} m) + {p[2]:.2f}")
    far = B.h_m > HMAX
    ax.axvspan(HMAX, 1e5, color="#f2f2f2", zorder=0)
    ax.scatter(B.h_m[~far], B.rho[~far], s=12 + 60 * np.sqrt(B.n_profiles[~far] / B.n_profiles.max()), color="#333",
               zorder=3, label="Profile pairs, binned by separation\n(marker size = number of profiles)")
    ax.scatter(B.h_m[far], B.rho[far], s=14, facecolor="none", edgecolor="#999", zorder=3,
               label="Not fitted (> 20 km)")
    ax.plot(hh, rho(hh, *p), color="#2a6fdb", lw=2.2, zorder=4,
            label=rf"$\rho_{{{sym}}}(h) = {p[0]:.2f}\,e^{{-h/{round(p[1], -1):.0f}\,\mathrm{{m}}}} + {p[2]:.2f}$")
    ax.axhline(p[2], color="#2a6fdb", lw=0.8, ls=":", zorder=2)
    ax.text(40, p[2] + 0.02, f"minimum threshold {p[2]:.2f}", fontsize=7.5, color="#2a6fdb")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(5, 1e5)
    ax.set_ylim(-0.05, 1.25)
    ax.set_xticks([10, 100, 1e3, 1e4, 1e5], ["10 m", "100 m", "1 km", "10 km", "100 km"])
    ax.set_xlabel("Separation between profiles")
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.6)
    ax.legend(fontsize=7.5, loc="upper right" if var != "lnF" else "lower left", framealpha=0.9, edgecolor="none")
axs[0].set_ylabel("Correlation between profiles")
fig.tight_layout()
fig.savefig(FIGURES / "spatial_correlation.png", dpi=200)
pd.concat(bins).to_csv(RESULTS / "spatial_correlation_bins.csv", index=False, float_format="%.4f")
