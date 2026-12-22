"""Zhang et al. (2026) CPT-Vs model (Model 5): ergodic prediction and profile-specific Bayesian update.

Model (coefficients are posterior means)::

    ln Vs(z) = b ln(Kcv Qtn) + m(Ic) ln(sigma'v/pa) + a_g + dP_i + dI_ij + eps
    Kcv = 1 + 5 / (1 + exp(-b2 (Ic - b3)))
    m   = 0.2 + 0.25 / (1 + exp(-b4 (Ic - b5)))

    dP_i  ~ N(0, phi_P2P)    profile term (profile-to-profile)
    dI_ij ~ N(0, phi_I2I)    interval term (interval-to-interval)
    eps                      within-interval, SD phi_WI, Markov correlation with scale of fluctuation theta_v [m]

The second argument of N is a standard deviation. Two quantities are updated with SCPT interval travel times;
everything else stays at the published values. Interval residuals are r_j = ln Vs,meas - ln Vs,pred, with variances
d_j = phi_I2I^2 + phi_WI^2 Gamma^2(dz_j).

1. Within-profile variance scale lambda (scaled inverse chi-square prior, nu0 = 3.5, s0^2 = 0.48)::

       rbar = sum(r_j/d_j) / sum(1/d_j),   Q = sum (r_j - rbar)^2 / d_j
       lambda = (nu0 s0^2 + Q) / (nu0 + N - 1)

2. Profile term::

       w = sum 1/(lambda d_j),   k = phi_P2P^2 w / (1 + phi_P2P^2 w)
       dP = k rbar,   Var(dP) = 1 / (1/phi_P2P^2 + w)

ln Vs averaged over a length ell has mean (ergodic ln Vs + dP) and variance
Var(dP) + lambda [phi_I2I^2 + phi_WI^2 Gamma^2(ell)], with a Student-t distribution with nu0 + N - 1 degrees of
freedom. Without travel times dP = 0, Var(dP) = phi_P2P^2, lambda = 1 and the distribution is normal.

``cpt`` arguments are DataFrames from ``cpt_vs_tool.processing.process_cpt`` (columns depth [m], Qtn, Ic and
sigv_eff_pa = sigma'v/pa). ``scpt`` arguments are DataFrames with columns ztop, zbot [m] and tt [s].

The JavaScript version in web/model.js must give the same numbers; tests/test_web_model.py checks this.
"""
import numpy as np
from scipy import stats

# Model 5 posterior means (dev/model5/results/model5_samples.csv)
B, B2, B3, B4, B5 = 0.232778, 6.346458, 2.201118, 16.105461, 2.748725
A_G = {"Beach_Dune": 4.358882, "Floodplain": 4.208983, "Glacial": 4.153169, "Lagoonal": 4.150453,
       "Valley_Train": 4.198097, "af/Qi": 4.272218, "Qal1": 4.300390, "Qal2": 4.357765, "Qal3": 4.330635,
       "Qoa": 4.467774, "Qs": 4.363407}
PHI_P2P, PHI_I2I, PHI_WI = 0.118376, 0.166428, 0.453864
THETA_V = 0.187014      # vertical scale of fluctuation [m]
NU0, S0SQ = 3.5, 0.48   # prior for lambda (dev/model5/estimate_lambda_prior.py)


def gamma2(ell, theta_v=THETA_V):
    """Variance reduction factor for averaging over length ell [m] (Markov correlation, Vanmarcke 1977)."""
    ell = np.asarray(ell, dtype=float)
    u = 2.0 * ell / theta_v
    with np.errstate(invalid="ignore", divide="ignore"):
        g = 2.0 / u**2 * (u + np.expm1(-u))
    return np.where(u > 0, g, 1.0)


def kcv(Ic):
    """Fines correction factor on Qtn for Vs."""
    return 1.0 + 5.0 / (1.0 + np.exp(-B2 * (np.asarray(Ic, dtype=float) - B3)))


def stress_exponent(Ic):
    """Exponent m on sigma'v/pa."""
    return 0.2 + 0.25 / (1.0 + np.exp(-B4 * (np.asarray(Ic, dtype=float) - B5)))


def ln_vs_ergodic(cpt, unit):
    """Ergodic ln Vs [m/s] at each CPT depth. unit is one of the keys of A_G."""
    if unit not in A_G:
        raise ValueError(f"unknown geologic unit {unit!r}; use one of {', '.join(A_G)}")
    Ic = cpt["Ic"].to_numpy()
    return (B * np.log(kcv(Ic) * cpt["Qtn"].to_numpy())
            + stress_exponent(Ic) * np.log(cpt["sigv_eff_pa"].to_numpy()) + A_G[unit])


def interval_travel_times(cpt, layers, unit):
    """Ergodic travel time [s] of each interval: thickness times the mean slowness of its CPT readings."""
    z = cpt["depth"].to_numpy()
    S = np.exp(-ln_vs_ergodic(cpt, unit))
    tt_hat = []
    for zt, zb in zip(layers["ztop"], layers["zbot"]):
        k = (z >= zt) & (z < zb) if zb < z.max() else (z >= zt) & (z <= zb)
        if not k.any():
            raise ValueError(f"no CPT data in interval {zt}-{zb} m")
        tt_hat.append((zb - zt) * S[k].mean())
    return np.array(tt_hat)


def update_profile(cpt, scpt, unit, nu0=NU0, s0sq=S0SQ):
    """Profile term and within-profile variance scale from SCPT interval travel times.

    Returns a dict; the main entries are dP, sd_dP, lam (lambda), dof and k (weight on the data). Pass the dict as
    ``fit`` to ``predict`` and ``predict_intervals``.
    """
    scpt = scpt.sort_values("ztop").reset_index(drop=True)
    L = (scpt["zbot"] - scpt["ztop"]).to_numpy()
    tt = scpt["tt"].to_numpy()
    if len(L) == 0 or np.any(L <= 0) or np.any(tt <= 0):
        raise ValueError("scpt needs at least one interval, with positive thickness and travel time")
    tt_erg = interval_travel_times(cpt, scpt, unit)
    r = np.log(tt_erg) - np.log(tt)
    d = PHI_I2I**2 + PHI_WI**2 * gamma2(L)
    N = len(r)
    rbar = np.sum(r / d) / np.sum(1 / d)
    Q = np.sum((r - rbar)**2 / d)
    dof = nu0 + N - 1
    lam = (nu0 * s0sq + Q) / dof
    w = np.sum(1 / (lam * d))
    k = PHI_P2P**2 * w / (1 + PHI_P2P**2 * w)
    dP, var_dP = k * rbar, 1 / (1 / PHI_P2P**2 + w)
    return {"unit": unit, "dP": dP, "sd_dP": np.sqrt(var_dP), "k": k, "rbar": rbar, "N": N, "Q": Q, "lam": lam,
            "dof": dof, "scpt": scpt, "resid_ergodic": r, "resid_updated": r - dP, "sd_interval": np.sqrt(lam * d),
            "vs_meas": L / tt, "vs_ergodic": L / tt_erg, "vs_updated": L / tt_erg * np.exp(dP)}


def _parameters(fit, unit):
    if fit is None:
        return 0.0, PHI_P2P**2, 1.0, np.inf, unit
    return fit["dP"], fit["sd_dP"]**2, fit["lam"], fit["dof"], fit["unit"]


def predict(cpt, fit=None, unit=None, ell=1.0):
    """Mean, SD and degrees of freedom of ln Vs at each CPT depth, averaged over length ell [m].

    fit=None gives the ergodic model for ``unit`` (normal distribution, dof = inf).
    """
    dP, var_dP, lam, dof, unit = _parameters(fit, unit)
    sd = np.sqrt(var_dP + lam * (PHI_I2I**2 + PHI_WI**2 * gamma2(ell)))
    return ln_vs_ergodic(cpt, unit) + dP, np.full(len(cpt), float(sd)), dof


def predict_intervals(cpt, layers, fit=None, unit=None, p=0.90):
    """Interval (travel-time-average) Vs for ``layers`` (columns ztop, zbot), with two central p-probability ranges.

    mean_lo/mean_hi: range of the profile's mean interval Vs (uncertainty in dP only)
    pred_lo/pred_hi: range for the Vs an SCPT would measure over the interval
    Intended for intervals of SCPT scale (about 1-3 m), which is what phi_I2I describes.
    """
    dP, var_dP, lam, dof, unit = _parameters(fit, unit)
    layers = layers.sort_values("ztop").reset_index(drop=True)
    L = (layers["zbot"] - layers["ztop"]).to_numpy()
    m = np.log(L / interval_travel_times(cpt, layers, unit)) + dP
    out = layers[["ztop", "zbot"]].copy()
    out["vs"] = np.exp(m)
    for name, sd in [("mean", np.sqrt(var_dP)),
                     ("pred", np.sqrt(var_dP + lam * (PHI_I2I**2 + PHI_WI**2 * gamma2(L))))]:
        lo, hi = bounds(m, sd, dof, p)
        out[f"{name}_lo"], out[f"{name}_hi"] = np.exp(lo), np.exp(hi)
    return out


def bounds(mean, sd, dof, p=0.90):
    """Central p-probability bounds (Student-t with dof degrees of freedom; normal if dof is inf)."""
    q = stats.norm.ppf(0.5 + p / 2) if np.isinf(dof) else stats.t.ppf(0.5 + p / 2, dof)
    return mean - q * sd, mean + q * sd
