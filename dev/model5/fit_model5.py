"""
Fit Models 1-5 (MAP) and sample Model 5 (NUTS). Needs pymc and arviz, and the output of build_inputs.py.

  Model 1  one intercept, no random effects
  Model 2  intercept by geologic unit, no random effects
  Model 3  one intercept, profile terms + within-profile scatter
  Model 4  intercept by geologic unit, profile terms + within-profile scatter
  Model 5  intercept by geologic unit, profile terms + interval terms + within-interval variability averaged over the
           interval length (Markov correlation with scale of fluctuation theta_v [m])

The likelihood is on ln travel time. Profile terms are integrated out analytically: MAP estimation of latent random
effects together with their SD tends to shrink the SD to zero.

Outputs in results/: map_estimates.csv (all models) and, unless --map-only, model5_samples.csv (one row per draw).
Usage: python fit_model5.py [--map-only]
"""
import sys
import time

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from common import A_COLS, B_NAMES, GROUPS, PHI_NAMES, RESULTS, FitData, gamma2

D = FitData()
NG = len(GROUPS)


def ln_tt_hat(b, a_cpt):
    """Predicted ln travel time. b = [b1, Kc slope, Kc center, m slope, m center]."""
    Kc = 1.0 + 5.0 / (1.0 + pt.exp(-b[1] * (D.Ic - b[2])))
    m = 0.2 + 0.25 / (1.0 + pt.exp(-b[3] * (D.Ic - b[4])))
    S = pt.exp(-(b[0] * pt.log(D.qtn * Kc) + m * D.ln_sig + a_cpt))
    return pt.log(D.dz * pt.bincount(D.tt_id, weights=S, minlength=D.n_tt))


def marginal_logp(res, phi_p, d):
    """Log-likelihood with profile terms integrated out: res_i ~ MVN(0, phi_p^2 J + diag(d)) (Sherman-Morrison)."""
    s1 = pt.bincount(D.pidx, weights=1.0 / d, minlength=D.n_prof)
    sr = pt.bincount(D.pidx, weights=res / d, minlength=D.n_prof)
    srr = pt.bincount(D.pidx, weights=res**2 / d, minlength=D.n_prof)
    log_det = pt.bincount(D.pidx, weights=pt.log(d), minlength=D.n_prof) + pt.log1p(phi_p**2 * s1)
    quad = srr - phi_p**2 * sr**2 / (1.0 + phi_p**2 * s1)
    return -0.5 * (D.n_tt * np.log(2.0 * np.pi) + pt.sum(log_det + quad))


def build(geology, scatter):
    """scatter: 'total' (Models 1-2), 'profile' (Models 3-4) or 'interval' (Model 5)."""
    with pm.Model() as model:
        b = pm.Normal("b", mu=0, sigma=10, shape=5)
        a = pm.Normal("a", mu=0, sigma=10, shape=NG) if geology else pm.Normal("a", mu=0, sigma=10)
        res = D.ln_tt - ln_tt_hat(b, a[D.group_cpt] if geology else a)
        if scatter == "total":
            sigma = pm.HalfNormal("sigma", sigma=1)
            pm.Potential("likelihood", pm.logp(pm.Normal.dist(0, sigma), res).sum())
        else:
            phi_p = pm.HalfNormal("phi_p2p", sigma=1)
            if scatter == "profile":
                d = pm.HalfNormal("phi_wp", sigma=1)**2 * pt.ones(D.n_tt)
            else:
                phi_i, phi_w = pm.HalfNormal("phi_l2l", sigma=1), pm.HalfNormal("phi_wl", sigma=1)
                theta_v = pm.LogNormal("theta_v", mu=np.log(0.3), sigma=1.0)      # prior median 0.3 m
                d = phi_i**2 + phi_w**2 * gamma2(D.L, theta_v, lib=pt)
            pm.Potential("likelihood", marginal_logp(res, phi_p, d))
    return model


def find_map(model, start):
    names = {v.name for v in model.free_RVs}
    est = pm.find_MAP(start=start, model=model, progressbar=False)
    return {k: v for k, v in est.items() if k in names}


def main():
    est = {}
    est[1] = find_map(build(False, "total"), {"b": [0.26, 7.0, 2.24, 20.0, 2.73], "a": 4.0, "sigma": 0.25})
    est[2] = find_map(build(True, "total"), {**est[1], "a": np.full(NG, est[1]["a"])})
    est[3] = find_map(build(False, "profile"), {"b": est[1]["b"], "a": est[1]["a"], "phi_p2p": 0.15, "phi_wp": 0.2})
    est[4] = find_map(build(True, "profile"), {**est[3], "a": np.full(NG, est[3]["a"])})
    model5 = build(True, "interval")
    est[5] = find_map(model5, {"b": est[4]["b"], "a": est[4]["a"], "phi_p2p": est[4]["phi_p2p"], "phi_l2l": 0.16,
                               "phi_wl": 0.4, "theta_v": 0.25})
    rows = []
    for k, e in est.items():
        row = {"model": k, **dict(zip(B_NAMES, e["b"]))}
        row.update(zip(A_COLS, e["a"]) if np.ndim(e["a"]) else {"a": float(e["a"])})
        row.update({n: float(v) for n, v in e.items() if n not in ("a", "b")})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "map_estimates.csv", index=False, float_format="%.6f")
    print(table.set_index("model").T.round(4).to_string())
    if "--map-only" in sys.argv:
        return

    # adapt_diag (no jitter): with jitter a chain can get stuck in a poor local mode where the Kc center is far above
    # the data and Kc is about 1 everywhere.
    t0 = time.time()
    with model5:
        trace = pm.sample(initvals=est[5], init="adapt_diag", random_seed=2026)
    print(f"sampling took {(time.time() - t0) / 60:.1f} min; "
          f"divergences: {int(trace.sample_stats['diverging'].sum())}")
    post = trace.posterior
    chains, draws = post["b"].shape[:2]
    out = pd.DataFrame({"chain": np.repeat(np.arange(chains), draws), "draw": np.tile(np.arange(draws), chains)})
    for names, var in ((B_NAMES, "b"), (A_COLS, "a")):
        for i, n in enumerate(names):
            out[n] = post[var].values[:, :, i].ravel()
    for n in PHI_NAMES:
        out[n] = post[n].values.ravel()
    out.to_csv(RESULTS / "model5_samples.csv", index=False)

    import arviz as az
    print(az.summary(trace, round_to=4))


if __name__ == "__main__":
    main()
