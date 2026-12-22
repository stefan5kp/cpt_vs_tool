"""
Profile terms (delta_P) and interval terms (delta_I) of Model 5 at the posterior means.

Residuals are r = ln Vs,meas - ln Vs,pred, so positive terms mean faster than the ergodic model. With
d = phi_I2I^2 + phi_WI^2 Gamma^2(dz), the best linear unbiased predictors are
    delta_P_i  = phi_P2P^2 sum_j(r_ij/d_ij) / (1 + phi_P2P^2 sum_j(1/d_ij))
    delta_I_ij = phi_I2I^2 / d_ij (r_ij - delta_P_i)

Outputs in results/: profile_terms.csv and interval_terms.csv.
Usage: python compute_profile_terms.py
"""
import numpy as np
import pandas as pd

from common import DEV, GROUPS, RESULTS, FitData, posterior_mean_fit

D = FitData()
r, d, post = posterior_mean_fit(D)
phi2 = post["phi_p2p"]**2
s1, sr = np.bincount(D.pidx, 1 / d), np.bincount(D.pidx, r / d)
dP = phi2 * sr / (1 + phi2 * s1)
dI = post["phi_l2l"]**2 / d * (r - dP[D.pidx])

first = np.unique(D.pidx, return_index=True)[1]
prof = pd.DataFrame({"travelTimeMeta_ID": D.profile_ids.astype(int),
                     "group": np.array(GROUPS)[D.vs["group_id"].to_numpy()[first] - 1],
                     "n_intervals": D.N, "mean_residual": sr / s1, "profile_term": dP})
src = DEV / "src_files"
where = pd.read_csv(src / "traveltime_meta_table.csv")[["id", "test_id"]].merge(
    pd.read_csv(src / "test_table.csv")[["id", "citation_id", "test_latitude", "test_longitude"]]
    .rename(columns={"id": "test_id"}), on="test_id").rename(columns={"id": "travelTimeMeta_ID"})
prof = prof.merge(where, on="travelTimeMeta_ID", how="left")
prof.to_csv(RESULTS / "profile_terms.csv", index=False, float_format="%.6f")

D.vs[["profile_id", "tt_id", "ztop", "zbot"]].rename(columns={"profile_id": "travelTimeMeta_ID"}).assign(
    residual=r, profile_term=dP[D.pidx], interval_term=dI, within_interval=r - dP[D.pidx] - dI).to_csv(
    RESULTS / "interval_terms.csv", index=False, float_format="%.6f")
print(f"{len(prof)} profiles, {D.n_tt} intervals; SD of delta_P {dP.std():.4f}, SD of delta_I {dI.std():.4f}, "
      f"mean residual {r.mean():+.4f}")
