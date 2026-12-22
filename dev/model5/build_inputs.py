"""
Build the Model 5 regression inputs from the VSPDB tables in dev/src_files.

1. Process every SCPT sounding with cpt_vs_tool.processing.process_cpt (qt = qc, since u2 and the area ratio are only
   available for 100 of the 1,302 soundings), using the groundwater depths in groundwater_depths.csv.
2. Keep travel-time intervals (dev/data_observation/tt_res_data_r3.csv) with 50 < Vs < 1000 m/s and mean Ic between
   1 and 4, and assign each CPT point to the interval(s) that contain it. Intervals are closed, so a point on a shared
   boundary is used in both. Intervals without CPT data are dropped.

Outputs in data/ (not under version control):
  cpt_reduced.csv  profile_id, tt_id, depth, sigv_eff_pa, Qtn, Ic, group_id   one row per (CPT point, interval)
  vs_reduced.csv   profile_id, tt_id, ztop, zbot, tt [s], group_id            one row per interval

Usage: python build_inputs.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import DATA, DEV, HERE
from cpt_vs_tool.processing import process_cpt


def process(profile_id, sounding, gwt):
    p = process_cpt(sounding["cpt_depth"].to_numpy(), sounding["tip_resistance"].to_numpy() * 1000.0,
                    sounding["sleeve_friction"].to_numpy() * 1000.0, gwt)
    p = p[["depth", "sigv_eff_pa", "Qtn", "Ic"]]
    p.insert(0, "profile_id", profile_id)
    return p


def process_soundings(profile_ids):
    src = DEV / "src_files"
    meta = pd.read_csv(src / "cpt_meta_table.csv")[["id", "test_id"]].rename(columns={"id": "cpt_id"})
    meta = meta.merge(pd.read_csv(src / "traveltime_meta_table.csv")[["id", "test_id"]]
                      .rename(columns={"id": "profile_id"}), on="test_id")
    meta = meta.merge(pd.read_csv(HERE / "groundwater_depths.csv"), left_on="profile_id",
                      right_on="travelTimeMeta_ID", how="left")
    meta = meta[meta.profile_id.isin(profile_ids)].sort_values("profile_id")
    assert meta.gwt_m.notna().all() and meta.profile_id.is_unique
    by_cpt = pd.read_csv(src / "cpt_data_table.csv").groupby("cpt_metadata_id")      # tip and sleeve in MPa
    return pd.concat(Parallel(n_jobs=-1)(delayed(process)(m.profile_id, by_cpt.get_group(m.cpt_id), m.gwt_m)
                                         for m in meta.itertuples()), ignore_index=True)


def main():
    vs = pd.read_csv(DEV / "data_observation" / "tt_res_data_r3.csv")
    vs = vs.rename(columns={"travelTimeMeta_ID": "profile_id", "ztop_TT": "ztop", "zbot_TT": "zbot"})
    vs["profile_id"] = vs["profile_id"].astype(int)
    vs = vs.sort_values(["profile_id", "ztop"]).reset_index(drop=True)
    cpt = process_soundings(vs["profile_id"].unique())
    n_all = len(vs)

    # All (CPT point, interval) pairs: search on a composite (profile rank, depth) key finds the deepest interval with
    # ztop <= depth; the only other candidate is the one above it, when the point lies exactly on its zbot.
    pid, ztop, zbot = (vs[c].to_numpy() for c in ("profile_id", "ztop", "zbot"))
    assert not np.any((pid[1:] == pid[:-1]) & (ztop[1:] < zbot[:-1])), "overlapping travel-time intervals"
    assert np.all(zbot > ztop)
    ids = np.unique(np.concatenate((cpt["profile_id"], pid)))
    span = max(zbot.max(), cpt["depth"].max()) + 1.0
    z, cpid = cpt["depth"].to_numpy(), cpt["profile_id"].to_numpy()
    cand = np.searchsorted(np.searchsorted(ids, pid) * span + ztop, np.searchsorted(ids, cpid) * span + z,
                           side="right") - 1
    above = np.clip(cand - 1, 0, None)
    cand = np.clip(cand, 0, None)

    def contains(j):
        return (pid[j] == cpid) & (z >= ztop[j]) & (z <= zbot[j])

    in_cand, in_above = contains(cand), contains(above) & (above != cand)
    pairs = pd.concat([cpt[in_cand].assign(iv=cand[in_cand]), cpt[in_above].assign(iv=above[in_above])])

    Ic_mean = pairs.groupby("iv")["Ic"].mean().reindex(vs.index)
    keep = vs["Vsi"].between(50, 1000, inclusive="neither") & Ic_mean.between(1, 4, inclusive="neither")
    vs["tt_id"] = np.where(keep, np.cumsum(keep) - 1, -1)
    pairs["tt_id"] = vs["tt_id"].to_numpy()[pairs["iv"]]
    pairs["group_id"] = vs["group_id"].to_numpy()[pairs["iv"]]
    pairs = pairs[pairs["tt_id"] >= 0].sort_values(["tt_id", "depth"], kind="stable")
    vs = vs[keep]
    vs = vs.assign(tt=(vs["zbot"] - vs["ztop"]) / vs["Vsi"])

    DATA.mkdir(exist_ok=True)
    pairs[["profile_id", "tt_id", "depth", "sigv_eff_pa", "Qtn", "Ic", "group_id"]].to_csv(
        DATA / "cpt_reduced.csv", index=False)
    vs[["profile_id", "tt_id", "ztop", "zbot", "tt", "group_id"]].to_csv(DATA / "vs_reduced.csv", index=False)
    print(f"{len(vs)} of {n_all} intervals kept, in {vs['profile_id'].nunique()} profiles; {len(pairs)} CPT rows")


if __name__ == "__main__":
    main()
