"""
Profile-specific update (cpt_vs_tool.model) of the clean (369) and noisy (56) example profiles.
Output: figures/profile_update_examples.png; the updated quantities are printed.
Usage: python fig_profile_update_examples.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, FIGURES, GROUPS
from cpt_vs_tool import model as su

SITES = {369: "Clean", 56: "Noisy"}
POP, UPD = "#1f5fa8", "#d9822b"

cpt_all = pd.read_csv(DATA / "cpt_reduced.csv")
vs_all = pd.read_csv(DATA / "vs_reduced.csv")
# Illustrative travel-time error from the literature, NOT estimated from these data: Soage Santos et al. (2025,
# ISFOG) repeat shots gave arrival-time SDs of 0.68-2.16 ms for single receivers. Pseudo-interval travel time is
# the difference of two arrivals, so its SD is about sqrt(2) x the low end of that range (0.96 ms), rounded to 1 ms.
# Assumed normal in travel time; the 90% range is tt +/- 1.645 SD, mapped to Vs = L/tt.
SIG_TT_MS = 1.0

fig, axes = plt.subplots(2, 2, figsize=(7.0, 7.6), sharey="row", gridspec_kw={"width_ratios": [1.25, 1]})
for row, (pid, kind) in enumerate(SITES.items()):
    c = cpt_all[cpt_all.profile_id == pid].sort_values("depth")
    cpt = c[["depth", "Ic", "sigv_eff_pa", "Qtn"]].reset_index(drop=True)
    scpt = vs_all[vs_all.profile_id == pid][["ztop", "zbot", "tt"]]
    unit = GROUPS[int(c["group_id"].iloc[0]) - 1]
    fit = su.update_profile(cpt, scpt, unit)
    sc = fit["scpt"]
    zt, zb = sc.ztop.to_numpy(), sc.zbot.to_numpy()
    step = lambda x: (np.repeat(x, 2), np.column_stack([zt, zb]).ravel())
    print(f"profile {pid} ({unit}, N={fit['N']}): dP {fit['dP']:+.3f} +/- {fit['sd_dP']:.3f}, lambda {fit['lam']:.2f}, "
          f"dof {fit['dof']:.1f}")
    ip = su.predict_intervals(cpt, sc, None, unit)
    iu = su.predict_intervals(cpt, sc, fit)
    ax = axes[row, 0]
    zz = np.column_stack([zt, zb]).ravel()
    ax.fill_betweenx(zz, np.repeat(iu.pred_lo, 2), np.repeat(iu.pred_hi, 2), color=UPD, alpha=0.22, lw=0,
                     label="Updated, 90% prediction range for interval $V_S$")
    ax.fill_betweenx(zz, np.repeat(iu.mean_lo, 2), np.repeat(iu.mean_hi, 2), color=UPD, alpha=0.55, lw=0,
                     label="Updated, 90% range of the profile mean")
    ax.plot(np.repeat(ip.pred_lo, 2), zz, color=POP, lw=0.8, ls=":", label="Ergodic, 90% prediction range")
    ax.plot(np.repeat(ip.pred_hi, 2), zz, color=POP, lw=0.8, ls=":")
    ax.plot(*step(fit["vs_ergodic"]), color=POP, lw=1.3, ls="--", label="Ergodic model, interval")
    ax.plot(*step(fit["vs_updated"]), color=UPD, lw=2.0, label="Updated model, interval")
    ax.plot(*step(fit["vs_meas"]), color="k", lw=1.3, label="Measured interval $V_S$")
    tt_ms = sc.tt.to_numpy() * 1000.0
    zmid = (zt + zb) / 2
    vm = fit["vs_meas"]
    v_lo, v_hi = vm * tt_ms / (tt_ms + 1.645 * SIG_TT_MS), vm * tt_ms / (tt_ms - 1.645 * SIG_TT_MS)
    ax.errorbar(vm, zmid, xerr=[vm - v_lo, v_hi - vm], fmt="none",
                ecolor="k", elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=6,
                label=f"Measured $V_S$, 90% range for a {SIG_TT_MS:.0f} ms travel-time error (literature)")
    ax.set_xlim(0, 600)
    ax.set_ylim(np.ceil(zb.max()), 0)
    ax.set_xlabel("$V_S$ [m/s]")
    ax.set_ylabel("Depth [m]")
    ax.set_title(f"({'ac'[row]}) {kind} profile: travelTimeMeta_ID={pid}\n{unit}, California", loc="left",
                 fontsize=9)
    ax.grid(color="0.9", lw=0.5)

    ax = axes[row, 1]
    zm = (zt + zb) / 2
    d_pop = su.PHI_I2I**2 + su.PHI_WI**2 * su.gamma2(zb - zt)
    for z0, z1, sp, su_ in zip(zt, zb, np.sqrt(d_pop), fit["sd_interval"]):
        first = z0 == zt[0]
        ax.fill_betweenx([z0, z1], fit["dP"] - sp, fit["dP"] + sp, color="0.75", alpha=0.45, lw=0,
                         label="±1 SD interval scatter, ergodic" if first else None)
        ax.fill_betweenx([z0, z1], fit["dP"] - su_, fit["dP"] + su_, facecolor="none", edgecolor=UPD,
                         hatch="////", lw=0.0, label=r"±1 SD interval scatter, within-profile ($\lambda$)" if first else None)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.axvline(fit["dP"], color=UPD, lw=1.5, label=r"Profile term $\delta P_i$")
    ax.errorbar(fit["resid_ergodic"], zm, xerr=[np.log((tt_ms + SIG_TT_MS) / tt_ms), np.log(tt_ms / (tt_ms - SIG_TT_MS))], fmt="none", ecolor="k", elinewidth=0.9, capsize=2.5,
                capthick=0.9, zorder=4, label="±1 SD travel-time error (literature)")
    ax.plot(fit["resid_ergodic"], zm, "o", color="k", mec="white", mew=0.6, ms=5,
            label="Interval residual, ergodic model", zorder=5)
    ax.set_xlim(-0.85, 0.85)
    ax.set_xlabel(r"$\ln V_{S,\mathrm{meas}} - \ln V_{S,\mathrm{pred}}$")
    ax.set_title(f"({'bd'[row]})", loc="left", fontsize=9)
    ax.text(0.97, 0.03 if row == 0 else 0.97,
            f"$N$ = {fit['N']}\n$\\delta P_i$ = {fit['dP']:+.3f} ± {fit['sd_dP']:.3f}\n"
            f"$\\lambda_i$ = {fit['lam']:.2f} (SD ×{np.sqrt(fit['lam']):.2f})",
            transform=ax.transAxes, ha="right", va="bottom" if row == 0 else "top", fontsize=7.5,
            bbox=dict(facecolor="white", edgecolor="0.8", pad=3))
    ax.grid(color="0.9", lw=0.5)

h0, l0 = axes[0, 0].get_legend_handles_labels()
h1, l1 = axes[0, 1].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(FIGURES / "profile_update_examples.png", dpi=300)
