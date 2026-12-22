"""
Posterior distributions of Model 5: (a) histograms of the fixed-effect
coefficients, standard deviations and theta_v; (b) posterior means and 95% credible intervals of the
geology-specific intercepts a.
Data: results/model5_samples.csv and results/profile_terms.csv. Output: figures/posteriors.png.

Usage: python fig_posteriors.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import FIGURES, RESULTS, load_samples

s = load_samples()
site = pd.read_csv(RESULTS / "profile_terms.csv")

params = [("b1", r"$b$"), ("Kc_slope", r"$b_2$"), ("Kc_center", r"$b_3$"), ("fIc_slope", r"$b_4$"),
          ("fIc_center", r"$b_5$"), ("phi_p2p", r"$\phi_\mathrm{P2P}$"), ("phi_l2l", r"$\phi_\mathrm{I2I}$"),
          ("phi_wl", r"$\phi_\mathrm{WI}$"), ("theta_v", r"$\theta_v$ [m]")]
geology = [("a_Beach_Dune", "Beach/dune", "Beach_Dune"), ("a_Floodplain", "Floodplain", "Floodplain"),
           ("a_Glacial", "Glacial", "Glacial"), ("a_Lagoonal", "Lagoonal", "Lagoonal"),
           ("a_Valley_Train", "Valley train", "Valley_Train"), ("a_af_Qi", "af/Qi", "af/Qi"),
           ("a_Qal1", "Qal1", "Qal1"), ("a_Qal2", "Qal2", "Qal2"), ("a_Qal3", "Qal3", "Qal3"),
           ("a_Qoa", "Qoa", "Qoa"), ("a_Qs", "Qs", "Qs")]

fig = plt.figure(figsize=(10, 6.2))
gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 0.75, 1.3], wspace=0.3, hspace=0.6)  # column 3 is a spacer for the labels of (b)

for k, (col, label) in enumerate(params):
    ax = fig.add_subplot(gs[k // 3, k % 3])
    x = s[col].to_numpy()
    lo, hi = np.percentile(x, [2.5, 97.5])
    ax.hist(x, bins=40, color="#4C78A8", alpha=0.85, edgecolor="none")
    ax.axvline(x.mean(), color="k", lw=1)
    ax.axvspan(lo, hi, color="0.5", alpha=0.15, lw=0)
    ax.set_xlabel(label, fontsize=10)
    ax.set_yticks([])
    ax.tick_params(labelsize=8)
    ax.set_title(f"{x.mean():.3g} ± {x.std():.2g}", fontsize=8)
fig.axes[0].set_title("(a)", fontsize=11, loc="left", x=-0.12, y=1.12)

ax = fig.add_subplot(gs[:, 4])
n = site.groupby("group").size()
for k, (col, name, key) in enumerate(geology):
    x = s[col].to_numpy()
    lo, hi = np.percentile(x, [2.5, 97.5])
    y = len(geology) - 1 - k
    ax.plot([lo, hi], [y, y], color="#4C78A8", lw=2)
    ax.plot(x.mean(), y, "o", color="k", ms=4)
ax.set_yticks(range(len(geology)))
ax.set_yticklabels([f"{name} ({n[key]})" for _, name, key in geology][::-1], fontsize=8)
ax.set_xlabel(r"Intercept $a$", fontsize=10)
ax.tick_params(axis="x", labelsize=8)
ax.grid(True, axis="x", alpha=0.3)
ax.set_title("(b)", fontsize=11, loc="left")

fig.savefig(FIGURES / "posteriors.png", dpi=300, bbox_inches="tight")
print("wrote", FIGURES / "posteriors.png")
