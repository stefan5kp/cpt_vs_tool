"""
Kcv (Kc for shear wave velocity) and the stress exponent m vs. Ic (figures/Kc_m_Ic.png), Model 5 posterior means:
  Kcv = 1 + 5 / (1 + exp(-b2 (Ic - b3))),  m = 0.2 + 0.25 / (1 + exp(-b4 (Ic - b5)))

Usage: python fig_kc_m_vs_ic.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES
from cpt_vs_tool.model import kcv, stress_exponent

fig, ax = plt.subplots(ncols=2, figsize=(6,3))

Ic_plot = np.linspace(1, 4, 1000)
ax[0].plot(Ic_plot, kcv(Ic_plot), zorder=2)
ax[1].plot(Ic_plot, stress_exponent(Ic_plot), zorder=2)
ax[0].set_xlabel(r"$I_c$")
ax[1].set_xlabel(r"$I_c$")
ax[0].set_ylabel(r"$K_{cv}$")
ax[1].set_ylabel(r"$m$")
ax_labels = ['(a)', '(b)']

for i, a in enumerate(ax):
    a.grid(True, alpha=0.5, zorder=1)
    a.annotate(ax_labels[i], xy=(0.9, 0.02), xycoords="axes fraction")
plt.tight_layout()
plt.savefig(FIGURES / 'Kc_m_Ic.png', dpi=300, bbox_inches='tight')
