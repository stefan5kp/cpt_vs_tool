"""CPT processing for the Zhang et al. (2026) CPT-Vs model: unit weight, stresses, inverse filter, Qtn and Ic.

This is the processing used to build the regression inputs, so profiles processed here are consistent with the
model coefficients in ``cpt_vs_tool.model``:

* total unit weight from Robertson and Cabal (2010), integrated with the trapezoidal rule
* hydrostatic pore pressure below the groundwater table, zero above it
* inverse filtering of qt and fs (Boulanger and DeJong 2018), from ``ngl_tools``
* Qtn and Ic from Robertson (2009) with an iterated stress exponent, from ``ngl_tools``
"""
import numpy as np
import pandas as pd
from ngl_tools import smt

PA = 101.325      # atmospheric pressure [kPa]
GAMMA_W = 9.81    # unit weight of water [kN/m3]


def process_cpt(depth, qt, fs, gwt, inverse_filter=True):
    """Process a CPT sounding.

    Parameters
    ----------
    depth : array, depth [m], increasing and evenly spaced
    qt : array, corrected tip resistance [kPa] (qc was used in the regression because u2 is rarely available)
    fs : array, sleeve friction [kPa]; missing values are interpolated
    gwt : float, groundwater depth [m]
    inverse_filter : bool, apply the Boulanger and DeJong (2018) inverse filter (as in the regression)

    Returns
    -------
    DataFrame with columns depth, qt, fs, qt_inv, fs_inv, sigv, sigv_eff [kPa], sigv_eff_pa, Qtn, Ic.
    This is the ``cpt`` input of the functions in ``cpt_vs_tool.model``.
    """
    z = np.asarray(depth, dtype=float)
    qt = np.asarray(qt, dtype=float)
    fs = pd.Series(np.asarray(fs, dtype=float)).interpolate(limit_direction="both").to_numpy(copy=True)
    if len(z) < 2 or np.any(np.diff(z) <= 0):
        raise ValueError("depth must be strictly increasing and have at least two values")

    rf = np.clip(fs, 1e-3, None) / np.clip(qt, 1e-3, None) * 100
    gamma = GAMMA_W * (0.27 * np.log10(rf) + 0.36 * np.log10(np.clip(qt, 1e-3, None) / PA) + 1.236)
    sv = np.cumsum(np.concatenate(([gamma[0] * z[0]], 0.5 * (gamma[1:] + gamma[:-1]) * np.diff(z))))
    svp = sv - np.clip(GAMMA_W * (z - gwt), 0.0, None)

    # The ngl_tools functions modify their inputs, so they are given copies
    qt_inv, fs_inv = qt.copy(), fs.copy()
    if inverse_filter:
        qt_inv, fs_inv, _ = smt.cpt_inverse_filter(qt.copy(), z.copy(), fs=fs.copy(), sigmav=sv.copy(),
                                                   sigmavp=svp.copy(), low_pass=True, smooth=True,
                                                   remove_interface=True)
    Ic, Qtn, _ = smt.get_Ic_Qtn_Fr(qt_inv.copy(), fs_inv.copy(), sv.copy(), svp.copy())
    return pd.DataFrame({"depth": z, "qt": qt, "fs": fs, "qt_inv": qt_inv, "fs_inv": fs_inv, "sigv": sv,
                         "sigv_eff": svp, "sigv_eff_pa": svp / PA, "Qtn": Qtn, "Ic": Ic})


def arrivals_to_intervals(depth, arrival_time, source_offset=0.0):
    """Convert SCPT arrival times to vertical interval travel times (straight-ray correction for source offset).

    depth and source_offset in m. The result has columns ztop, zbot [m] and tt (same time unit as arrival_time;
    ``cpt_vs_tool.model`` needs seconds). Intervals with a non-positive travel time are dropped.
    """
    z = np.asarray(depth, dtype=float)
    t = np.asarray(arrival_time, dtype=float) * z / np.hypot(z, source_offset)
    out = pd.DataFrame({"ztop": z[:-1], "zbot": z[1:], "tt": np.diff(t)})
    return out[out["tt"] > 0].reset_index(drop=True)
