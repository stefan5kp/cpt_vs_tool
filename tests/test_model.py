from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpt_vs_tool import model, processing

EXAMPLES = Path(__file__).parents[1] / "web" / "examples"
SAMPLES = Path(__file__).parents[1] / "dev" / "model5" / "results" / "model5_samples.csv"

# profile: (unit, groundwater depth, dP, sd_dP, lambda); reference values from the original implementation
CASES = {1239: ("Qoa", 23.16, -0.0939, 0.0269, 0.467), 369: ("Qal2", 2.93, -0.2605, None, 0.328),
         56: ("Qal2", 3.10, -0.0655, None, 1.610)}


def load_example(pid):
    if not EXAMPLES.exists():
        pytest.skip("web/examples is not part of this distribution")
    c = pd.read_csv(EXAMPLES / f"cpt_{pid}.csv")
    t = pd.read_csv(EXAMPLES / f"tt_{pid}.csv")
    unit, gwt = CASES[pid][:2]
    cpt = processing.process_cpt(c["depth_m"], c["qt_MPa"] * 1000, c["fs_MPa"] * 1000, gwt)
    scpt = pd.DataFrame({"ztop": t["ztop_m"], "zbot": t["zbot_m"], "tt": t["tt_ms"] / 1000})
    return cpt, scpt, unit


@pytest.mark.parametrize("pid", CASES)
def test_update_matches_reference(pid):
    cpt, scpt, unit = load_example(pid)
    fit = model.update_profile(cpt, scpt, unit)
    _, _, dP, sd, lam = CASES[pid]
    assert fit["dP"] == pytest.approx(dP, abs=2e-4)
    assert fit["lam"] == pytest.approx(lam, abs=2e-3)
    if sd:
        assert fit["sd_dP"] == pytest.approx(sd, abs=1e-4)


def test_ergodic_and_updated_predictions():
    cpt, scpt, unit = load_example(369)
    fit = model.update_profile(cpt, scpt, unit)
    m0, sd0, dof0 = model.predict(cpt, unit=unit)
    m1, _, dof1 = model.predict(cpt, fit)
    np.testing.assert_allclose(m1 - m0, fit["dP"])
    assert np.isinf(dof0) and dof1 == model.NU0 + len(scpt) - 1
    assert sd0[0] == pytest.approx(np.sqrt(model.PHI_P2P**2 + model.PHI_I2I**2
                                           + model.PHI_WI**2 * model.gamma2(1.0)))
    iv = model.predict_intervals(cpt, scpt, fit)
    assert np.all((iv.pred_lo < iv.mean_lo) & (iv.mean_lo < iv.vs) & (iv.vs < iv.mean_hi) & (iv.mean_hi < iv.pred_hi))


def test_gamma2_limits():
    assert model.gamma2(0.0) == 1.0
    assert model.gamma2(1e-6) == pytest.approx(1.0, abs=1e-4)
    assert model.gamma2(100.0) == pytest.approx(model.THETA_V / 100.0, rel=1e-2)


def test_unknown_unit():
    cpt = pd.DataFrame({"depth": [1.0], "Qtn": [50.0], "Ic": [2.0], "sigv_eff_pa": [0.2]})
    with pytest.raises(ValueError, match="unknown geologic unit"):
        model.ln_vs_ergodic(cpt, "nowhere")


def test_arrivals_to_intervals():
    z, x, v = np.array([1.0, 2.0, 4.0]), 0.5, 200.0
    iv = processing.arrivals_to_intervals(z, np.hypot(z, x) / v, x)
    np.testing.assert_allclose((iv.zbot - iv.ztop) / iv.tt, v)


def test_coefficients_are_posterior_means():
    if not SAMPLES.exists():
        pytest.skip("dev/ is not part of this distribution")
    m = pd.read_csv(SAMPLES).mean()
    np.testing.assert_allclose([model.B, model.B2, model.B3, model.B4, model.B5],
                               m[["b1", "Kc_slope", "Kc_center", "fIc_slope", "fIc_center"]], atol=1e-6)
    np.testing.assert_allclose(list(model.A_G.values()), m[["a_" + k.replace("/", "_") for k in model.A_G]], atol=1e-6)
    np.testing.assert_allclose([model.PHI_P2P, model.PHI_I2I, model.PHI_WI, model.THETA_V],
                               m[["phi_p2p", "phi_l2l", "phi_wl", "theta_v"]], atol=1e-6)
