"""The website's JavaScript model must give the same results as the Python package. Needs node."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cpt_vs_tool import model
from test_model import CASES, load_example

WEB = Path(__file__).parents[1] / "web"
SCRIPT = """
const M = require(process.argv[1]), inp = JSON.parse(require("fs").readFileSync(0, "utf8"));
const p = M.processCPT(inp.cpt, inp.gwt), fit = M.updateProfile(p, inp.layers, inp.unit);
const e = M.predict(p, inp.unit, null), u = M.predict(p, inp.unit, fit), a = x => Array.from(x);
console.log(JSON.stringify({ Qtn: a(p.Qtn), Ic: a(p.Ic), dP: fit.dP, sd_dP: fit.sd_dP, lam: fit.lam,
  erg: a(e.vs), erg_hi: a(e.hi), upd: a(u.vs), upd_lo: a(u.lo) }));
"""


@pytest.mark.skipif(shutil.which("node") is None or not WEB.exists(), reason="needs node and web/")
@pytest.mark.parametrize("pid", CASES)
def test_javascript_matches_python(pid):
    cpt, scpt, unit = load_example(pid)
    inp = {"cpt": {k: cpt[k].tolist() for k in ("depth", "qt", "fs")}, "gwt": CASES[pid][1], "unit": unit,
           "layers": scpt.to_dict("records")}
    out = subprocess.run(["node", "-e", SCRIPT, str(WEB / "model.js")], input=json.dumps(inp), text=True,
                         capture_output=True, check=True)
    js = json.loads(out.stdout)
    fit = model.update_profile(cpt, scpt, unit)
    m0, sd0, dof0 = model.predict(cpt, unit=unit)
    m1, sd1, dof1 = model.predict(cpt, fit)
    expected = {"Qtn": cpt["Qtn"], "Ic": cpt["Ic"], "dP": fit["dP"], "sd_dP": fit["sd_dP"], "lam": fit["lam"],
                "erg": np.exp(m0), "erg_hi": np.exp(model.bounds(m0, sd0, dof0)[1]),
                "upd": np.exp(m1), "upd_lo": np.exp(model.bounds(m1, sd1, dof1)[0])}
    for name, value in expected.items():
        np.testing.assert_allclose(js[name], value, rtol=1e-7, err_msg=name)
