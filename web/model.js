/*
 * CPT–VS model (Zhang, Brandenberg and Stewart 2026), browser / Web Worker / Node port of
 *   src/cpt_vs_tool/processing.py  unit weight, stresses, inverse filter, Qtn and Ic
 *   ngl_tools.smt                  cpt_inverse_filter (Boulanger and DeJong 2018), get_Ic_Qtn_Fr
 *   src/cpt_vs_tool/model.py       ergodic model and profile-specific Bayesian update
 * tests/test_web_model.py checks that this file and the Python package give the same results.
 * Units: depth m, stresses and CPT resistances kPa, travel time s.
 */
(function (root) {
  "use strict";
  const PA = 101.325, GAMMA_W = 9.81;

  // ---- Model 5 posterior means -------------------------------------------------------------------------------
  const B = 0.232778, B2 = 6.346458, B3 = 2.201118, B4 = 16.105461, B5 = 2.748725;
  const A_G = {
    Beach_Dune: 4.358882, Floodplain: 4.208983, Glacial: 4.153169, Lagoonal: 4.150453, Valley_Train: 4.198097,
    "af/Qi": 4.272218, Qal1: 4.300390, Qal2: 4.357765, Qal3: 4.330635, Qoa: 4.467774, Qs: 4.363407,
  };
  const PHI_P2P = 0.118376, PHI_I2I = 0.166428, PHI_WI = 0.453864, THETA_V = 0.187014;
  const NU0 = 3.5, S0SQ = 0.48;

  // ---- small numeric helpers ---------------------------------------------------------------------------------
  const log10 = Math.log10;
  function lgamma(x) {               // Lanczos
    const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1;
    let a = c[0];
    const t = x + g + 0.5;
    for (let i = 1; i < g + 2; i++) a += c[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  function betacf(a, b, x) {         // continued fraction for incomplete beta (Numerical Recipes)
    const FPMIN = 1e-300;
    let qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    d = 1 / d;
    let h = d;
    for (let m = 1; m <= 300; m++) {
      const m2 = 2 * m;
      let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d; h *= d * c;
      aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d;
      const del = d * c;
      h *= del;
      if (Math.abs(del - 1) < 1e-14) break;
    }
    return h;
  }
  function ibeta(a, b, x) {          // regularized incomplete beta I_x(a, b)
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    return x < (a + 1) / (a + b + 2) ? bt * betacf(a, b, x) / a : 1 - bt * betacf(b, a, 1 - x) / b;
  }
  function tcdf(t, nu) {
    const x = nu / (nu + t * t), p = 0.5 * ibeta(nu / 2, 0.5, x);
    return t >= 0 ? 1 - p : p;
  }
  function normInv(p) {              // Acklam
    const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2,
      -3.066479806614716e1, 2.506628277459239], b = [-5.447609879822406e1, 1.615858368580409e2,
      -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1], c = [-7.784894002430293e-3,
      -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
      d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    const pl = 0.02425;
    let q, r;
    if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    q = p - 0.5; r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  /** Quantile of the standard normal (dof = Infinity) or Student-t distribution. */
  function quantile(p, dof) {
    const z = normInv(p);
    if (!isFinite(dof)) return z;
    let lo = -1e3, hi = 1e3;
    for (let i = 0; i < 200; i++) {
      const mid = 0.5 * (lo + hi);
      if (tcdf(mid, dof) < p) lo = mid; else hi = mid;
      if (hi - lo < 1e-12) break;
    }
    return 0.5 * (lo + hi);
  }

  // ---- stresses (processing.py) -----------------------------------------------------------------------
  /** Total unit weight (Robertson and Cabal 2010) and vertical stresses; zero pore pressure above the GWT. */
  function stresses(z, qt, fs, gwt) {
    const n = z.length, gamma = new Float64Array(n), sv = new Float64Array(n), svp = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const q = Math.max(qt[i], 1e-3), f = Math.max(fs[i], 1e-3);
      const rf = f / q * 100;
      gamma[i] = GAMMA_W * (0.27 * log10(rf) + 0.36 * log10(q / PA) + 1.236);
    }
    sv[0] = gamma[0] * z[0];
    for (let i = 1; i < n; i++) sv[i] = sv[i - 1] + 0.5 * (gamma[i] + gamma[i - 1]) * (z[i] - z[i - 1]);
    for (let i = 0; i < n; i++) svp[i] = sv[i] - Math.max(GAMMA_W * (z[i] - gwt), 0);
    return { gamma, sv, svp };
  }

  /** Linear interpolation over missing (NaN) values, extrapolating with the nearest value. */
  function fillMissing(y) {
    const out = Float64Array.from(y), idx = [];
    for (let i = 0; i < out.length; i++) if (isFinite(out[i])) idx.push(i);
    if (!idx.length) throw new Error("no valid values");
    for (let i = 0; i < out.length; i++) {
      if (isFinite(out[i])) continue;
      let k = idx.findIndex(j => j > i);
      if (k <= 0) out[i] = out[idx[k < 0 ? idx.length - 1 : 0]];
      else { const a = idx[k - 1], b = idx[k]; out[i] = out[a] + (out[b] - out[a]) * (i - a) / (b - a); }
    }
    return out;
  }

  // ---- Ic, Qtn, Fr (ngl_tools.smt.get_Ic_Qtn_Fr; arrays are modified in place, as in Python) ------------------
  function getIcQtnFr(qt, fs, sigmav, sigmavp, pa = PA, maxiter = 30) {
    const n = qt.length;
    for (let i = 0; i < n; i++) {
      if (qt[i] <= sigmav[i]) qt[i] = sigmav[i] + 0.001 * pa;
      if (fs[i] <= 0) fs[i] = 0.001 * pa;
      if (sigmav[i] <= 0) sigmav[i] = 0.001 * pa;
      if (sigmavp[i] <= 0) sigmavp[i] = 0.001 * pa;
    }
    const Fr = new Float64Array(n), nn = new Float64Array(n).fill(0.5), Qtn = new Float64Array(n),
      Ic = new Float64Array(n), R = new Float64Array(n), unconv = new Uint8Array(n).fill(1);
    for (let i = 0; i < n; i++) {
      Fr[i] = fs[i] / (qt[i] - sigmav[i]) * 100;
      Qtn[i] = (qt[i] - sigmav[i]) / pa * (pa / sigmavp[i]) ** nn[i];
      Ic[i] = Math.sqrt((3.47 - log10(Qtn[i])) ** 2 + (1.22 + log10(Fr[i])) ** 2);
      R[i] = 0.381 * Ic[i] + 0.05 * (sigmavp[i] / pa) - 0.15 - nn[i];
    }
    let it = 0, any = true;
    const LN10 = Math.log(10);
    while (any && it < maxiter) {
      for (let i = 0; i < n; i++) {
        if (!unconv[i]) continue;
        const s = pa / sigmavp[i], dq = (qt[i] - sigmav[i]) / pa;
        Qtn[i] = dq * s ** nn[i];
        Ic[i] = Math.sqrt((3.47 - log10(Qtn[i])) ** 2 + (1.22 + log10(Fr[i])) ** 2);
        const R1 = 0.381 * Ic[i] + 0.05 * (sigmavp[i] / pa) - 0.15 - nn[i];
        const a = -0.28818 * (s ** nn[i] * dq) / LN10 + 1.0;        // verbatim from ngl_tools
        const dRdn = 0.381 * a * Math.log(s) /
          (0.12361 * (0.81967 * Math.log(Fr[i]) / LN10 + 1) ** 2 + a ** 2) ** 0.5 * LN10 - 1.0;
        const nlast = nn[i];
        nn[i] = Math.min(1, Math.max(0, nn[i] - R1 / dRdn));       // clipped before R2, as in Python
        R[i] = Math.min(Math.abs(R1), Math.abs(nn[i] - nlast));
      }
      any = false;
      for (let i = 0; i < n; i++) { unconv[i] = Math.abs(R[i]) > 0.01 ? 1 : 0; if (unconv[i]) any = true; }
      it++;
    }
    return { Ic, Qtn, Fr };
  }

  // ---- inverse filter (ngl_tools.smt.cpt_inverse_filter, Boulanger and DeJong 2018) ---------------------------
  function convolveQ(qt, depth, dc, z50ref) {
    // m50 = 0.5, mq = 2, mz = 3 (defaults); returns sum_m qt[m] w[m,k] / sum_m w[m,k]
    const n = qt.length, out = new Float64Array(n);
    for (let i = 0; i < n; i++) if (qt[i] < 0.01) qt[i] = 0.01;
    for (let k = 0; k < n; k++) {
      let num = 0, den = 0;
      const qk = qt[k];
      for (let m = 0; m < n; m++) {
        const z = (depth[m] - depth[k]) / dc;            // zprime[m, k]
        const r = qk / qt[m];                            // qt_ratio[m, k]
        const C1 = z > 0 ? 1.0 : (z < -4 ? 0.5 : 1 + z / 8.0);
        const C2 = z < 0 ? 0.8 : 1.0;
        const w2 = Math.sqrt(2.0 / (1.0 + 1.0 / (r * r)));
        const z50 = 1.0 + 2.0 * (C2 * z50ref - 1.0) * (1.0 - 1.0 / (1.0 + Math.sqrt(r)));
        const u = Math.abs(z / z50);
        const w = C1 / (1 + u * u * u) * w2;
        num += qt[m] * w; den += w;
      }
      out[k] = num / den;
    }
    return out;
  }

  function smoothFn(y, span) {
    if (span % 2 === 0) span -= 1;
    const n = y.length, out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const sub = Math.floor(Math.min(i, (span - 1) / 2, n - i));
      let s = 0;
      for (let j = i - sub; j <= i + sub && j < n; j++) s += y[j];
      out[i] = s / (Math.min(i + sub, n - 1) - (i - sub) + 1);
    }
    return out;
  }

  function removeInterface(qtrial, depth, rateLim, dc) {
    const n = qtrial.length, q = Float64Array.from(qtrial), m = [];
    const dz = (Math.max(...depth) - Math.min(...depth)) / (n - 1);
    let inTZ = false, dir = 0, ind1 = 0, ind2 = 0;
    const sign = Math.sign;
    for (let i = 0; i < n - 1; i++) {
      m.push(Math.log(qtrial[i + 1] / qtrial[i]) / (dz / dc));
      const mprev = i > 0 ? m[i - 1] : m[m.length - 1];  // Python m[i-1] with i = 0 is m[-1] = m[0]
      if (Math.abs(m[i]) > rateLim / 5.0 && !inTZ) {
        ind1 = i; inTZ = true; dir = m[i] > 0 ? 1 : -1;
        continue;
      }
      if ((m[i] <= rateLim / 5.0 || sign(m[i]) !== sign(mprev)) && inTZ && dir === 1) {
        inTZ = false; ind2 = i;
        if (Math.max(...m.slice(ind1, ind2)) < rateLim) continue;
        if ((depth[ind2] - depth[ind1]) / dc > 3) {
          const ind3 = Math.trunc(0.5 * (ind1 + ind2));
          if ((depth[ind2] - depth[ind1]) / dc > 12) {
            ind1 = Math.max(ind3 - Math.trunc(6 * dc / dz), 0);
            ind2 = Math.min(ind3 + Math.trunc(6 * dc / dz), n - 1);
          }
          for (let j = ind1; j < ind2; j++) q[j] = j <= ind1 + 0.4 * (ind2 - ind1) ? qtrial[ind1] : qtrial[ind2];
        }
      }
      if ((-m[i] <= rateLim / 5.0 || sign(m[i]) !== sign(mprev)) && inTZ && dir === -1) {
        inTZ = false; ind2 = i;
        if (-Math.min(...m.slice(ind1, ind2)) < rateLim) continue;
        if ((depth[ind2] - depth[ind1]) / dc > 3) {
          const ind3 = Math.trunc(0.5 * (ind1 + ind2));
          if ((depth[ind2] - depth[ind1]) / dc > 18) {
            ind1 = Math.max(ind3 - Math.trunc(9 * dc / dz), 0);
            ind2 = Math.min(ind3 + Math.trunc(9 * dc / dz), n - 1);
          }
          for (let j = ind1; j < ind2; j++) q[j] = j <= ind1 + 0.6 * (ind2 - ind1) ? qtrial[ind1] : qtrial[ind2];
        }
      }
    }
    return q;
  }

  /**
   * Inverse filter qt and fs. qt, fs, sigmav, sigmavp in kPa (copies are made). Returns {qt, fs, iterations}.
   * onProgress(j, err) is called each iteration.
   */
  function inverseFilter(qt0, depth, fs0, sv0, svp0, onProgress) {
    const n = depth.length, dc = 0.03568, z50ref = 4.2, niter = 500, rateLim = 0.1, tol = 1e-6;
    const qt = Float64Array.from(qt0);
    for (let i = 0; i < n; i++) if (qt[i] < 0.01) qt[i] = 0.01;
    const dz = (Math.max(...depth) - Math.min(...depth)) / n;
    let qcon = convolveQ(Float64Array.from(qt), depth, dc, z50ref);
    let qtrial = new Float64Array(n);
    for (let i = 0; i < n; i++) qtrial[i] = Math.max(0.5 * qt[i], 2 * qt[i] - qcon[i]);
    let qlast = Float64Array.from(qt), errLast = 0, iters = 0;
    const sumq = qt.reduce((s, v) => s + Math.abs(v), 0);
    const span = Math.max(3.0, Math.ceil(0.866 * dc / dz));
    for (let j = 0; j < niter; j++) {
      let e = 0;
      for (let i = 0; i < n; i++) e += Math.abs(qtrial[i] - qlast[i]);
      const err = e / sumq;
      if (Math.abs(err) < tol || Math.abs(err - errLast) < tol) break;
      errLast = err;
      qlast = Float64Array.from(qtrial);
      qcon = convolveQ(qtrial, depth, dc, z50ref);            // clamps qtrial in place, as in Python
      const next = new Float64Array(n);
      for (let i = 0; i < n; i++) next[i] = qt[i] + qtrial[i] - qcon[i];
      qtrial = smoothFn(next, span);
      iters = j + 1;
      if (onProgress) onProgress(iters, err);
    }
    qtrial = convolveQ(qtrial, depth, dc, 0.866);                // low-pass
    qtrial = removeInterface(qtrial, depth, rateLim, dc);
    // fs correction (copies of fs, sigmav, sigmavp are clamped as in Python)
    const fs = Float64Array.from(fs0), sv = Float64Array.from(sv0), svp = Float64Array.from(svp0);
    for (let i = 0; i < n; i++) {
      if (fs[i] < 0.001) fs[i] = 0.001;
      if (sv[i] < 0.001) sv[i] = 0.1;
      if (svp[i] <= 0) svp[i] = 0.1;
    }
    const meas = getIcQtnFr(qt, fs, sv, svp);
    const inv = getIcQtnFr(qtrial, fs, sv, svp);
    const fsInv = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let F = 10 ** ((3.47 - log10(inv.Qtn[i])) / (3.47 - log10(meas.Qtn[i])) * (1.22 + log10(meas.Fr[i])) - 1.22);
      if (F < 0.001) F = 0.001;
      fsInv[i] = F / 100 * (qtrial[i] - sv[i]);
      if (fsInv[i] < 0.01) fsInv[i] = 0.01;
    }
    return { qt: qtrial, fs: fsInv, iterations: iters };
  }

  // ---- full CPT processing -------------------------------------------------------------------------------------
  /**
   * cpt: {depth[m], qt[kPa], fs[kPa]}; gwt [m]. Returns per-point arrays including Qtn, Ic and sigv_eff_pa.
   */
  function processCPT(cpt, gwt, { inverse = true, onProgress } = {}) {
    const z = Float64Array.from(cpt.depth), qt = Float64Array.from(cpt.qt), fs = fillMissing(cpt.fs);
    const { gamma, sv, svp } = stresses(z, qt, fs, gwt);
    let qtI = qt, fsI = fs, iterations = 0;
    if (inverse) {
      const r = inverseFilter(qt, z, fs, sv, svp, onProgress);
      qtI = r.qt; fsI = r.fs; iterations = r.iterations;
    }
    const { Ic, Qtn } = getIcQtnFr(Float64Array.from(qtI), Float64Array.from(fsI), Float64Array.from(sv),
      Float64Array.from(svp));
    const sigv_eff_pa = Float64Array.from(svp, v => v / PA);
    return { depth: z, qt, fs, qt_inv: qtI, fs_inv: fsI, gamma, sv, svp, Qtn, Ic, sigv_eff_pa, iterations,
      inverse };
  }

  // ---- model (model.py) ----------------------------------------------------------------------------------
  function gamma2(ell, thetaV = THETA_V) {
    const u = 2 * ell / thetaV;
    return u > 0 ? 2 / (u * u) * (u + Math.expm1(-u)) : 1;
  }
  function kcv(Ic) { return 1 + 5 / (1 + Math.exp(-B2 * (Ic - B3))); }
  function mExp(Ic) { return 0.2 + 0.25 / (1 + Math.exp(-B4 * (Ic - B5))); }
  function lnVsErgodic(p, unit) {
    const a = A_G[unit];
    if (a === undefined) throw new Error(`unknown geology unit ${unit}`);
    return Float64Array.from(p.Ic, (ic, i) => B * Math.log(kcv(ic) * p.Qtn[i]) + mExp(ic) * Math.log(p.sigv_eff_pa[i]) + a);
  }
  /** Ergodic travel time of each interval: thickness times mean slowness of CPT readings in [ztop, zbot). */
  function intervalTravelTimes(p, layers, unit) {
    const z = p.depth, S = Float64Array.from(lnVsErgodic(p, unit), v => Math.exp(-v));
    const zmax = Math.max(...z);
    return layers.map(({ ztop, zbot }) => {
      let s = 0, n = 0;
      for (let i = 0; i < z.length; i++) {
        const inside = zbot < zmax ? (z[i] >= ztop && z[i] < zbot) : (z[i] >= ztop && z[i] <= zbot);
        if (inside) { s += S[i]; n++; }
      }
      return n ? (zbot - ztop) * s / n : NaN;
    });
  }
  /** Profile-specific update from interval travel times layers = [{ztop, zbot, tt[s]}]. */
  function updateProfile(p, layers, unit, nu0 = NU0, s0sq = S0SQ) {
    layers = [...layers].sort((a, b) => a.ztop - b.ztop);
    const ttPop = intervalTravelTimes(p, layers, unit);
    const L = layers.map(l => l.zbot - l.ztop), tt = layers.map(l => l.tt);
    const r = ttPop.map((t, i) => Math.log(t) - Math.log(tt[i]));
    const d = L.map(l => PHI_I2I ** 2 + PHI_WI ** 2 * gamma2(l));
    const N = r.length;
    const sw = d.reduce((s, v) => s + 1 / v, 0);
    const rbar = r.reduce((s, v, i) => s + v / d[i], 0) / sw;
    const Q = r.reduce((s, v, i) => s + (v - rbar) ** 2 / d[i], 0);
    const lam = (nu0 * s0sq + Q) / (nu0 + N - 1);
    const dof = nu0 + N - 1;
    const w = sw / lam;
    const k = PHI_P2P ** 2 * w / (1 + PHI_P2P ** 2 * w);
    const dP = k * rbar, varDP = 1 / (1 / PHI_P2P ** 2 + w);
    return { unit, dP, sd_dP: Math.sqrt(varDP), k, rbar, se_rbar: 1 / Math.sqrt(w), N, Q, lam, dof,
      layers, tt_pop: ttPop, resid: r, vs_meas: L.map((l, i) => l / tt[i]), vs_pop: L.map((l, i) => l / ttPop[i]),
      vs_updated: L.map((l, i) => l / ttPop[i] * Math.exp(dP)) };
  }
  function params(fit) {
    return fit ? { dP: fit.dP, varDP: fit.sd_dP ** 2, lam: fit.lam, dof: fit.dof }
      : { dP: 0, varDP: PHI_P2P ** 2, lam: 1, dof: Infinity };
  }
  /** Point profile of Vs (median) with central p range for ln Vs averaged over length ell. */
  function predict(p, unit, fit = null, ell = 1.0, prob = 0.90) {
    const { dP, varDP, lam, dof } = params(fit);
    const sd = Math.sqrt(varDP + lam * (PHI_I2I ** 2 + PHI_WI ** 2 * gamma2(ell)));
    const q = quantile(0.5 + prob / 2, dof), m = lnVsErgodic(p, unit);
    return { sd, dof, q, vs: Float64Array.from(m, v => Math.exp(v + dP)),
      lo: Float64Array.from(m, v => Math.exp(v + dP - q * sd)), hi: Float64Array.from(m, v => Math.exp(v + dP + q * sd)) };
  }
  /** Interval Vs with mean and prediction ranges (model.predict_intervals). */
  function predictIntervals(p, layers, unit, fit = null, prob = 0.90) {
    const { dP, varDP, lam, dof } = params(fit);
    const tt = intervalTravelTimes(p, layers, unit), q = quantile(0.5 + prob / 2, dof);
    return layers.map((l, i) => {
      const L = l.zbot - l.ztop, m = Math.log(L / tt[i]) + dP;
      const sdm = Math.sqrt(varDP), sdp = Math.sqrt(varDP + lam * (PHI_I2I ** 2 + PHI_WI ** 2 * gamma2(L)));
      return { ztop: l.ztop, zbot: l.zbot, vs: Math.exp(m), tt: tt[i] * Math.exp(-dP),
        mean_lo: Math.exp(m - q * sdm), mean_hi: Math.exp(m + q * sdm), pred_lo: Math.exp(m - q * sdp), pred_hi: Math.exp(m + q * sdp) };
    });
  }
  /** Time-averaged Vs between the first and last CPT depth (trapezoidal slowness). */
  function timeAveraged(depth, vs) {
    let t = 0;
    for (let i = 1; i < depth.length; i++) t += 0.5 * (1 / vs[i] + 1 / vs[i - 1]) * (depth[i] - depth[i - 1]);
    return (depth[depth.length - 1] - depth[0]) / t;
  }

  const api = { PA, A_G, PHI_P2P, PHI_I2I, PHI_WI, THETA_V, NU0, S0SQ, B, B2, B3, B4, B5, quantile, stresses,
    getIcQtnFr, inverseFilter, processCPT, gamma2, kcv, mExp, lnVsErgodic, intervalTravelTimes, updateProfile,
    predict, predictIntervals, timeAveraged };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CPTVS = api;
})(typeof self !== "undefined" ? self : this);
