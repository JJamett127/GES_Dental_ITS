# -*- coding: utf-8 -*-
"""
autocorrelation_sensitivity.py — Supplementary Table (tab:autocorr)
===================================================================
Sensitivity of the 2007 GES guarantee estimand to the autocorrelation
specification, by outcome and age group, on the canonical B2 design:

  - AR(1) FGLS (Prais-Winsten / GLSAR): the main model, with 95% CI
    (Monte Carlo from the parameter covariance, 200,000 draws).
  - OLS with Newey-West (HAC, 3 lags) standard errors, with 95% CI.
  - Prais-Winsten point estimates at fixed autocorrelation rho in
    {0, 0.3, 0.6, 0.9}.

Point estimates are stable and negative across specifications; the interval
width---and hence whether zero is excluded---is governed by the autocorrelation
correction. On a 36-point, strongly autocorrelated series, OLS and short-lag
HAC understate uncertainty, so the AR(1) FGLS intervals are the appropriate
inference.

Input : ../data/serie_completa_por_edad_1990_2025.csv
Output: ../tables/robustez_autocorrelacion_B2.csv
Requires: numpy pandas statsmodels. Seed 20261226, N=200,000 MC draws.
"""
import numpy as np, pandas as pd
from pathlib import Path
from statsmodels.regression.linear_model import GLSAR, OLS

_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
_OUT = _ROOT / "tables"; _OUT.mkdir(parents=True, exist_ok=True)

NDRAW = 200000
SEED = 20261226
WIN = (2008, 2014)
COLS = {("Y1", "<20"): "Y1_0_19", ("Y1", "20+"): "Y1_20mas",
        ("Y2", "<20"): "Y2_0_19", ("Y2", "20+"): "Y2_20mas"}


def series(w, oc, ed):
    s = w[["anio", COLS[(oc, ed)]]].copy()
    s.columns = ["anio", "tasa"]
    s["z"] = np.log(s["tasa"])
    return s.dropna().sort_values("anio")


def diseno_B2(anios):
    t = np.asarray(anios, float); X = {"const": np.ones_like(t), "t": t - t.min()}
    X["exp_lvl"] = np.clip((t - 2000) / 2.0, 0, 1); X["exp_slp"] = np.clip(t - 2002, 0, None)
    X["ges_lvl"] = np.where(t > 2007, 1.0, np.where(t == 2007, 0.5, 0.0))
    X["ges_slp"] = np.where(t > 2007, t - 2007, np.where(t == 2007, 0.5, 0.0))
    X["pan20"] = (t == 2020).astype(float); X["pan21"] = (t == 2021).astype(float)
    return pd.DataFrame(X, index=list(anios))


def ges_combo(cols):
    yy = np.arange(WIN[0], WIN[1] + 1)
    c = np.zeros(len(cols)); c[cols.index("ges_lvl")] = 1.0
    c[cols.index("ges_slp")] = float(np.mean(yy - 2007))
    return c


def pct_ci(b, V, cols, rng):
    c = ges_combo(cols)
    dr = rng.multivariate_normal(b, V, size=NDRAW)
    pct = np.expm1(dr @ c) * 100
    return float(np.median(pct)), float(np.percentile(pct, 2.5)), float(np.percentile(pct, 97.5))


def prais_fixed(y, X, rho):
    """Prais-Winsten point estimate at a fixed autocorrelation rho."""
    y = y.astype(float); X = X.astype(float)
    yt = y[1:] - rho * y[:-1]; Xt = X[1:] - rho * X[:-1]
    y0 = np.sqrt(1 - rho ** 2) * y[0]; X0 = np.sqrt(1 - rho ** 2) * X[0]
    Y = np.r_[y0, yt]; XX = np.vstack([X0, Xt])
    return np.linalg.lstsq(XX, Y, rcond=None)[0]


def main():
    w = pd.read_csv(_DATA / "serie_completa_por_edad_1990_2025.csv")
    w["anio"] = w["anio"].astype(int)
    rng = np.random.default_rng(SEED)
    rows = []
    for oc in ["Y1", "Y2"]:
        for ed in ["<20", "20+"]:
            s = series(w, oc, ed); X = diseno_B2(s.anio.values); cols = list(X.columns)
            Xv = X.values.astype(float); yv = s.z.values
            # AR(1) FGLS (main)
            g = GLSAR(yv, Xv, rho=1).iterative_fit(maxiter=10)
            med_g, lo_g, hi_g = pct_ci(np.asarray(g.params), np.asarray(g.cov_params()), cols, rng)
            resid = yv - Xv @ np.asarray(g.params)
            rho_hat = float(np.clip((resid[1:] @ resid[:-1]) / (resid[:-1] @ resid[:-1]), -0.99, 0.99))
            # OLS + Newey-West (HAC, 3 lags)
            o = OLS(yv, Xv).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            med_h, lo_h, hi_h = pct_ci(np.asarray(o.params), np.asarray(o.cov_params()), cols, rng)
            # fixed-rho point estimates
            pts = {r: float(np.expm1(ges_combo(cols) @ prais_fixed(yv, Xv, r)) * 100)
                   for r in (0.0, 0.3, 0.6, 0.9)}
            rows.append(dict(
                serie=f"{oc} {ed}", rho_hat=round(rho_hat, 2),
                GLSAR=f"{med_g:+.0f} ({lo_g:.0f},{hi_g:.0f})",
                OLS_HAC=f"{med_h:+.0f} ({lo_h:.0f},{hi_h:.0f})",
                p0=round(pts[0.0]), p03=round(pts[0.3]), p06=round(pts[0.6]), p09=round(pts[0.9])))
    R = pd.DataFrame(rows)
    R.to_csv(_OUT / "robustez_autocorrelacion_B2.csv", index=False)
    print(R.to_string(index=False))
    print("\nwrote robustez_autocorrelacion_B2.csv")


if __name__ == "__main__":
    main()
