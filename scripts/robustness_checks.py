# -*- coding: utf-8 -*-
"""
robustness_checks.py — Table 5 of the manuscript (tab:robustness)
=================================================================
Statistical power / minimum detectable effect, the formal age-difference test,
and temporal placebos (2004, 2011, 2012), all on the canonical B2 model
(see its_revision_analisis.py). Reproduces the three panels of Table 5.

  Panel A  Minimum detectable effect (MDE): for each series the GES estimand
           (mean 2008-2014 deviation), its log-scale SE from the Monte Carlo
           draws, and the smallest true effect detectable with 80% power at a
           two-sided 5% level, MDE = expm1(z * SE) with z = z_0.975 + z_0.80.
  Panel B  Age difference in the guarantee effect (under-20 minus adult), in
           percentage points, from the paired draws of the two age-specific
           fits, with 95% CI and a two-sided Monte Carlo p-value.
  Panel C  Temporal placebos: a false level shift at 2004 (outside the window)
           and at 2011 and 2012 (inside the 2008-2014 window), each added to
           the full B2 design; * marks a 95% CI that excludes zero.

Monte Carlo CIs may differ by +-1 in the last digit between runs/machines
(seed 20261226, N=200,000); see tables/README.md.

Requires: pandas numpy scipy statsmodels.  Writes three CSVs to ../tables/.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
from statsmodels.regression.linear_model import GLSAR

_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
_OUT = _ROOT / "tables"; _OUT.mkdir(parents=True, exist_ok=True)

NDRAW = 200000
SEED = 20261226
WIN = (2008, 2014)
EDADES = ["<20", "20+"]
COLS = {("Y1", "<20"): "Y1_0_19", ("Y1", "20+"): "Y1_20mas",
        ("Y2", "<20"): "Y2_0_19", ("Y2", "20+"): "Y2_20mas"}


def cargar():
    w = pd.read_csv(_DATA / "serie_completa_por_edad_1990_2025.csv")
    w["anio"] = w["anio"].astype(int)
    rows = []
    for (oc, ed), col in COLS.items():
        for _, r in w.iterrows():
            tasa = pd.to_numeric(r[col], errors="coerce")
            rows.append(dict(anio=int(r["anio"]), outcome=oc, edad=ed,
                             z=np.log(tasa) if tasa and tasa > 0 else np.nan))
    return pd.DataFrame(rows)


def diseno_B2(anios):
    t = np.asarray(anios, float); X = {"const": np.ones_like(t), "t": t - t.min()}
    X["exp_lvl"] = np.clip((t - 2000) / 2.0, 0, 1)
    X["exp_slp"] = np.clip(t - 2002, 0, None)
    X["ges_lvl"] = np.where(t > 2007, 1.0, np.where(t == 2007, 0.5, 0.0))
    X["ges_slp"] = np.where(t > 2007, t - 2007, np.where(t == 2007, 0.5, 0.0))
    X["pan20"] = (t == 2020).astype(float); X["pan21"] = (t == 2021).astype(float)
    return pd.DataFrame(X, index=list(anios))


def ges_dlog(s, rng, win=WIN):
    """Monte Carlo draws of the GES estimand on the log scale (mean over window)."""
    yy = np.arange(win[0], win[1] + 1)
    X = diseno_B2(s.anio.values)
    g = GLSAR(s.z.values, X.values, rho=1).iterative_fit(maxiter=10)
    b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
    dr = rng.multivariate_normal(b, cov, size=NDRAW)
    il, isl = cols.index("ges_lvl"), cols.index("ges_slp")
    return np.array([np.mean(bb[il] + bb[isl] * (yy - 2007)) for bb in dr])


def diseno_placebo(anios, cut):
    X = diseno_B2(anios); t = np.asarray(anios, float)
    X["plc"] = (t >= cut).astype(float)       # false level shift at <cut>
    return X[["const", "t", "exp_lvl", "exp_slp", "plc", "ges_lvl", "ges_slp", "pan20", "pan21"]]


def placebo_pct(s, cut, rng):
    X = diseno_placebo(s.anio.values, cut)
    g = GLSAR(s.z.values, X.values, rho=1).iterative_fit(maxiter=10)
    b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
    dr = rng.multivariate_normal(b, cov, size=NDRAW)
    return np.expm1(dr[:, cols.index("plc")]) * 100


def main():
    df = cargar()
    rng = np.random.default_rng(SEED)
    zc = norm.ppf(0.975) + norm.ppf(0.80)     # 2.8016: two-sided 5%, 80% power

    # ---- Panel A: MDE (and keep the dlog draws for Panel B) ----
    dlogs, filasA = {}, []
    for oc in ["Y1", "Y2"]:
        for ed in EDADES:
            s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"])
            dl = ges_dlog(s, rng); dlogs[(oc, ed)] = dl
            pct = float(np.expm1(np.median(dl)) * 100)
            se = float(np.std(dl, ddof=1))
            mde = float(np.expm1(zc * se) * 100)
            filasA.append(dict(outcome=oc, edad=ed, GES_pct=round(pct),
                               SE_log=round(se, 2), MDE_pct=round(mde)))
    A = pd.DataFrame(filasA)
    A.to_csv(_OUT / "robustez_mde_B2.csv", index=False)

    # ---- Panel B: age difference (<20 minus 20+), percentage points ----
    filasB = []
    for oc in ["Y1", "Y2"]:
        d = (np.expm1(dlogs[(oc, "<20")]) - np.expm1(dlogs[(oc, "20+")])) * 100
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d < 0).mean(), (d > 0).mean())
        filasB.append(dict(outcome=oc, diff_pp=round(float(np.median(d))),
                           IC95=f"({lo:.0f},{hi:.0f})", p=round(float(p), 2)))
    B = pd.DataFrame(filasB)
    B.to_csv(_OUT / "robustez_diferencia_edad_B2.csv", index=False)

    # ---- Panel C: temporal placebos 2004 / 2011 / 2012 ----
    filasC = []
    for oc in ["Y1", "Y2"]:
        for ed in EDADES:
            s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"])
            row = dict(outcome=oc, edad=ed)
            for cut in (2004, 2011, 2012):
                p = placebo_pct(s, cut, rng); lo, hi = np.percentile(p, [2.5, 97.5])
                excl = (lo > 0) or (hi < 0)
                row[f"plc_{cut}"] = f"{np.median(p):+.0f}" + ("*" if excl else "")
                row[f"plc_{cut}_IC95"] = f"({lo:.0f},{hi:.0f})"
            filasC.append(row)
    C = pd.DataFrame(filasC)
    C.to_csv(_OUT / "robustez_placebos_B2.csv", index=False)

    print("Panel A — MDE:\n", A.to_string(index=False))
    print("\nPanel B — age difference:\n", B.to_string(index=False))
    print("\nPanel C — placebos (* = 95% CI excludes 0):\n", C.to_string(index=False))
    print("\nWrote: robustez_mde_B2.csv, robustez_diferencia_edad_B2.csv, robustez_placebos_B2.csv")


if __name__ == "__main__":
    main()
