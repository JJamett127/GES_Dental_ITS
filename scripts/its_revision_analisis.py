# -*- coding: utf-8 -*-
"""
its_revision_analisis.py  (v4 — opcion B: tres interrupciones, 1990-2025)
=========================================================================
Reconstruye el modelo del manuscrito (tab:its) con el ESTIMADOR DOCUMENTADO
(contrafactual pronosticado de base_metodologica_ITS_GES.py), aplicado a las
TRES interrupciones por separado, y lo compara contra tus cifras objetivo.

  EXPANSION 2000-2002:  pre 1990-1999  ->  efecto medio 2003-2006
  GES 2007           :  pre 1990-2006  ->  efecto medio 2008-2014  (2007 = transicion)
  PANDEMIA           :  pre 2008-2019  ->  desviacion puntual 2020 y 2021

Estimador (de base_metodologica): tendencia log-lineal + AR(1) ajustada SOLO en
el pre (rho con correccion de Kendall), proyectada al post con draws Monte Carlo
(t-escalados + propagacion AR). Efecto en %: media sobre post de exp(z_obs - z_cf) - 1.

Tambien: Prais-Winsten conjunto (contraste), TOST del GES, rho, y sensibilidades
pre-especificadas (excluir 2007, iniciar 1995, cortar post 2012).

VS Code: celdas # %%.  Requisitos: pip install pandas numpy scipy statsmodels
Si las cifras NO cuadran con tab:its, ajustamos las ventanas en CFG['interrupciones'].
"""

# %% ============================================================
# CELDA 0 — Imports, CONFIG y cifras objetivo (tab:its)
# ===============================================================
import numpy as np, pandas as pd
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
from scipy.stats import norm
from statsmodels.regression.linear_model import GLSAR

rng = np.random.default_rng(20261226)

CFG = {
    "csv_path": str(_DATA / "serie_completa_por_edad_1990_2025.csv"),
    # Control negativo (fluoruro+sellantes) y poblacion, mismo folder panel_reglas:
    "componentes_path": str(_DATA / "componentes_por_tipo_1990_2025.csv"),
    "actividades_path": str(_DATA / "actividades_por_tipo_1990_2025.csv"),
    "cols_tasa": {("Y1", "<20"): "Y1_0_19", ("Y1", "20+"): "Y1_20mas",
                  ("Y2", "<20"): "Y2_0_19", ("Y2", "20+"): "Y2_20mas"},
    "col_anio": "anio",
    "interrupciones": {
        "EXPANSION": dict(evento=2000, pre=(1990, 1999), post=(2003, 2006), transicion=None),
        "GES":       dict(evento=2007, pre=(1990, 2006), post=(2008, 2014), transicion=2007),
        "PANDEMIA":  dict(evento=2020, pre=(2008, 2019), post=(2020, 2021), transicion=None),
    },
    "margen_equiv_pct": 0.15,
    "ndraw": 200000,   # alto -> IC Monte Carlo convergidos (estables en cualquier semilla)
    "out_dir": str(_ROOT / "tables"),
}
MARG = np.log(1 + CFG["margen_equiv_pct"])
Path(CFG["out_dir"]).mkdir(parents=True, exist_ok=True)
EDADES = ["<20", "20+"]

# Cifras del manuscrito (tab:its) para comparar: % (IC) por interrupcion.
TARGET = {
    ("EXPANSION", "Y1", "<20"): "+84 (-32,415)", ("EXPANSION", "Y1", "20+"): "+117 (52,213)",
    ("EXPANSION", "Y2", "<20"): "+80 (44,124)",  ("EXPANSION", "Y2", "20+"): "+74 (40,115)",
    ("GES", "Y1", "<20"): "-14 (-60,79)", ("GES", "Y1", "20+"): "-18 (-46,26)",
    ("GES", "Y2", "<20"): "-13 (-36,18)", ("GES", "Y2", "20+"): "-7 (-31,25)",
    ("PAN2020", "Y1", "<20"): "-39", ("PAN2020", "Y1", "20+"): "-51",
    ("PAN2020", "Y2", "<20"): "-48", ("PAN2020", "Y2", "20+"): "-42",
    ("PAN2021", "Y1", "<20"): "-41", ("PAN2021", "Y1", "20+"): "-35",
    ("PAN2021", "Y2", "<20"): "-35", ("PAN2021", "Y2", "20+"): "-27",
}


# %% ============================================================
# CELDA 1 — Cargar tasas y log-tasa
# ===============================================================
def cargar(cfg):
    w = pd.read_csv(cfg["csv_path"]); w[cfg["col_anio"]] = w[cfg["col_anio"]].astype(int)
    f = []
    for (oc, ed), col in cfg["cols_tasa"].items():
        for _, r in w.iterrows():
            tasa = pd.to_numeric(r[col], errors="coerce")
            f.append(dict(anio=int(r[cfg["col_anio"]]), outcome=oc, edad=ed,
                          tasa=tasa, z=np.log(tasa) if tasa and tasa > 0 else np.nan))
    return pd.DataFrame(f)

df = cargar(CFG)
print(df.pivot_table(index="anio", columns=["outcome", "edad"], values="tasa").round(1))


# %% ============================================================
# CELDA 2 — Estimador contrafactual pronosticado (base_metodologica)
# ===============================================================
def cf_forecast(anios, z, pre, post, ndraw, rng):
    anios = np.asarray(anios, float); t = anios - anios.min()
    mpre = (anios >= pre[0]) & (anios <= pre[1]) & np.isfinite(z)
    mpost = (anios >= post[0]) & (anios <= post[1])
    X = np.column_stack([np.ones(mpre.sum()), t[mpre]])
    b = np.linalg.lstsq(X, z[mpre], rcond=None)[0]
    r = z[mpre] - X @ b; n = mpre.sum()
    rho = float(np.clip((r[1:] @ r[:-1]) / (r[:-1] @ r[:-1]), -0.9, 0.9))
    rho = float(np.clip(rho + (1 + 3 * rho) / n, -0.9, 0.95))
    s2 = r @ r / (n - 2); idx = np.where(mpre)[0]
    Sg = s2 * rho ** np.abs(idx[:, None] - idx[None, :]); XtXi = np.linalg.inv(X.T @ X)
    Cb = XtXi @ X.T @ Sg @ X @ XtXi
    B = b + rng.multivariate_normal(np.zeros(2), Cb, ndraw) * \
        np.sqrt((n - 2) / rng.chisquare(n - 2, ndraw))[:, None]
    tpost = t[mpost]; gap = (anios[mpost] - anios[mpre][-1]).astype(int)
    u = np.full(ndraw, r[-1]); store = {}
    for step in range(1, int(gap.max()) + 1):
        u = rho * u + rng.normal(0, np.sqrt(s2 * (1 - rho**2)), ndraw) * \
            np.sqrt((n - 2) / rng.chisquare(n - 2, ndraw))
        store[step] = u.copy()
    eps = np.column_stack([store[int(g)] for g in gap])
    cf = B[:, [0]] + B[:, [1]] * tpost[None, :] + eps
    return cf, mpost, anios[mpost], rho

def efecto_cf(anios, z, pre, post, ndraw, rng, por_anio=False):
    cf, mpost, yrs, rho = cf_forecast(anios, z, pre, post, ndraw, rng)
    zo = z[mpost]
    dlog_year = zo[None, :] - cf                       # ndraw x npost
    if por_anio:
        res = {}
        for j, y in enumerate(yrs):
            p = np.expm1(dlog_year[:, j]) * 100
            res[int(y)] = (float(np.median(p)), float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5)))
        return res, rho
    dlog = dlog_year.mean(1); p = np.expm1(dlog) * 100
    return dict(pct=float(np.median(p)), ic=(float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))),
                dlog=dlog, rho=rho)


# %% ============================================================
# CELDA 3 — Efectos por contrafactual pronosticado vs TARGET (tab:its)
# ===============================================================
filas = []
for oc in ["Y1", "Y2"]:
    for ed in EDADES:
        s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio")
        an, z = s.anio.values, s.z.values.astype(float)
        for inter in ["EXPANSION", "GES"]:
            d = CFG["interrupciones"][inter]
            r = efecto_cf(an, z, d["pre"], d["post"], CFG["ndraw"], rng)
            filas.append(dict(interrupcion=inter, outcome=oc, edad=ed,
                              calc=f"{r['pct']:+.0f} ({r['ic'][0]:.0f},{r['ic'][1]:.0f})",
                              target=TARGET.get((inter, oc, ed), ""), rho=round(r["rho"], 2)))
        dp = CFG["interrupciones"]["PANDEMIA"]
        byyr, rho = efecto_cf(an, z, dp["pre"], dp["post"], CFG["ndraw"], rng, por_anio=True)
        for y in (2020, 2021):
            m, lo, hi = byyr[y]
            filas.append(dict(interrupcion=f"PAN{y}", outcome=oc, edad=ed,
                              calc=f"{m:+.0f} ({lo:.0f},{hi:.0f})",
                              target=TARGET.get((f"PAN{y}", oc, ed), ""), rho=round(rho, 2)))
comp = pd.DataFrame(filas)
print(comp.to_string(index=False))
comp.to_csv(Path(CFG["out_dir"]) / "comparacion_vs_tabits.csv", index=False)
print("\n-> Mira columnas calc vs target. Si GES y EXPANSION calzan ~, el estimador es el correcto.")
print("   Si no, dime y ajusto ventanas (pre/post) en CFG['interrupciones'].")


# %% ============================================================
# CELDA 4 — PW conjunto 1990-2025: GES nivel+pendiente vs GES solo-nivel
# ===============================================================
# Dos modelos segmentados conjuntos:
#   M_ls  : baseline t + exp_lvl + GES(nivel+pendiente) + pandemia
#   M_lvl : baseline t + exp_lvl + GES(solo nivel)      + pandemia
# Para cada uno, EXPANSION = exp_lvl (media 2003-06 = nivel, rampa=1),
# y GES = media 2008-2014 de su contribucion. La columna que calce con
# target identifica como el manuscrito definio el estimando del GES.
def diseno(anios, ges_slope):
    t = np.asarray(anios, float); X = {"const": np.ones_like(t), "t": t - t.min()}
    X["exp_lvl"] = np.clip((t - 2000) / 2.0, 0, 1)
    X["ges_lvl"] = np.where(t > 2007, 1.0, np.where(t == 2007, 0.5, 0.0))
    if ges_slope:
        X["ges_slp"] = np.where(t > 2007, t - 2007, np.where(t == 2007, 0.5, 0.0))
    X["pan20"] = (t == 2020).astype(float); X["pan21"] = (t == 2021).astype(float)
    return pd.DataFrame(X, index=list(anios))

def pct_fmt(a): return f"{np.median(a):+.0f} ({np.percentile(a,2.5):.0f},{np.percentile(a,97.5):.0f})"
yrs = np.arange(2008, 2015)

filas = []
for oc in ["Y1", "Y2"]:
    for ed in EDADES:
        s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"])
        row = dict(outcome=oc, edad=ed, GES_target=TARGET.get(("GES", oc, ed), ""),
                   EXP_target=TARGET.get(("EXPANSION", oc, ed), ""))
        for tag, slope in [("ls", True), ("lvl", False)]:
            X = diseno(s.anio.values, slope)
            g = GLSAR(s.z.values, X.values, rho=1).iterative_fit(maxiter=10)
            b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
            dr = rng.multivariate_normal(b, cov, size=CFG["ndraw"])
            exp = np.expm1(dr[:, cols.index("exp_lvl")]) * 100
            if slope:
                ges = np.expm1(np.array([np.mean(bb[cols.index("ges_lvl")] +
                      bb[cols.index("ges_slp")] * (yrs - 2007)) for bb in dr])) * 100
            else:
                ges = np.expm1(dr[:, cols.index("ges_lvl")]) * 100
            row[f"GES_{tag}"] = pct_fmt(ges)
            row[f"EXP_{tag}"] = pct_fmt(exp)
            # Pandemia: coeficientes pan20/pan21 (desviacion puntual de cada anio)
            if slope:  # modelo canonico (ls)
                row["PAN2020"] = pct_fmt(np.expm1(dr[:, cols.index("pan20")]) * 100)
                row["PAN2021"] = pct_fmt(np.expm1(dr[:, cols.index("pan21")]) * 100)
                row["PAN2020_target"] = TARGET.get(("PAN2020", oc, ed), "")
                row["PAN2021_target"] = TARGET.get(("PAN2021", oc, ed), "")
                # rho del modelo canonico, para reporte
                r_ar = s.z.values - X.values @ b
                row["rho"] = round(float(np.clip((r_ar[1:] @ r_ar[:-1]) /
                                    (r_ar[:-1] @ r_ar[:-1]), -0.99, 0.99)), 2)
        filas.append(row)
pw = pd.DataFrame(filas)
print("== GES: nivel+pendiente (ls) vs solo-nivel (lvl) vs target ==")
print(pw[["outcome", "edad", "GES_ls", "GES_lvl", "GES_target"]].to_string(index=False))
print("\n== EXPANSION: ls vs lvl vs target ==")
print(pw[["outcome", "edad", "EXP_ls", "EXP_lvl", "EXP_target"]].to_string(index=False))
print("\n== PANDEMIA (modelo canonico ls) vs target ==")
print(pw[["outcome", "edad", "PAN2020", "PAN2020_target", "PAN2021", "PAN2021_target"]].to_string(index=False))
print("\n== tab:its propuesto (modelo B canonico = ls) ==")
tabits_B = pw[["outcome", "edad", "EXP_ls", "GES_ls", "PAN2020", "PAN2021", "rho"]].copy()
tabits_B.columns = ["outcome", "edad", "EXPANSION", "GES", "PAN_2020", "PAN_2021", "rho"]
print(tabits_B.to_string(index=False))
pw.to_csv(Path(CFG["out_dir"]) / "conjunto_PW_vs_tabits.csv", index=False)
tabits_B.to_csv(Path(CFG["out_dir"]) / "tabits_B_canonico.csv", index=False)
print("\n-> tabits_B_canonico.csv tiene la tabla lista para reemplazar en el manuscrito.")


# %% ============================================================
# CELDA 4b — Modelo B2: EXPANSION nivel+pendiente + GES nivel+pendiente
# ===============================================================
# Hipotesis: tab:its usa cambio de pendiente TAMBIEN en 2002 (no solo nivel).
# La pandemia (dummies) ya calzo exacta -> estructura conjunta confirmada;
# esto prueba si la codificacion expansion=nivel+pendiente cierra GES y EXP.
#   t | exp_lvl(rampa 2000-02) | exp_slp(cambio pendiente desde 2002)
#     | ges_lvl(2007=0.5) | ges_slp(cambio pendiente desde 2007) | pan20 pan21
# EXPANSION = media 2003-2006 de exp_lvl + exp_slp*(yr-2002)
# GES       = media 2008-2014 de ges_lvl + ges_slp*(yr-2007)
def diseno_B2(anios):
    t = np.asarray(anios, float); X = {"const": np.ones_like(t), "t": t - t.min()}
    X["exp_lvl"] = np.clip((t - 2000) / 2.0, 0, 1)
    X["exp_slp"] = np.clip(t - 2002, 0, None)
    X["ges_lvl"] = np.where(t > 2007, 1.0, np.where(t == 2007, 0.5, 0.0))
    X["ges_slp"] = np.where(t > 2007, t - 2007, np.where(t == 2007, 0.5, 0.0))
    X["pan20"] = (t == 2020).astype(float); X["pan21"] = (t == 2021).astype(float)
    return pd.DataFrame(X, index=list(anios))

yrs_exp = np.arange(2003, 2007)
filas = []
for oc in ["Y1", "Y2"]:
    for ed in EDADES:
        s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"])
        X = diseno_B2(s.anio.values)
        g = GLSAR(s.z.values, X.values, rho=1).iterative_fit(maxiter=10)
        b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
        dr = rng.multivariate_normal(b, cov, size=CFG["ndraw"])
        exp = np.expm1(np.array([np.mean(bb[cols.index("exp_lvl")] +
              bb[cols.index("exp_slp")] * (yrs_exp - 2002)) for bb in dr])) * 100
        ges = np.expm1(np.array([np.mean(bb[cols.index("ges_lvl")] +
              bb[cols.index("ges_slp")] * (yrs - 2007)) for bb in dr])) * 100
        r_ar = s.z.values - X.values @ b
        rho = round(float(np.clip((r_ar[1:] @ r_ar[:-1]) / (r_ar[:-1] @ r_ar[:-1]), -0.99, 0.99)), 2)
        filas.append(dict(outcome=oc, edad=ed,
                          EXPANSION=pct_fmt(exp), EXP_target=TARGET.get(("EXPANSION", oc, ed), ""),
                          GES=pct_fmt(ges), GES_target=TARGET.get(("GES", oc, ed), ""),
                          PAN_2020=pct_fmt(np.expm1(dr[:, cols.index("pan20")]) * 100),
                          PAN_2021=pct_fmt(np.expm1(dr[:, cols.index("pan21")]) * 100), rho=rho))
b2 = pd.DataFrame(filas)
print("== MODELO B2 vs target (verificacion de reproduccion) ==")
print(b2[["outcome", "edad", "EXPANSION", "EXP_target", "GES", "GES_target"]].to_string(index=False))
print("\n== tab:its FINAL (opcion b) ==")
print("   GES = efecto causal | PANDEMIA = efecto | EXPANSION = contexto, modelada como")
print("   ajuste, NO identificada por si sola (colinealidad de tendencias) -> no se reporta como efecto.")
print(b2[["outcome", "edad", "GES", "PAN_2020", "PAN_2021", "rho"]].to_string(index=False))
b2.to_csv(Path(CFG["out_dir"]) / "tabits_B2.csv", index=False)


# %% ============================================================
# CELDA 5 — GES del modelo B2: estimando, TOST de equivalencia, rho
# ===============================================================
# Estimando GES = media sobre la ventana post de ges_lvl + ges_slp*(yr-2007),
# extraido del modelo conjunto B2 (expansion + GES nivel+pendiente + pandemia).
def ges_B2(s, ges_win=(2008, 2014), exp_slope=True):
    yy = np.arange(ges_win[0], ges_win[1] + 1)
    if exp_slope:
        X = diseno_B2(s.anio.values)
    else:  # expansion solo nivel (robustez a la codificacion de expansion)
        X = diseno(s.anio.values, ges_slope=True)
    g = GLSAR(s.z.values, X.values, rho=1).iterative_fit(maxiter=10)
    b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
    dr = rng.multivariate_normal(b, cov, size=CFG["ndraw"])
    il, isl = cols.index("ges_lvl"), cols.index("ges_slp")
    dlog = np.array([np.mean(bb[il] + bb[isl] * (yy - 2007)) for bb in dr])
    r_ar = s.z.values - X.values @ b
    rho = float(np.clip((r_ar[1:] @ r_ar[:-1]) / (r_ar[:-1] @ r_ar[:-1]), -0.99, 0.99))
    pct = np.expm1(dlog) * 100
    return dict(dlog=dlog, pct=float(np.median(pct)),
                ic=(float(np.percentile(pct, 2.5)), float(np.percentile(pct, 97.5))), rho=rho)

def tost(dlog, m):
    mu, sd = float(np.mean(dlog)), float(np.std(dlog, ddof=1))
    p = max(norm.cdf((mu - m) / sd), 1 - norm.cdf((mu + m) / sd))
    ic90 = np.percentile(dlog, [5, 95])
    return p, bool((ic90[0] > -m) and (ic90[1] < m)), (np.expm1(ic90[0]) * 100, np.expm1(ic90[1]) * 100)

filas = []
for oc in ["Y1", "Y2"]:
    for ed in EDADES:
        s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"])
        r = ges_B2(s)
        p, eq, ic90 = tost(r["dlog"], MARG)
        filas.append(dict(outcome=oc, edad=ed, GES_pct=round(r["pct"], 1),
                          IC95=f"({r['ic'][0]:.0f},{r['ic'][1]:.0f})",
                          IC90=f"({ic90[0]:.0f},{ic90[1]:.0f})",
                          p_TOST=round(p, 3), equiv_15=eq, rho=round(r["rho"], 2)))
t5 = pd.DataFrame(filas)
print("== GES B2: estimando + TOST equivalencia (+-15%) + rho ==")
print(t5.to_string(index=False))
t5.to_csv(Path(CFG["out_dir"]) / "tost_ges_B2.csv", index=False)


# %% ============================================================
# CELDA 6 — Sensibilidades del GES sobre el modelo B2
# ===============================================================
# principal     : B2 completo, ventana GES 2008-2014
# inicio_1995   : descarta anios < 1995
# post_2012     : ventana GES 2008-2012
# excluir_2007  : descarta 2007 (nudo de transicion)
# exp_solo_nivel: expansion como nivel (sin pendiente) -> robustez del GES a la codificacion
filas = []
for nom in ["principal", "inicio_1995", "post_2012", "excluir_2007", "exp_solo_nivel"]:
    for oc in ["Y1", "Y2"]:
        for ed in EDADES:
            s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"]).copy()
            win, exps = (2008, 2014), True
            if nom == "inicio_1995": s = s[s.anio >= 1995]
            elif nom == "post_2012": win = (2008, 2012)
            elif nom == "excluir_2007": s = s[s.anio != 2007]
            elif nom == "exp_solo_nivel": exps = False
            r = ges_B2(s, ges_win=win, exp_slope=exps)
            filas.append(dict(escenario=nom, outcome=oc, edad=ed,
                              GES_pct=round(r["pct"], 1), IC=f"({r['ic'][0]:.0f},{r['ic'][1]:.0f})"))
t6 = pd.DataFrame(filas)
print("== Sensibilidades del GES (modelo B2) ==")
print(t6.to_string(index=False))
t6.to_csv(Path(CFG["out_dir"]) / "sensibilidad_ges_B2.csv", index=False)


# %% ============================================================
# CELDA 7 — Control negativo (fluoruro+sellantes) y placebo 2004, bajo B2
# ===============================================================
# CONTROL NEGATIVO: actividad preventiva que la garantia de urgencia NO deberia
# afectar. Si tambien "cae" en 2007 como las series tratadas, el cambio es
# sistemico (secular/registro), no especifico de la garantia.
#   Serie = (fluor + sellantes) por 1.000 hab, 1990-2025, del mismo modelo B2.
#   componentes_por_tipo: formato largo y,tipo,fam,n  (fam in {fluor, sellantes})
#   poblacion por anio = Preventiva / tasa_Preventiva * 1000  (actividades_por_tipo)
comp = pd.read_csv(CFG["componentes_path"])
comp.columns = [c.strip().lstrip("\ufeff") for c in comp.columns]
ctrl = (comp[comp["fam"].isin(["fluor", "sellantes"])]
        .groupby("y")["n"].sum().rename("ctrl_n").reset_index())  # suma agrega el 2025 duplicado
act = pd.read_csv(CFG["actividades_path"])
act.columns = [c.strip().lstrip("\ufeff") for c in act.columns]
act["pob"] = act["Preventiva"] / act["tasa_Preventiva"] * 1000.0
act_pob = act[[CFG["col_anio"], "pob"]].rename(columns={CFG["col_anio"]: "y"})
ctrl = ctrl.merge(act_pob, on="y", how="left")
ctrl["tasa"] = ctrl["ctrl_n"] / ctrl["pob"] * 1000.0
ctrl["z"] = np.log(ctrl["tasa"])
ctrl = ctrl.rename(columns={"y": "anio"}).sort_values("anio").dropna(subset=["z"])
print("== Control negativo: tasa fluor+sellantes /1000 (muestra) ==")
print(ctrl[["anio", "ctrl_n", "pob", "tasa"]].head(3).to_string(index=False),
      "...", f"(n={len(ctrl)} anios, {int(ctrl.anio.min())}-{int(ctrl.anio.max())})")

rc = ges_B2(ctrl, ges_win=(2008, 2014), exp_slope=True)  # GES 2007 del control, mismo modelo
# tambien expansion (contexto) y pandemia del control, para la tabla de controles
Xc = diseno_B2(ctrl.anio.values); gc = GLSAR(ctrl.z.values, Xc.values, rho=1).iterative_fit(maxiter=10)
bc, covc, colc = np.asarray(gc.params), np.asarray(gc.cov_params()), list(Xc.columns)
drc = rng.multivariate_normal(bc, covc, size=CFG["ndraw"])
pan20c = np.expm1(drc[:, colc.index("pan20")]) * 100
print("\n== CONTROL NEGATIVO (fluor+sellantes) bajo B2 ==")
print(f"  GES 2007 (2008-2014): {rc['pct']:+.0f}% ({rc['ic'][0]:.0f},{rc['ic'][1]:.0f})   rho={rc['rho']:.2f}")
print(f"  Pandemia 2020       : {np.median(pan20c):+.0f}% ({np.percentile(pan20c,2.5):.0f},{np.percentile(pan20c,97.5):.0f})")
print("  -> si el GES del control es del mismo signo/magnitud que las series tratadas,")
print("     apoya 'meseta sistemica' en 2007, no efecto especifico de la garantia.")

# PLACEBO 2004: escalon falso en 2004 DENTRO del modelo B2 completo (1990-2025),
# junto a expansion + GES real 2007 + pandemia. Mide un salto en 2004 neto de todo
# lo demas; en la meseta post-expansion debe salir ~0 si el modelo no fabrica quiebres.
def diseno_placebo(anios):
    X = diseno_B2(anios)                      # const,t,exp_lvl,exp_slp,ges_lvl,ges_slp,pan20,pan21
    t = np.asarray(anios, float)
    X["plc04"] = (t >= 2004).astype(float)    # escalon falso 2004 (nivel)
    return X[["const", "t", "exp_lvl", "exp_slp", "plc04", "ges_lvl", "ges_slp", "pan20", "pan21"]]

filas = []
for oc in ["Y1", "Y2"]:
    for ed in EDADES:
        s = df[(df.outcome == oc) & (df.edad == ed)].sort_values("anio").dropna(subset=["z"])
        X = diseno_placebo(s.anio.values)
        g = GLSAR(s.z.values, X.values, rho=1).iterative_fit(maxiter=10)
        b, cov, cols = np.asarray(g.params), np.asarray(g.cov_params()), list(X.columns)
        dr = rng.multivariate_normal(b, cov, size=CFG["ndraw"])
        p = np.expm1(dr[:, cols.index("plc04")]) * 100   # salto 2004 (nivel), neto del resto
        filas.append(dict(outcome=oc, edad=ed,
                          placebo_2004=f"{np.median(p):+.0f}% ({np.percentile(p,2.5):.0f},{np.percentile(p,97.5):.0f})"))
plc = pd.DataFrame(filas)
print("\n== PLACEBO 2004 (escalon falso en B2 completo) -> se espera ~0 ==")
print(plc.to_string(index=False))

pd.DataFrame([dict(serie="control_fluor_sellantes", GES_2007=f"{rc['pct']:+.0f} ({rc['ic'][0]:.0f},{rc['ic'][1]:.0f})")]
             ).to_csv(Path(CFG["out_dir"]) / "control_placebo_B2.csv", index=False)
plc.to_csv(Path(CFG["out_dir"]) / "placebo_2004_B2.csv", index=False)
print("\nListo. CSV en:", CFG["out_dir"])
