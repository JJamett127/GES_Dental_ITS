# -*- coding: utf-8 -*-
"""
fig_identification_forest.py
============================
Forest plot de identificacion (modelo B2): efecto GES 2008-2014 de las 4 series tratadas
+ control negativo (fluor+sellantes) + placebo temporal 2004, con IC 95% y banda de
equivalencia +-15%. Para BMC Public Health. Recalcula todo desde los datos.

Salida: fig_identification_forest.png (600 dpi) + .svg
REQUISITOS: pip install pandas numpy matplotlib statsmodels
"""
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from statsmodels.regression.linear_model import GLSAR

BASE = str(_DATA)
SERIE = Path(BASE) / "serie_completa_por_edad_1990_2025.csv"
COMPONENTES = Path(BASE) / "componentes_por_tipo_1990_2025.csv"
ACTIVIDADES = Path(BASE) / "actividades_por_tipo_1990_2025.csv"
OUT_DIR   = (_ROOT / "figures"); OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME = "fig_identification_forest"
NDRAW = 200000; MARGIN = 15.0  # % equivalencia (N alto -> IC convergidos, estables)
rng = np.random.default_rng(20261226)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

def design(an, ges_on=True, knot=2007):
    t = np.asarray(an, float); X = {"const": np.ones_like(t), "t": t - t.min()}
    X["exp_lvl"] = np.clip((t - 2000) / 2.0, 0, 1); X["exp_slp"] = np.clip(t - 2002, 0, None)
    gl = np.where(t > knot, 1.0, np.where(t == knot, 0.5, 0.0))
    gs = np.where(t > knot, t - knot, np.where(t == knot, 0.5, 0.0))
    X["ges_lvl"] = gl if ges_on else gl*0; X["ges_slp"] = gs if ges_on else gs*0
    X["pan20"] = (t == 2020).astype(float); X["pan21"] = (t == 2021).astype(float)
    return pd.DataFrame(X)

def ges_effect(an, z, win=(2008, 2014)):
    X = design(an); g = GLSAR(z, X.values, rho=1).iterative_fit(maxiter=10)
    b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
    B = rng.multivariate_normal(b, cov, NDRAW)
    yy = np.arange(win[0], win[1]+1)
    dlog = np.array([np.mean(bb[cols.index("ges_lvl")] + bb[cols.index("ges_slp")]*(yy-2007)) for bb in B])
    p = np.expm1(dlog)*100
    return np.median(p), np.percentile(p, 2.5), np.percentile(p, 97.5)

# --- series tratadas ---
df = pd.read_csv(SERIE); df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
rows = []
for col, lab in [("Y1_0_19", "Y1 consultations, <20"), ("Y1_20mas", "Y1 consultations, 20+"),
                 ("Y2_0_19", "Y2 treatments, <20"), ("Y2_20mas", "Y2 treatments, 20+")]:
    s = df[["anio", col]].dropna()
    m, lo, hi = ges_effect(s["anio"].to_numpy(), np.log(s[col].to_numpy()))
    rows.append((lab, m, lo, hi, "ges"))

# --- control negativo (fluor+sellantes) ---
comp = pd.read_csv(COMPONENTES); comp.columns = [c.strip().lstrip("\ufeff") for c in comp.columns]
ctrl = comp[comp["fam"].isin(["fluor", "sellantes"])].groupby("y")["n"].sum().rename("n").reset_index()
act = pd.read_csv(ACTIVIDADES); act.columns = [c.strip().lstrip("\ufeff") for c in act.columns]
act["pob"] = act["Preventiva"]/act["tasa_Preventiva"]*1000
ctrl = ctrl.merge(act[["anio", "pob"]].rename(columns={"anio": "y"}), on="y", how="left")
ctrl["tasa"] = ctrl["n"]/ctrl["pob"]*1000; ctrl = ctrl.dropna(subset=["tasa"])
m, lo, hi = ges_effect(ctrl["y"].to_numpy(), np.log(ctrl["tasa"].to_numpy()))
rows.append(("Negative control (fluoride + sealants)", m, lo, hi, "ctrl"))

# --- placebo 2004 (escalon falso en B2 completo, Y1<20) ---
s = df[["anio", "Y1_0_19"]].dropna(); an = s["anio"].to_numpy(); z = np.log(s["Y1_0_19"].to_numpy())
Xp = design(an); Xp["plc04"] = (an >= 2004).astype(float)
g = GLSAR(z, Xp.values, rho=1).iterative_fit(maxiter=10)
b = np.asarray(g.params); cov = np.asarray(g.cov_params())
B = rng.multivariate_normal(b, cov, NDRAW); p = np.expm1(B[:, list(Xp.columns).index("plc04")])*100
rows.append(("Temporal placebo (false 2004 cut)", np.median(p), np.percentile(p, 2.5), np.percentile(p, 97.5), "plc"))

# --- figura ---
labels = [r[0] for r in rows]
est = np.array([r[1] for r in rows]); lo = np.array([r[2] for r in rows]); hi = np.array([r[3] for r in rows])
kind = [r[4] for r in rows]
COL = {"ges": "#1F6FB2", "ctrl": "#B04A4A", "plc": "#6B6B6B"}
colors = [COL[k] for k in kind]
# posiciones y: grupo tratado arriba, chequeos abajo, con separacion
ypos = [6.2, 5.4, 4.6, 3.8, 2.4, 1.6][::-1]   # de abajo hacia arriba
est, lo, hi, labels, colors = est[::-1], lo[::-1], hi[::-1], labels[::-1], colors[::-1]

fig, ax = plt.subplots(figsize=(6.9, 3.6))
ax.axvspan(-MARGIN, MARGIN, color="0.90", zorder=0)                 # banda de equivalencia +-15%
ax.axvline(0, color="0.4", lw=1.0, zorder=1)
for y, e, l, h, c in zip(ypos, est, lo, hi, colors):
    ax.plot([l, h], [y, y], color=c, lw=2.0, zorder=3, solid_capstyle="round")
    ax.plot([l, l], [y-0.1, y+0.1], color=c, lw=1.4); ax.plot([h, h], [y-0.1, y+0.1], color=c, lw=1.4)
    ax.scatter([e], [y], s=55, color=c, zorder=4)
    ax.text(h+3, y, f"{e:+.0f}% ({l:.0f}, {h:.0f})", va="center", ha="left", fontsize=8.5, color=c)
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlabel("Change at 2007 vs counterfactual (%)")
ax.set_xlim(-80, 135); ax.set_ylim(1.0, 6.9)
ax.text(0, 6.75, "GES guarantee (2008\u20132014)", fontsize=9, fontweight="bold", color="0.2", ha="center")
ax.text(0, 3.05, "Identification checks", fontsize=9, fontweight="bold", color="0.2", ha="center")
ax.text(0, 6.45, "\u00b115% equivalence margin", fontsize=7.5, color="0.45", ha="center", va="top")
fig.subplots_adjust(left=0.37, right=0.97, bottom=0.14, top=0.97)

for fmt in ("png", "svg"):
    out = OUT_DIR / f"{NAME}.{fmt}"; fig.savefig(out, dpi=600, bbox_inches="tight"); print(f"{fmt.upper()}:", out)
from PIL import Image
im = Image.open(OUT_DIR / f"{NAME}.png"); print(f"PNG: {im.size} px ~ {im.size[0]/600*25.4:.1f} x {im.size[1]/600*25.4:.1f} mm")
