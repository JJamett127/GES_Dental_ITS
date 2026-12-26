# -*- coding: utf-8 -*-
"""
fig_its_counterfactual.py
=========================
Figura de resultados ITS (modelo B2): observado vs ajuste vs CONTRAFACTUAL sin la
garantia GES 2007, por outcome y grupo etario, SSVSA 1990-2025. Para BMC Public Health.

Contrafactual = prediccion del modelo poniendo a cero los terminos del GES (nivel y
pendiente), conservando tendencia + expansion + pandemia. La banda es el IC 95% Monte
Carlo del contrafactual. Si observado y contrafactual se superponen tras 2007 -> sin
efecto detectable del GES.

Salida: fig_its_counterfactual.png (600 dpi) + .svg
REQUISITOS: pip install pandas numpy matplotlib statsmodels
"""
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from statsmodels.regression.linear_model import GLSAR

DATA_PATH = Path(str(_DATA / "serie_completa_por_edad_1990_2025.csv"))
OUT_DIR   = (_ROOT / "figures"); OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME = "fig_its_counterfactual"
NDRAW = 200000   # alto para IC Monte Carlo convergidos (estables en cualquier semilla)
rng = np.random.default_rng(20261226)

PANELS = [  # (outcome, columna tasa, edad, titulo)
    ("Y1", "Y1_0_19",  "<20", "Y1 consultations, under 20"),
    ("Y1", "Y1_20mas", "20+", "Y1 consultations, 20 and over"),
    ("Y2", "Y2_0_19",  "<20", "Y2 treatments, under 20"),
    ("Y2", "Y2_20mas", "20+", "Y2 treatments, 20 and over"),
]

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "svg.fonttype": "none", "pdf.fonttype": 42,
})

df = pd.read_csv(DATA_PATH); df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
yr = df["anio"].to_numpy()

def design(anios, ges_on=True):
    t = np.asarray(anios, float); X = {"const": np.ones_like(t), "t": t - t.min()}
    X["exp_lvl"] = np.clip((t - 2000) / 2.0, 0, 1)
    X["exp_slp"] = np.clip(t - 2002, 0, None)
    gl = np.where(t > 2007, 1.0, np.where(t == 2007, 0.5, 0.0))
    gs = np.where(t > 2007, t - 2007, np.where(t == 2007, 0.5, 0.0))
    X["ges_lvl"] = gl if ges_on else gl * 0
    X["ges_slp"] = gs if ges_on else gs * 0
    X["pan20"] = (t == 2020).astype(float); X["pan21"] = (t == 2021).astype(float)
    return pd.DataFrame(X, index=list(anios))

C_OBS, C_FIT, C_CF = "#333333", "#1F6FB2", "#D95F02"   # observado / ajuste / contrafactual

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), sharex=True)
yrs_win = np.arange(2008, 2015)

for ax, (Y, col, ed, title) in zip(axes.ravel(), PANELS):
    s = df[["anio", col]].dropna().copy(); an = s["anio"].to_numpy(); z = np.log(s[col].to_numpy())
    X = design(an, ges_on=True); Xcf = design(an, ges_on=False)
    g = GLSAR(z, X.values, rho=1).iterative_fit(maxiter=10)
    b = np.asarray(g.params); cov = np.asarray(g.cov_params()); cols = list(X.columns)
    B = rng.multivariate_normal(b, cov, NDRAW)
    obs = np.exp(z)

    # Contrafactual (sin GES) ANCLADO al nivel observado pre-GES (2004-2006), proyectado 2007-2014.
    # Se evita mostrar el nivel global del modelo (mal identificado con AR alto); se muestra la
    # trayectoria relativa "lo que la tendencia+expansion predicen sin la garantia".
    pre = (an >= 2004) & (an <= 2006)
    anchor = float(np.mean(obs[pre]))
    cf_log = Xcf.values @ b
    cf_shown = anchor * np.exp(cf_log - np.mean(cf_log[pre]))
    cf_log_d = Xcf.values @ B.T                        # años x draws
    ref_d = cf_log_d[pre].mean(axis=0)
    cf_sh_d = anchor * np.exp(cf_log_d - ref_d)        # cada draw anclado al mismo nivel
    cf_lo = np.percentile(cf_sh_d, 2.5, axis=1); cf_hi = np.percentile(cf_sh_d, 97.5, axis=1)
    # efecto GES 2008-2014 (%)
    il, isl = cols.index("ges_lvl"), cols.index("ges_slp")
    dlog = np.array([np.mean(bb[il] + bb[isl] * (yrs_win - 2007)) for bb in B])
    pct = np.expm1(dlog) * 100; md, lo, hi = np.median(pct), np.percentile(pct, 2.5), np.percentile(pct, 97.5)

    cfwin = (an >= 2006) & (an <= 2014)               # dibuja el contrafactual solo aqui
    ax.axvspan(2000, 2002, color="#E8DCC0", alpha=0.7, lw=0, zorder=0)
    ax.axvspan(2020, 2021, color="0.85", alpha=0.7, lw=0, zorder=0)
    ax.axvline(2007, color="0.5", ls=":", lw=1.0, zorder=1)
    ax.fill_between(an[cfwin], cf_lo[cfwin], cf_hi[cfwin], color=C_CF, alpha=0.20, lw=0, zorder=2)
    ax.plot(an, obs, color=C_OBS, lw=1.0, alpha=0.5, zorder=3)          # linea observada tenue
    ax.plot(an[cfwin], cf_shown[cfwin], color=C_CF, ls="--", lw=2.2, zorder=4)
    ax.scatter(an, obs, s=16, color=C_OBS, zorder=5, clip_on=False)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=3)
    ymax = 1.18 * float(np.nanmax(obs))
    ax.set_ylim(0, ymax)
    ax.annotate(f"GES {md:+.0f}%\n({lo:.0f}, {hi:.0f})", xy=(0.035, 0.96), xycoords="axes fraction",
                ha="left", va="top", fontsize=8.5, color=C_CF,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_CF, lw=0.8, alpha=0.95))
    ax.margins(x=0.02)

for ax in axes[:, 0]:
    ax.set_ylabel("Rate per 1,000")
for ax in axes[1, :]:
    ax.set_xlabel("Year"); ax.set_xticks([1990, 2000, 2010, 2020])

# letras de panel
for ax, L in zip(axes.ravel(), "abcd"):
    ax.text(-0.14, 1.04, L, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

# leyenda unica (arriba)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
leg = [Line2D([], [], color=C_OBS, marker="o", lw=1.0, ms=5, label="Observed"),
       Line2D([], [], color=C_CF, ls="--", lw=2.0, label="Counterfactual, no GES (anchored 2004\u20132006)"),
       Patch(fc=C_CF, alpha=0.20, label="95% CI counterfactual")]
fig.legend(handles=leg, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.90, wspace=0.22, hspace=0.28)

for fmt in ("png", "svg"):
    out = OUT_DIR / f"{NAME}.{fmt}"; fig.savefig(out, dpi=600, bbox_inches="tight"); print(f"{fmt.upper()}:", out)
from PIL import Image
im = Image.open(OUT_DIR / f"{NAME}.png"); print(f"PNG: {im.size} px ~ {im.size[0]/600*25.4:.1f} x {im.size[1]/600*25.4:.1f} mm")
