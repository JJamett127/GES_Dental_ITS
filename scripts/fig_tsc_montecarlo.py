# -*- coding: utf-8 -*-
"""
fig_tsc_montecarlo.py
=====================
Figure: Monte Carlo comparison of the causal Takagi-Sugeno (T-S) estimator
against a linear difference-in-differences model (manuscript Fig. tsc_mc).
(a) Average effect (ATE): absolute error vs the known true ATE (0.14).
(b) Age-conditional effect (CATE): RMSE of the estimated conditional effect.
In each panel a point below the dashed identity line is a replicate where T-S
was more accurate. Agua palette (T-S green, DiD vermillion).

Input : ../data/montecarlo_TSC_vs_DiD_pandemia.csv  (300 replicates)
Output: ../figures/fig_tsc_montecarlo.png + .svg (400 dpi, 7.2 in page width)
Requires: pandas numpy matplotlib
"""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
_OUT = _ROOT / "figures"; _OUT.mkdir(parents=True, exist_ok=True)
NAME = "fig_tsc_montecarlo"

df = pd.read_csv(_DATA / "montecarlo_TSC_vs_DiD_pandemia.csv")
true_ate = 0.14
ate_err_lin = (df.ATE_lineal - true_ate).abs()
ate_err_tsc = (df.ATE_TSC - true_ate).abs()
cate_lin, cate_tsc = df.RMSE_CATE_lineal, df.RMSE_CATE_TSC

win_ate = float((ate_err_tsc < ate_err_lin).mean()) * 100
win_cate = float((cate_tsc < cate_lin).mean()) * 100
red_mean = (1 - cate_tsc.mean() / cate_lin.mean()) * 100
red_med = (1 - cate_tsc.median() / cate_lin.median()) * 100
print(f"ATE  win TSC: {win_ate:.0f}%  (mean err lin {ate_err_lin.mean():.4f} vs TSC {ate_err_tsc.mean():.4f})")
print(f"CATE win TSC: {win_cate:.0f}%  mean RMSE lin {cate_lin.mean():.4f} vs TSC {cate_tsc.mean():.4f}")
print(f"CATE RMSE reduction: mean {red_mean:.0f}%, median {red_med:.0f}%")

# ---- publication styling (Agua palette; open frame; 3 sizes) ----
GREEN = "#007558"; VERM = "#D55E00"; GREY = "#6B6B6B"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))

def panel(ax, x, y, title, win):
    tsc_better = y < x
    ax.scatter(x[tsc_better], y[tsc_better], s=11, c=GREEN, alpha=0.55, lw=0,
               label=f"T--S more accurate ({win:.0f}%)")
    ax.scatter(x[~tsc_better], y[~tsc_better], s=11, c=VERM, alpha=0.55, lw=0,
               label=f"DiD more accurate ({100 - win:.0f}%)")
    lo = 0; hi = max(x.max(), y.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, c=GREY, zorder=0)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Linear difference-in-differences"); ax.set_ylabel("Causal Takagi--Sugeno")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.3, borderpad=0.2)

panel(axes[0], ate_err_lin, ate_err_tsc, "a   Average effect (ATE): comparable", win_ate)
panel(axes[1], cate_lin, cate_tsc, "b   Age-conditional effect (CATE)", win_cate)
axes[0].text(0.03, 0.97, "|estimate $-$ true ATE|", transform=axes[0].transAxes,
             va="top", ha="left", fontsize=8, color=GREY)
axes[1].text(0.03, 0.97, "RMSE of the\nconditional effect", transform=axes[1].transAxes,
             va="top", ha="left", fontsize=8, color=GREY)
for a in axes:
    a.tick_params(length=3)
fig.subplots_adjust(wspace=0.32, bottom=0.17, top=0.9, left=0.09, right=0.98)

for fmt in ("png", "svg"):
    fig.savefig(_OUT / f"{NAME}.{fmt}", dpi=400, bbox_inches="tight")
    print("saved", _OUT / f"{NAME}.{fmt}")
plt.close(fig)
