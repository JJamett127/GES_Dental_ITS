# -*- coding: utf-8 -*-
"""
fig_series_by_age.py
====================
Figura 3 (urgencia odontologica APS por grupo etario, SSVSA 1990-2025) para BMC Public Health.
(a) Y1 urgency consultations.  (b) Y2 urgency treatments.  Under 20 vs 20 and over.
Marcador relleno = registrado (observado); abierto = corregido o estimado.

Salida: fig_series_by_age.png (600 dpi, ancho pagina BMC) + .svg (vectorial).
REQUISITOS: pip install pandas matplotlib
"""
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- config
DATA_PATH = Path(str(_DATA / "serie_completa_por_edad_1990_2025.csv"))
OUT_DIR   = (_ROOT / "figures"); OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME      = "fig_series_by_age"

AGE = {   # etiqueta -> (columna de tasa, color, marcador)
    "Under 20":     dict(col="{Y}_0_19",  color="#2CA25F", marker="o"),
    "20 and over":  dict(col="{Y}_20mas", color="#756BB1", marker="s"),
}
BANDS = [(2000, 2002, "Expansion\n2000\u20132002"), (2020, 2021, "Pandemic")]
GES_YEAR = 2007

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

df = pd.read_csv(DATA_PATH); df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
yr = df["anio"].to_numpy()

fig, (axA, axB) = plt.subplots(2, 1, figsize=(6.9, 6.2), sharex=True)

def panel(ax, Y, title, ymax, annotate=False):
    estado = df[f"{Y}_estado"].to_numpy()
    recorded = (estado == "observado")            # relleno lleno vs abierto
    for name, st in AGE.items():
        v = df[st["col"].format(Y=Y)].to_numpy(dtype=float)
        ax.plot(yr, v, color=st["color"], lw=1.6, zorder=2, clip_on=False)   # linea continua
        # marcadores rellenos (registrado)
        ax.scatter(yr[recorded], v[recorded], s=42, marker=st["marker"],
                   facecolor=st["color"], edgecolor=st["color"], lw=1.1, zorder=3, clip_on=False)
        # marcadores abiertos (corregido/estimado)
        ax.scatter(yr[~recorded], v[~recorded], s=42, marker=st["marker"],
                   facecolor="white", edgecolor=st["color"], lw=1.1, zorder=3, clip_on=False)
    for x0, x1, _ in BANDS:
        c = "#E8DCC0" if x0 == 2000 else "0.85"
        ax.axvspan(x0, x1, color=c, alpha=0.7, lw=0, zorder=0)
    ax.axvline(GES_YEAR, color="0.45", ls=":", lw=1.1, zorder=1)
    ax.set_ylim(0, ymax); ax.set_ylabel("Per 1,000 in age group")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=6)
    ax.margins(x=0.01)
    if annotate:
        tr = ax.get_xaxis_transform()
        for x0, x1, lab in BANDS:
            ax.text((x0 + x1) / 2, 0.97, lab, transform=tr, va="top", ha="center",
                    fontsize=8.5, color="0.25")
        ax.text(GES_YEAR, 0.97, "GES", transform=tr, va="top", ha="center",
                fontsize=8.5, color="0.25")

panel(axA, "Y1", "Y1: urgency consultations", 420, annotate=True)
panel(axB, "Y2", "Y2: urgency treatments", 200)

axB.set_xlabel("Year")
axB.set_xticks([1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025])
axB.set_xlim(1989.5, 2025.8)

# letras de panel
for ax, L in [(axA, "a"), (axB, "b")]:
    ax.text(-0.11, 1.0, L, transform=ax.transAxes, fontsize=14, fontweight="bold",
            va="bottom", ha="left")

# leyenda (grupos de edad + relleno), en el panel b (zona libre superior-izq)
handles = [
    Line2D([], [], color=AGE["Under 20"]["color"], marker="o", lw=1.6, ms=7, label="Under 20"),
    Line2D([], [], color=AGE["20 and over"]["color"], marker="s", lw=1.6, ms=7, label="20 and over"),
    Line2D([], [], color="0.35", marker="o", lw=0, ms=7, label="Recorded"),
    Line2D([], [], color="0.35", marker="o", lw=0, ms=7, markerfacecolor="white", label="Corrected or estimated"),
]
axB.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
           handletextpad=0.5, labelspacing=0.35, borderaxespad=0.4)

fig.subplots_adjust(left=0.10, right=0.975, bottom=0.085, top=0.955, hspace=0.18)

for fmt in ("png", "svg"):
    out = OUT_DIR / f"{NAME}.{fmt}"
    fig.savefig(out, dpi=600, bbox_inches="tight"); print(f"{fmt.upper()}:", out)
from PIL import Image
im = Image.open(OUT_DIR / f"{NAME}.png")
print(f"PNG: {im.size} px  ~ {im.size[0]/600*25.4:.1f} x {im.size[1]/600*25.4:.1f} mm")
