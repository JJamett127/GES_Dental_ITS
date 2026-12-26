# -*- coding: utf-8 -*-
"""
fig_composition.py
==================
Figura 2 (composicion de la atencion odontologica APS, SSVSA 1990-2025) para BMC Public Health.
(a) Tasas por 1.000 hab.  (b) Composicion (%).  Preventiva / Recuperativa / Promocion.

Salida: fig_composition.png (600 dpi, ancho de pagina BMC) + fig_composition.svg (vectorial).
Especificaciones BMC: 600 dpi, ~170 mm ancho, sans-serif, texto >= 8 pt, etiquetas directas,
series distinguibles tambien en escala de grises (color + estilo de linea + marcador).

REQUISITOS: pip install pandas matplotlib
Edita DATA_PATH si tu CSV esta en otra ruta.
"""

from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- config
DATA_PATH = Path(str(_DATA / "actividades_por_tipo_1990_2025.csv"))
OUT_DIR   = (_ROOT / "figures"); OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME      = "fig_composition"

# Colores (Dark2, seguros para daltonismo) + estilo de linea + marcador por serie
STYLE = {
    "Preventive":   dict(color="#1B9E77", ls="-",  marker="o"),
    "Recuperative": dict(color="#D95F02", ls="--", marker="s"),
    "Promotion":    dict(color="#7570B3", ls=":",  marker="^"),
}
BANDS = [(2000, 2002, "Expansion"), (2020, 2021, "Pandemic")]   # bandas sombreadas
GES_YEAR = 2007                                                 # linea punteada GES

# ---------------------------------------------------------------- rcParams (BMC)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "svg.fonttype": "none",       # texto editable en el SVG
    "pdf.fonttype": 42,
})

# ---------------------------------------------------------------- datos
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
yr = df["anio"].to_numpy()
rate = {"Preventive": df["tasa_Preventiva"], "Recuperative": df["tasa_Recuperativa"],
        "Promotion": df["tasa_Promoción"]}
tot = df[["Preventiva", "Recuperativa", "Promoción"]].sum(axis=1)
share = {"Preventive": df["Preventiva"] / tot * 100,
         "Recuperative": df["Recuperativa"] / tot * 100,
         "Promotion": df["Promoción"] / tot * 100}

# ---------------------------------------------------------------- figura
fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.9, 3.3))

def draw(ax, data, ylabel, ymax):
    for name, st in STYLE.items():
        ax.plot(yr, data[name], color=st["color"], ls=st["ls"], marker=st["marker"],
                ms=4, mew=0, lw=1.6, clip_on=False)
        # etiqueta directa al final de la serie
        ax.annotate(name, xy=(yr[-1], float(data[name].iloc[-1])),
                    xytext=(5, 0), textcoords="offset points", va="center",
                    color=st["color"], fontsize=9, fontweight="bold")
    # bandas + linea GES
    for x0, x1, _ in BANDS:
        ax.axvspan(x0, x1, color="0.85", alpha=0.6, lw=0, zorder=0)
    ax.axvline(GES_YEAR, color="0.5", ls=":", lw=1.1, zorder=0)
    ax.set_xlim(1990, 2031)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.set_xticks([1990, 2000, 2010, 2020, 2030])
    ax.margins(x=0)

draw(axA, rate, "Rate per 1,000 population", 760)
draw(axB, share, "Composition (%)", 85)

# anotaciones de las interrupciones (verticales, solo panel a; evitan solaparse)
trans = axA.get_xaxis_transform()
for x0, x1, lab in BANDS:
    axA.text((x0 + x1) / 2, 0.985, lab, transform=trans, rotation=90,
             va="top", ha="center", fontsize=8, color="0.35")
axA.text(GES_YEAR, 0.985, "GES 2007", transform=trans, rotation=90,
         va="top", ha="center", fontsize=8, color="0.35")

# letras de panel
for ax, letter in [(axA, "a"), (axB, "b")]:
    ax.text(-0.17, 1.02, letter, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="bottom", ha="left")

fig.subplots_adjust(left=0.085, right=0.86, bottom=0.15, top=0.95, wspace=0.42)

for fmt in ("png", "svg"):
    out = OUT_DIR / f"{NAME}.{fmt}"
    fig.savefig(out, dpi=600, bbox_inches="tight")
    print(f"{fmt.upper()}:", out)

from PIL import Image
im = Image.open(OUT_DIR / f"{NAME}.png")
print(f"PNG: {im.size} px  ~ {im.size[0]/600*25.4:.1f} x {im.size[1]/600*25.4:.1f} mm")
