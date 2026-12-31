# -*- coding: utf-8 -*-
"""
fig_causal_design.py   [SUPERSEDED since v1.0.1]
====================
NOTE: The manuscript's Figure 1 (causal design DAG) is now drawn as native TikZ
in figures/fig_dag.tex (\input into the LaTeX source). This Graphviz script is
kept for provenance; it is no longer used to build the manuscript figure.

Genera la Figura 1 (DAG del diseno causal, estudio ITS/GES) para BMC Public Health.
Salida: fig_causal_design.png (600 dpi, 168 mm ancho) + fig_causal_design.svg (vectorial, Overleaf).

REQUISITOS
----------
1) Graphviz (binario 'dot') instalado y en el PATH:
     Windows:  winget install Graphviz.Graphviz     (luego REINICIA la terminal)
               (o instalador desde https://graphviz.org/download/  y agregar \\bin al PATH)
     Verifica:  dot -V
2) Python: no requiere paquetes extra (usa subprocess). Pillow es opcional (solo para
   imprimir el tamano final).

USO
---
Coloca este .py en cualquier carpeta y ejecuta.  Escribe el .dot, el .png y el .svg
en la MISMA carpeta del script.  Para editar la figura, cambia NODES / EDGES abajo.
"""

import subprocess, sys, shutil
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"

OUT_DIR   = (_ROOT / "figures"); OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME      = "fig_causal_design"
DPI       = 600
WIDTH_IN  = 6.6     # 168 mm ~ ancho de pagina BMC
HEIGHT_IN = 9.5     # cota maxima; dot ajusta

# ----------------------------------------------------------------------
# NODOS:  id -> (nombre, rol, fill, borde, grosor_borde)
# Colores por rol:
#   tratamiento=verde, confusor=ambar, co-intervencion=gris,
#   sesgo de informacion=lila, modificador=gris claro, desenlace=azul, control=rojo
# ----------------------------------------------------------------------
NODES = {
    "GES": ("GES emergency guarantee (2007)", "Treatment",               "#CDE8CF", "#2E7D32", 2.6),
    "AGE": ("Age group  (&lt;20 / &#8805;20)", "Effect modifier",        "#EDEDED", "#666666", 1.4),
    "SEC": ("Secular trend",                   "Confounder",              "#FBE4C2", "#C8891C", 2.2),
    "EXP": ("Primary-care expansion (2000&#8211;02)", "Co-intervention",  "#ECECEC", "#666666", 1.4),
    "MIN": ("Age-anchored GES guarantees",     "Co-intervention",         "#ECECEC", "#666666", 1.4),
    "PAN": ("COVID-19 pandemic",               "Co-intervention (shock)", "#ECECEC", "#666666", 1.4),
    "REG": ("Registry changes",                "Information bias",         "#E8E0EF", "#7A5BA6", 1.4),
    "Y1":  ("Y1 &#183; Urgency consultations", "Outcome",                 "#DDEBF7", "#1F6FB2", 1.4),
    "Y2":  ("Y2 &#183; Urgency treatments",    "Outcome",                 "#DDEBF7", "#1F6FB2", 1.4),
    "NC":  ("Fluoride + sealants",             "Negative-control outcome","#F6DCDC", "#B04A4A", 1.4),
    "PLC": ("False 2004 cut",                  "Temporal placebo",        "#F6DCDC", "#B04A4A", 1.4),
}

# Orden vertical de la columna izquierda (de arriba hacia abajo)
LEFT_ORDER = ["GES", "AGE", "SEC", "EXP", "MIN", "PAN", "REG"]

# ARISTAS:  (origen, destino, estilo)
#   "effect" = verde grueso | "conf" = guion | "meas" = punteado | "mod" = gris fino
EDGES = []
EDGES += [("GES", "Y1", "effect"), ("GES", "Y2", "effect")]
EDGES += [("AGE", "Y1", "mod"),    ("AGE", "Y2", "mod")]
for s in ["SEC", "EXP", "MIN", "PAN"]:
    EDGES += [(s, "Y1", "conf"), (s, "Y2", "conf")]
EDGES += [("REG", "Y1", "meas"), ("REG", "Y2", "meas")]
EDGES += [("SEC", "NC", "conf"), ("REG", "NC", "meas")]   # el control comparte caminos, NO la garantia

EDGE_STYLE = {
    "effect": 'penwidth=2.8, color="#2E7D32"',
    "conf":   'style=dashed',
    "meas":   'style=dotted',
    "mod":    'color="#8A8A8A"',
}


def html_label(name, role):
    return (f'<<B>{name}</B><BR/>'
            f'<FONT POINT-SIZE="10.5" COLOR="#6B6B6B"><I>{role}</I></FONT>>')


def build_dot():
    d = []
    d.append("digraph causal_design {")
    d.append("  rankdir=LR;")
    d.append(f'  graph [fontname="Helvetica", splines=spline, nodesep=0.40, ranksep=2.0, '
             f'bgcolor="white", dpi={DPI}, size="{WIDTH_IN},{HEIGHT_IN}"];')
    d.append('  node  [shape=box, style="rounded,filled", fontname="Helvetica", '
             'fontsize=13.5, margin="0.17,0.12", width=2.6];')
    d.append('  edge  [fontname="Helvetica", fontsize=11, color="#444444", penwidth=1.3];')
    d.append("")

    # Nodos de la columna izquierda
    for nid in LEFT_ORDER:
        name, role, fill, border, pen = NODES[nid]
        d.append(f'  {nid} [label={html_label(name, role)}, fillcolor="{fill}", '
                 f'color="{border}", penwidth={pen}];')
    d.append(f'  {{ rank=same; {"; ".join(LEFT_ORDER)}; }}')
    d.append(f'  {" -> ".join(LEFT_ORDER)} [style=invis];')
    d.append("")

    # Cluster desenlaces
    d.append("  subgraph cluster_out {")
    d.append('    label=<<FONT POINT-SIZE="12">Urgency care use</FONT>>; labelloc="t"; '
             'style="rounded,dashed"; color="#888888";')
    for nid in ["Y1", "Y2"]:
        name, role, fill, border, pen = NODES[nid]
        d.append(f'    {nid} [label={html_label(name, role)}, fillcolor="{fill}", '
                 f'color="{border}", penwidth={pen}];')
    d.append("    Y1 -> Y2 [style=invis];")
    d.append("  }")
    d.append("")

    # Cluster chequeos de identificacion
    d.append("  subgraph cluster_ctrl {")
    d.append('    label=<<FONT POINT-SIZE="12">Identification checks</FONT>>; labelloc="b"; '
             'style="rounded,dashed"; color="#B04A4A";')
    for nid in ["NC", "PLC"]:
        name, role, fill, border, pen = NODES[nid]
        d.append(f'    {nid} [label={html_label(name, role)}, fillcolor="{fill}", '
                 f'color="{border}", penwidth={pen}];')
    d.append("    NC -> PLC [style=invis];")
    d.append("  }")
    d.append("")

    # Aristas
    for src, dst, kind in EDGES:
        d.append(f'  {src} -> {dst} [{EDGE_STYLE[kind]}];')
    d.append("}")
    return "\n".join(d)


def main():
    dot_exe = shutil.which("dot")
    if not dot_exe:
        sys.exit("ERROR: no encuentro 'dot'. Instala Graphviz y reinicia la terminal "
                 "(Windows: winget install Graphviz.Graphviz).")
    dot_path = OUT_DIR / f"{NAME}.dot"
    dot_path.write_text(build_dot(), encoding="utf-8")
    print("DOT:", dot_path)

    for fmt in ("png", "svg"):
        out = OUT_DIR / f"{NAME}.{fmt}"
        subprocess.run([dot_exe, f"-T{fmt}", str(dot_path), "-o", str(out)], check=True)
        print(f"{fmt.upper()}:", out)

    try:
        from PIL import Image
        im = Image.open(OUT_DIR / f"{NAME}.png")
        print(f"PNG size: {im.size} px  ~ {im.size[0]/DPI*25.4:.1f} x {im.size[1]/DPI*25.4:.1f} mm")
    except Exception:
        pass


if __name__ == "__main__":
    main()
