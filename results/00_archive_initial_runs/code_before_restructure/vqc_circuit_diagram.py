"""Generate a report-ready diagram of the default QPN-FSTC VQC.

The layer order mirrors make_circuit() in qpn.py:
    data RY encoding -> trainable RY/RZ -> even-pair CNOTs -> odd-ring CNOTs

Run with the project's Python environment. It writes a vector PDF and an
editable SVG under paper/figures/.
"""

from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SVG_PATH = OUT_DIR / "vqc_circuit_diagram.svg"
PDF_PATH = OUT_DIR / "vqc_circuit_diagram.pdf"

# SVG drawing coordinates. The PDF keeps the same proportions at 0.72 points
# per SVG unit, giving a wide vector page suitable for a report figure.
WIDTH, HEIGHT = 1900, 900
SCALE = 0.62

NAVY = "#17324d"
BLUE = "#276678"
TEAL = "#2a7f80"
INK = "#25313b"
MUTED = "#5a6872"
WIRE = "#78909c"
PANEL = "#f6f9fb"
DATA_FILL = "#deefff"
DATA_EDGE = "#4b86b4"
TRAIN_FILL = "#e2f2e9"
TRAIN_EDGE = "#4e8d69"
ENT_FILL = "#fff3dc"
ENT_EDGE = "#c88c32"
LINE = "#d7e0e6"
WHITE = "#ffffff"


def hx(value):
    return HexColor(value)


pdf = canvas.Canvas(str(PDF_PATH), pagesize=(WIDTH * SCALE, HEIGHT * SCALE))
pdf.setTitle("QPN-FSTC Default VQC Circuit")
pdf.setAuthor("QPN-FSTC project")
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}px" height="{HEIGHT}px" viewBox="0 0 {WIDTH} {HEIGHT}">',
    '<rect width="100%" height="100%" fill="#ffffff"/>',
    '<style>text{font-family:Arial,Helvetica,sans-serif;dominant-baseline:alphabetic}</style>',
]


def rect(x, y, w, h, fill, stroke="none", sw=1, radius=0, dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>'
    )
    pdf.setFillColor(hx(fill))
    pdf.setStrokeColor(hx(stroke) if stroke != "none" else hx(fill))
    pdf.setLineWidth(sw * SCALE)
    if dash:
        pdf.setDash(*[float(v) * SCALE for v in dash.split(",")])
    else:
        pdf.setDash()
    if radius:
        pdf.roundRect(x*SCALE, (HEIGHT-y-h)*SCALE, w*SCALE, h*SCALE,
                      radius*SCALE, stroke=int(stroke != "none"), fill=1)
    else:
        pdf.rect(x*SCALE, (HEIGHT-y-h)*SCALE, w*SCALE, h*SCALE,
                 stroke=int(stroke != "none"), fill=1)
    pdf.setDash()


def line(x1, y1, x2, y2, color=WIRE, sw=2, dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-width="{sw}"{dash_attr}/>'
    )
    pdf.setStrokeColor(hx(color))
    pdf.setLineWidth(sw * SCALE)
    if dash:
        pdf.setDash(*[float(v) * SCALE for v in dash.split(",")])
    else:
        pdf.setDash()
    pdf.line(x1*SCALE, (HEIGHT-y1)*SCALE, x2*SCALE, (HEIGHT-y2)*SCALE)
    pdf.setDash()


def text(x, y, value, size=16, color=INK, weight="normal", anchor="start"):
    escaped = escape(value)
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{700 if weight == "bold" else 400}" text-anchor="{anchor}">{escaped}</text>'
    )
    font = "Helvetica-Bold" if weight == "bold" else "Helvetica"
    pdf.setFont(font, size * SCALE)
    pdf.setFillColor(hx(color))
    if anchor == "middle":
        pdf.drawCentredString(x*SCALE, (HEIGHT-y)*SCALE-size*SCALE*0.82, value)
    elif anchor == "end":
        pdf.drawRightString(x*SCALE, (HEIGHT-y)*SCALE-size*SCALE*0.82, value)
    else:
        pdf.drawString(x*SCALE, (HEIGHT-y)*SCALE-size*SCALE*0.82, value)


def circle(cx, cy, r, fill, stroke="none", sw=1):
    svg.append(
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>'
    )
    pdf.setFillColor(hx(fill))
    pdf.setStrokeColor(hx(stroke) if stroke != "none" else hx(fill))
    pdf.setLineWidth(sw*SCALE)
    pdf.circle(cx*SCALE, (HEIGHT-cy)*SCALE, r*SCALE,
               stroke=int(stroke != "none"), fill=1)


# Header
text(62, 67, "QPN-FSTC | Default variational quantum circuit", 31, NAVY, "bold")
text(64, 102, "The 8-qubit, 3-layer ansatz used by the main 8-feature configuration", 17, MUTED)
rect(1540, 44, 304, 72, "#eef4f7", LINE, 1.2, 14)
text(1692, 75, "8 QUBITS  |  3 LAYERS", 17, BLUE, "bold", "middle")
text(1692, 99, "96 gates  |  depth 15", 14, MUTED, "normal", "middle")

# Repeated layer panels. Wires are drawn after panels so they remain visible;
# gate boxes then mask wire segments in the standard circuit-diagram style.
row_top = 224
row_step = 47
rows = [row_top + i*row_step for i in range(8)]
layer_xs = [144, 642, 1140]
panel_y, panel_h, panel_w = 137, 492, 474
for idx, x in enumerate(layer_xs, start=1):
    rect(x, panel_y, panel_w, panel_h, PANEL, LINE, 1.4, 16)
    text(x+20, panel_y+31, f"LAYER {idx}", 15, BLUE, "bold")
    text(x+panel_w-18, panel_y+31, "same input angles", 12, MUTED, "normal", "end")

# Wires and qubit labels
for i, y in enumerate(rows):
    text(49, y+6, f"q{i}", 15, NAVY, "bold", "end")
    line(66, y, 1615, y, WIRE, 2)
text(42, 184, "input", 12, MUTED, "normal", "end")
text(42, 203, "|0>^8", 13, NAVY, "bold", "end")


def gate(x, y, w, label, fill, edge, size=11.5):
    h = 30
    rect(x, y-h/2, w, h, fill, edge, 1.6, 6)
    text(x+w/2, y+size*0.34, label, size, INK, "bold", "middle")


for layer, x in enumerate(layer_xs, start=1):
    # Each stage repeats on every wire. The parameter values are distinct per
    # layer and qubit even though the compact gate labels omit the indices.
    data_x, ry_x, rz_x, ent_x = x+19, x+99, x+190, x+286
    text(data_x+31, 181, "DATA RY", 11, DATA_EDGE, "bold", "middle")
    text(ry_x+34, 181, "TRAINABLE RY", 10, TRAIN_EDGE, "bold", "middle")
    text(rz_x+34, 181, "TRAINABLE RZ", 10, TRAIN_EDGE, "bold", "middle")
    text(ent_x+77, 181, "ENTANGLERS", 11, ENT_EDGE, "bold", "middle")
    for i, y in enumerate(rows):
        gate(data_x, y, 63, f"RY(a{i})", DATA_FILL, DATA_EDGE, 10.6)
        gate(ry_x, y, 70, "RY(theta)", TRAIN_FILL, TRAIN_EDGE, 10.4)
        gate(rz_x, y, 70, "RZ(phi)", TRAIN_FILL, TRAIN_EDGE, 10.4)

    # This is a compact block representation of the two CNOT matchings in
    # qpn.py: all even pairs first, then odd pairs, including the ring edge 7->0.
    rect(ent_x, rows[0]-17, 154, rows[-1]-rows[0]+34, ENT_FILL, ENT_EDGE, 1.7, 9)
    text(ent_x+77, rows[0]+1, "CNOT brick wall", 13, NAVY, "bold", "middle")
    line(ent_x+13, rows[0]+11, ent_x+141, rows[0]+11, "#e4c999", 1)
    text(ent_x+77, rows[0]+34, "EVEN PAIRS", 10.5, ENT_EDGE, "bold", "middle")
    text(ent_x+77, rows[0]+51, "0->1  2->3", 10.5, INK, "normal", "middle")
    text(ent_x+77, rows[0]+66, "4->5  6->7", 10.5, INK, "normal", "middle")
    line(ent_x+13, rows[0]+79, ent_x+141, rows[0]+79, "#e4c999", 1)
    text(ent_x+77, rows[0]+101, "ODD RING PAIRS", 10.5, ENT_EDGE, "bold", "middle")
    text(ent_x+77, rows[0]+118, "1->2  3->4", 10.5, INK, "normal", "middle")
    text(ent_x+77, rows[0]+133, "5->6  7->0", 10.5, INK, "normal", "middle")

# Output state
line(1615, rows[3], 1652, rows[3], TEAL, 2.2)
svg.append(f'<polygon points="1652,{rows[3]-6} 1663,{rows[3]} 1652,{rows[3]+6}" fill="{TEAL}"/>')
pdf.setFillColor(hx(TEAL))
path = pdf.beginPath()
path.moveTo(1652*SCALE, (HEIGHT-(rows[3]-6))*SCALE)
path.lineTo(1663*SCALE, (HEIGHT-rows[3])*SCALE)
path.lineTo(1652*SCALE, (HEIGHT-(rows[3]+6))*SCALE)
path.close()
pdf.drawPath(path, stroke=0, fill=1)
rect(1672, rows[3]-28, 176, 56, "#eef6f3", "#91baab", 1.2, 8)
text(1760, rows[3]-4, "state |psi>", 13, TEAL, "bold", "middle")
text(1760, rows[3]+16, "after layer 3", 11, MUTED, "normal", "middle")

# Bottom explanatory strip
rect(48, 650, 1804, 190, "#f7f9fb", LINE, 1.2, 15)
text(72, 684, "INPUT ANGLES", 12, BLUE, "bold")
text(72, 711, "z = W x,  W: 384 -> 8", 14, INK, "bold")
text(72, 735, "a_i = pi * tanh(z_i)", 14, INK)
text(72, 771, "The same a_i is re-uploaded in each of the 3 layers.", 12, MUTED)

line(666, 675, 666, 814, LINE, 1.3)
text(700, 684, "GATE COUNT PER LAYER", 12, BLUE, "bold")
text(700, 711, "8 data RY + 8 trainable RY + 8 trainable RZ", 13, INK)
text(700, 735, "4 even CNOTs, then 4 odd-ring CNOTs", 13, INK)
text(700, 771, "3 layers -> 96 gates total; circuit depth = 15", 13, NAVY, "bold")
text(700, 798, "theta and phi vary by layer and qubit.", 11.5, MUTED)

line(1198, 675, 1198, 814, LINE, 1.3)
text(1230, 684, "READOUT USED BY EACH VARIANT", 12, BLUE, "bold")
text(1230, 711, "Variant A: Pauli-Z expectations", 12.5, INK)
text(1230, 735, "Variants B / B-Liu: full state vector", 12.5, INK)
text(1230, 771, "Circuit output is shared; prototype/scoring differs.", 11.2, MUTED)

text(950, 873, "Based on make_circuit() in qpn.py; default entanglement and data re-uploading enabled.", 11.5, MUTED, "normal", "middle")

svg.append("</svg>")
SVG_PATH.write_text("\n".join(svg), encoding="utf-8")
pdf.showPage()
pdf.save()

print(f"SVG: {SVG_PATH}")
print(f"PDF: {PDF_PATH}")
