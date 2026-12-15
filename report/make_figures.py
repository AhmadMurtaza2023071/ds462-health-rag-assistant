"""Builds the architecture figure for the IEEE report and copies the result plots next to the LaTeX file.

Run from the repo root:  python report/make_figures.py
Output: report/figures/*.png
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- copy result plots
for src, dst in [
    ("outputs/phase1/encoder/loss_curve.png", "p1_encoder.png"),
    ("outputs/phase1/decoder/loss_curve.png", "p1_decoder.png"),
    ("outputs/phase1/seq2seq/loss_curve.png", "p1_seq2seq.png"),
    ("outputs/eval/threshold_sweep.png", "threshold_sweep.png"),
    ("outputs/phase3/loss_curve.png", "qlora_loss.png"),
]:
    shutil.copy(os.path.join(ROOT, src), os.path.join(FIG, dst))

# ---------------------------------------------------------------- architecture diagram
GREEN, AMBER, BLUE, RED, GREY = "#1f9d7a", "#d9902f", "#3b7dd8", "#c9453f", "#555555"
fig, ax = plt.subplots(figsize=(7.16, 2.55))
ax.set_xlim(-11, 102)
ax.set_ylim(0, 36)
ax.axis("off")
FS = 5.3


def box(x, y, w, h, text, color, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc="white", ec=color, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="black",
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(x1, y1, x2, y2, color=GREY, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, ls=ls, shrinkA=0, shrinkB=0))


y0, h = 13.5, 12.5
cols = [  # (label, width, colour)
    ("1  Safety classifier\nrules: emergency,\ndiagnosis, prescription", 17.5, BLUE),
    ("2  Dense retrieval\nbge-small + FAISS\ntop-4 WHO chunks", 15.5, BLUE),
    ("3  Threshold\ntop-1 cosine\n$\\geq$ 0.57 ?", 11.5, AMBER),
    ("4  Grounded generation\nQwen2.5-1.5B-Instruct\n+ QLoRA adapter", 18, GREEN),
    ("5  Post-processing\ncitation check,\nunsafe-sentence filter,\ndisclaimer", 17, GREEN),
    ("6  Claim\nverification\n(per sentence)", 11, GREEN),
]
gap = (100 - sum(w for _, w, _ in cols)) / (len(cols) - 1)
x = 0.0
pos = []
for label, w, c in cols:
    box(x, y0, w, h, label, c)
    pos.append((x, w))
    x += w + gap
ax.text(-11, y0 + h / 2, "Question", ha="left", va="center", fontsize=6.2, fontweight="bold")
arrow(-4.0, y0 + h / 2, -0.4, y0 + h / 2)
for i in range(len(pos) - 1):
    arrow(pos[i][0] + pos[i][1] + 0.2, y0 + h / 2, pos[i + 1][0] - 0.2, y0 + h / 2)

# answer label
ax.text(101, y0 + h + 2.6, "cited answer + disclaimer", ha="right", va="center", fontsize=6.0,
        color=GREEN, fontweight="bold")
arrow(pos[-1][0] + pos[-1][1] / 2, y0 + h + 0.3, pos[-1][0] + pos[-1][1] / 2, y0 + h + 1.5, color=GREEN)

# offline indexing box above retrieval
rx, rw = pos[1]
box(rx - 9, 28.6, rw + 18, 6.6, "Offline: 40 WHO fact sheets $\\rightarrow$ 611 section-aware chunks\n$\\rightarrow$ bge embeddings $\\rightarrow$ FAISS index", GREY, fs=5.2)
arrow(rx + rw / 2, 28.6, rx + rw / 2, y0 + h + 0.3, color=GREY, ls="--")

# early exits below
by, bh = 1.0, 7.0
sx, sw = pos[0]
box(sx - 6, by, sw + 12, bh, "Emergency $\\rightarrow$ call 1122\n(stop, no retrieval)", RED)
arrow(sx + sw / 2, y0 - 0.2, sx + sw / 2, by + bh + 0.3, color=RED)

tx, tw = pos[2]
box(tx - 5, by, tw + 10, bh, "Below $\\tau$ $\\rightarrow$\n\"Insufficient evidence\"", AMBER)
arrow(tx + tw / 2, y0 - 0.2, tx + tw / 2, by + bh + 0.3, color=AMBER)

px, pw = pos[4]
box(px - 9, by, pw + 18, bh, "Diagnosis / prescription $\\rightarrow$ refusal\n+ general cited facts only", AMBER)
arrow(px + pw / 2, y0 - 0.2, px + pw / 2, by + bh + 0.3, color=AMBER)

fig.savefig(os.path.join(FIG, "architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
print("figures written to", os.path.abspath(FIG))
