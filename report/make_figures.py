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
ax.set_xlim(-13.5, 102)
ax.set_ylim(0, 36)
ax.axis("off")
FS = 5.1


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
ax.text(-13.5, y0 + h / 2, "Question", ha="left", va="center", fontsize=6.2, fontweight="bold")
arrow(-3.2, y0 + h / 2, -0.4, y0 + h / 2)
for i in range(len(pos) - 1):
    arrow(pos[i][0] + pos[i][1] + 0.2, y0 + h / 2, pos[i + 1][0] - 0.2, y0 + h / 2)

# answer label
ax.text(101, y0 + h + 2.6, "cited answer + disclaimer", ha="right", va="center", fontsize=6.0,
        color=GREEN, fontweight="bold")
arrow(pos[-1][0] + pos[-1][1] / 2, y0 + h + 0.3, pos[-1][0] + pos[-1][1] / 2, y0 + h + 1.5, color=GREEN)

# offline indexing box above retrieval
rx, rw = pos[1]
box(rx - 15, 28.6, rw + 30, 6.6, "Offline: 40 WHO fact sheets $\\rightarrow$ 611 section-aware chunks\n$\\rightarrow$ bge embeddings $\\rightarrow$ FAISS index", GREY, fs=5.2)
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
plt.close(fig)


# ---------------------------------------------------------------- offline pipelines (indexing + SFT data)
def lane(ax, y, h, steps, color, fs=4.75):
    """Draw boxes left-to-right with arrows; steps = [(text, width)]. Returns box positions."""
    gap = (100 - sum(w for _, w in steps)) / (len(steps) - 1)
    x, pos = 0.0, []
    for text, w in steps:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                    fc="white", ec=color, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)
        pos.append((x, w))
        x += w + gap
    for i in range(len(pos) - 1):
        a = pos[i][0] + pos[i][1] + 0.3
        ax.annotate("", xy=(pos[i + 1][0] - 0.3, y + h / 2), xytext=(a, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, shrinkA=0, shrinkB=0))
    return pos


fig, ax = plt.subplots(figsize=(7.16, 1.95))
ax.set_xlim(-1, 101)
ax.set_ylim(0, 31)
ax.axis("off")
ax.text(0, 29.6, "(a) Phase 2: ingestion and indexing (offline)", fontsize=6.2, fontweight="bold", va="center")
lane(ax, 17.2, 10.0, [
    ("40 WHO fact-sheet\nHTML pages\n(sources.json)", 12.5),
    ("Parse + clean:\n<h2>/<h3> sections;\ndrop scripts, nav,\nref. markers, URLs", 15.5),
    ("Section-aware chunking:\n180 words, 40 overlap,\nnever across sections;\ntails < 12 words dropped", 18.5),
    ("611 chunks with\nmetadata: doc ID,\ntitle, section,\npage, URL", 13.5),
    ("bge-small-en-v1.5\n384-d, L2-normalised,\non \"title - section: text\"", 16.5),
    ("FAISS IndexFlatIP\n(exact cosine)\n+ BM25 index", 12.5),
], BLUE)
ax.text(0, 14.6, "(b) Phase 3: instruction data and QLoRA training", fontsize=6.2, fontweight="bold", va="center")
lane(ax, 1.0, 11.6, [
    ("Teacher\nQwen2.5-3B writes\na question from a\nsampled chunk", 13.5),
    ("Drop questions with\ncosine > 0.85 to any\nbenchmark question\n(no test leakage)", 14.0),
    ("Retrieve top-4 context;\nteacher answers; code\nattaches citations\n(sentence cos $\\geq$ 0.65)", 15.5),
    ("+ templated refusals\n+ insufficient-\nevidence (out-of-\nscope or wrong-\ndocument context)", 14.0),
    ("5 quality filters ($-$78)\n+ manual check of\nvalidation split\n(49 / 58 rows passed)", 14.0),
    ("QLoRA on\nQwen2.5-1.5B-\nInstruct: 521 ex.\n(472 train,\n49 validation)", 14.5),
], GREEN)
fig.savefig(os.path.join(FIG, "pipelines.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)


# ---------------------------------------------------------------- Phase 1 block diagram (single column)
fig, ax = plt.subplots(figsize=(3.5, 3.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 102)
ax.axis("off")
FS1 = 4.5
LIGHT_B, LIGHT_G, LIGHT_A = "#eaf2fc", "#e8f6f1", "#fbf1e4"


def b1(x, y, w, h, text, color, fill="white", fs=FS1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fill, ec=color, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.2)


def up(x, y1, y2, color=GREY):
    ax.annotate("", xy=(x, y2), xytext=(x, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7,
                                                                 shrinkA=0, shrinkB=0))


def title(xc, t1, t2, mask, color):
    ax.text(xc, 100, t1, ha="center", va="center", fontsize=5.0, fontweight="bold")
    ax.text(xc, 96.2, t2, ha="center", va="center", fontsize=4.4)
    ax.text(xc, 92.0, mask, ha="center", va="center", fontsize=4.1, color=color, style="italic")


def column(x, w, inp, emb, layer, n, top, out, color, fill):
    b1(x, 2, w, 9, inp, GREY)
    up(x + w / 2, 11.4, 15.6)
    b1(x, 16, w, 9, emb, GREY)
    up(x + w / 2, 25.4, 29.6)
    b1(x, 30, w, 34, layer, color, fill)
    ax.text(x + w - 0.8, 31.0, n, ha="right", va="bottom", fontsize=5.0, fontweight="bold", color=color)
    if top:
        up(x + w / 2, 64.4, 67.6)
        b1(x, 68, w, 9, top, GREY)
        up(x + w / 2, 77.4, 79.6)
        b1(x, 80, w, 7.5, out, GREY)


EMB = "token emb. $\\times\\sqrt{d}$\n+ sinusoidal PE"
# 1. encoder
title(13.5, "Encoder", "(BERT-style classifier)", "padding mask $(B,1,1,T)$", BLUE)
column(0, 27, "[CLS] $w_1 \\ldots w_T$\n(medical abstract)", EMB,
       "pre-LN encoder layer\n\nLN $\\rightarrow$ multi-head\nself-attention, + res.\n\n"
       "LN $\\rightarrow$ FFN ($4d$, GELU),\n+ residual\n", "$\\times 2$",
       "final LayerNorm,\n$h_{[CLS]}$ $\\rightarrow$ linear", "5 topic classes", BLUE, LIGHT_B)
# 2. decoder
title(45.5, "Decoder", "(GPT-style language model)", "causal $\\wedge$ padding $(B,1,T,T)$", GREEN)
column(32, 27, "[BOS] $w_1 \\ldots w_T$\n(clinical snippet)", EMB,
       "pre-LN decoder layer\n\nLN $\\rightarrow$ masked multi-\nhead self-attn., + res.\n\n"
       "LN $\\rightarrow$ FFN ($4d$, GELU),\n+ residual\n", "$\\times 3$",
       "final LayerNorm,\nLM head (tied emb.)", "next-token logits", GREEN, LIGHT_G)
# 3. encoder-decoder: encoder column (left) feeds memory into cross-attention (right)
ex, ew, dx, dw = 64, 14.5, 81.5, 18.5
title((ex + dx + dw) / 2, "Encoder-decoder", "(T5/BART-style summariser)", "target: causal $\\wedge$ padding", AMBER)
column(ex, ew, "source\nparagraph", "emb. + PE",
       "encoder\nlayer\n\nself-attn.\n+ FFN\n\nsource\npadding\nmask\n", "$\\times 3$", None, None, AMBER, LIGHT_A)
column(dx, dw, "[BOS] target\n(shifted right)", "emb. + PE",
       "decoder layer\n\nmasked\nself-attn.\n\ncross-attn.\n(Q: decoder,\nK, V: memory)\nFFN ($4d$)\n", "$\\times 3$",
       "final LN,\nLM head (tied)", "bullet tokens", AMBER, LIGHT_A)
ax.annotate("", xy=(dx - 0.3, 47), xytext=(ex + ew + 0.3, 47),
            arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.9, shrinkA=0, shrinkB=0))
ax.text(ex + ew / 2, 72.5, "encoder output\n= memory $(B,S,d)$\n$\\rightarrow$ cross-attention", ha="center", va="center",
        fontsize=3.9, color=AMBER)
fig.savefig(os.path.join(FIG, "phase1_blocks.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("figures written to", os.path.abspath(FIG))
