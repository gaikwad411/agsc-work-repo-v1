"""Generates a simple AGSC pipeline architecture diagram for the Methods section."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(9.4, 4.4))
ax.set_xlim(0, 12.6)
ax.set_ylim(0, 5.6)
ax.axis("off")

BLUE = "#1F4E79"
LBLUE = "#DCE6F1"
GREEN = "#1baf7a"
LGREEN = "#DFF5EC"
ORANGE = "#eda100"
LORANGE = "#FCEBCB"
RED = "#8a2222"
GREY = "#666666"


def box(x, y, w, h, text, fc, ec, fontsize=9.5, textcolor="#111111", weight="normal"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                        linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
             fontsize=fontsize, color=textcolor, weight=weight, wrap=True)
    return (x, y, w, h)


def arrow(x0, y0, x1, y1, color=GREY, style="-|>", lw=1.3, connectionstyle=None):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                         color=color, linewidth=lw, connectionstyle=connectionstyle,
                         shrinkA=0, shrinkB=0)
    ax.add_patch(a)


# Single merged input box (avoids a confusing crossover diagram)
qbox = box(0.2, 2.35, 1.9, 1.1, "Queries\n$q_a$, $q_b$", "#FFFFFF", BLUE, weight="bold")

# Top row: embedding branch
ebox = box(2.7, 3.75, 2.35, 0.95, "Sentence\nEmbedding", LBLUE, BLUE)
cbox = box(5.55, 3.75, 2.35, 0.95, "cosine($e_a$, $e_b$)", LBLUE, BLUE)

# Bottom row: anchor branch
abox = box(2.7, 1.05, 2.35, 0.95, "Anchor Extraction\n(YAKE / KeyBERT)", LGREEN, GREEN)
obox = box(5.55, 1.05, 2.35, 0.95, "overlap($A_a$, $A_b$)\n(Jaccard / embed-sim)\npre-filter: overlap<τa → miss", LGREEN, GREEN, fontsize=8.0)

# Combine + decision (right side, centered vertically between the two rows)
combox = box(8.6, 2.35, 2.0, 1.05, "combine =\nα·overlap +\n(1−α)·cosine", LORANGE, ORANGE, fontsize=8.6)
dbox = box(10.9, 2.35, 1.5, 1.05, "combine\n≥ τh ?\nHIT / MISS", "#FFFFFF", RED, fontsize=8.6, weight="bold")

# Arrows
arrow(2.1, 3.3, 2.7, 4.2)     # queries -> embedding
arrow(2.1, 2.75, 2.7, 1.55)   # queries -> anchor extraction
arrow(5.05, 4.22, 5.55, 4.22)  # embedding -> cosine
arrow(5.05, 1.52, 5.55, 1.52)  # anchor -> overlap
arrow(7.9, 4.1, 8.6, 3.15, connectionstyle="arc3,rad=-0.2")   # cosine -> combine
arrow(7.9, 1.35, 8.6, 2.65, connectionstyle="arc3,rad=0.2")   # overlap -> combine
arrow(10.6, 2.87, 10.9, 2.87)  # combine -> decision

ax.set_title("AGSC two-stage decision pipeline", fontsize=12.5, weight="bold", color=BLUE, pad=10)

plt.tight_layout()
plt.savefig("agsc_pipeline_diagram.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved agsc_pipeline_diagram.png")
