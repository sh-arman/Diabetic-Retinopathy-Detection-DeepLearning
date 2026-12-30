"""Redraw Figures 1-5 of the final report at print size (two-column journal layout).

Run from the project root (the folder that holds diabetic.ipynb), after the notebook has run:

    python report_figures/make_report_figures.py

Inputs (all produced by diabetic.ipynb, except data/train.csv which ships with the dataset):
    data/train.csv                           - grade of every APTOS 2019 photo (Figure 1)
    models/validation_comparison.csv         - validation scores at cutoff 0.5 (Figure 3)
    models/cutoffs.json                      - locked decision cutoff per model (Figure 4)
    models/<model>_test_probs.npy            - predicted chance of DR on the test set (Figure 4)
    splits/test.csv                          - true labels of the test photos (Figure 4)
    ml_pipeline/figures/02_duplicate_conflicts.png - notebook figure with the duplicate photos (Figure 2)
    ml_pipeline/figures/13_gradcam_examples.png    - notebook figure with the Grad-CAM maps (Figure 5)

Outputs: report_figures/fig1.png ... fig5.png (300 dpi).
Figures 2 and 5 reuse the photo tiles of the notebook figures pixel for pixel; only the labels are redrawn larger.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

OUT = "report_figures/"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
# Use TeX Gyre Heros (a Helvetica clone) when it is installed; otherwise matplotlib's default sans font.
GYRE = "/usr/share/texmf/fonts/opentype/public/tex-gyre/"
family = "sans-serif"
if os.path.exists(GYRE + "texgyreheros-regular.otf"):
    for f in ["texgyreheros-regular.otf", "texgyreheros-bold.otf"]:
        font_manager.fontManager.addfont(GYRE + f)
    family = "TeX Gyre Heros"

plt.rcParams.update({
    "font.family": family, "font.size": 7.5, "axes.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False,      # clean axes: no top/right border
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
COL = 3.31    # width of one journal column in inches (84 mm)
FULL = 6.85   # width of both columns in inches (174 mm)

GRADES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
MODELS = ["Custom CNN", "MobileNetV2", "ResNet50", "InceptionV3", "VGG16"]


def find_tiles(path, min_len=60):
    """Locate the photo tiles in a notebook figure.

    The notebook figures put photos (grey/coloured squares) on a white background. A row or column
    of the figure belongs to a tile when most of its pixels are not white. Returns a 2-D list of
    tiles (rows x columns) as RGB arrays, cropped without any change to their pixels.
    """
    img = np.array(Image.open(path).convert("RGB"))
    not_white = img.min(axis=2) < 235

    def bands(mask):
        """Start/end of every run of True values that is at least min_len long."""
        out, start = [], None
        for i, v in enumerate(list(mask) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start >= min_len:
                    out.append((start, i))
                start = None
        return out

    rows = bands(not_white.mean(axis=1) > 0.35)                  # horizontal strips holding photos
    cols = bands(not_white[rows[0][0]:rows[0][1]].mean(axis=0) > 0.5)   # photo columns in the first strip
    return [[img[r0:r1, c0:c1] for (c0, c1) in cols] for (r0, r1) in rows]


def show_tile(ax, tile, title, color="black"):
    """Draw one photo tile with a small title and no axes."""
    ax.imshow(tile)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7.3, pad=2, color=color)


# ---------------------------------------------------------------- Figure 1: photographs per grade and per label
grades = pd.read_csv("data/train.csv")["diagnosis"]          # grade 0-4 of all 3,662 photos
gcount = grades.value_counts().reindex(range(5)).to_numpy()
bcount = [int(gcount[0]), int(gcount[1:].sum())]              # No DR vs DR (grades 1-4)
total = int(gcount.sum())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 2.0), gridspec_kw={"width_ratios": [2.6, 1.15]})
a1.bar(range(5), gcount, color="#4682B4", width=0.7)
a2.bar([0, 1], bcount, color=["#2E8B57", "#CD5C5C"], width=0.65)
for ax, counts in ((a1, gcount), (a2, bcount)):
    for i, v in enumerate(counts):                            # count and share above each bar
        ax.text(i, v + 40, f"{v:,}\n({v / total * 100:.1f}%)", ha="center", va="bottom",
                fontsize=6.5, linespacing=1.1)
    ax.set_ylim(0, 2350)
    ax.tick_params(axis="y", labelsize=6.5)
a1.set_xticks(range(5), ["No DR", "Mild", "Moderate", "Severe", "Prolifer-\native"], fontsize=6.5)
a2.set_xticks([0, 1], ["No DR", "DR"], fontsize=6.5)
a2.set_yticklabels([])
a1.set_ylabel("Photographs")
a1.set_title("Per grade", pad=4)
a2.set_title("Per binary label", pad=4)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT + "fig1.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: duplicate photos with two labels
# Tiles: 2 rows (copy 1 on top, copy 2 below) x 4 columns (one photograph each).
# Labels are read from the notebook figure's titles and typed here.
t2 = find_tiles("ml_pipeline/figures/02_duplicate_conflicts.png")
lab2 = [["Mild", "No DR", "No DR", "Mild"], ["No DR", "Mild", "Mild", "No DR"]]
fig, axes = plt.subplots(2, 4, figsize=(COL, 2.05))
for i in range(2):
    for j in range(4):
        show_tile(axes[i][j], t2[i][j], lab2[i][j], color="#B35A12" if lab2[i][j] == "Mild" else "#14213D")
for j in range(4):
    axes[0][j].text(0.5, 1.25, f"Photo {j + 1}", transform=axes[0][j].transAxes, ha="center",
                    fontsize=6.8, color="#5B6575")
fig.tight_layout(pad=0.2, h_pad=1.1, w_pad=0.3)
fig.savefig(OUT + "fig2.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: validation F1 and AUC-ROC at cutoff 0.5
val = pd.read_csv("models/validation_comparison.csv", index_col=0).sort_values("F1", ascending=False)
names = list(val.index)
cnn = set(MODELS)
# green = best F1, blue = convolutional networks, grey = baselines
colors = ["#2E8B57" if n == names[0] else ("#4682B4" if n in cnn else "#C8C8C8") for n in names]
y = np.arange(len(names))[::-1]                               # best model at the top

fig, axes = plt.subplots(1, 2, figsize=(COL, 2.05), sharey=True)
for ax, col, title in zip(axes, ["F1", "AUC-ROC"], ["F1-score (%)", "AUC-ROC (%)"]):
    vals = val[col].to_numpy() * 100
    ax.barh(y, vals, color=colors, height=0.72)
    for yy, v in zip(y, vals):
        ax.text(v + 1.5, yy, f"{v:.1f}", va="center", fontsize=6.2)
    ax.set_xlim(0, 122); ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=6.3)
    ax.set_title(title, pad=3, fontsize=7.5)
axes[0].set_yticks(y, names, fontsize=6.6)
axes[1].tick_params(axis="y", length=0)
fig.tight_layout(pad=0.3, w_pad=0.4)
fig.savefig(OUT + "fig3.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 4: test confusion matrices at locked cutoffs
y_test = pd.read_csv("splits/test.csv")["label"].to_numpy()
with open("models/cutoffs.json") as f:
    cutoffs = json.load(f)
test_f1 = pd.read_csv("models/test_results.csv", index_col=0)["F1"]

fig, axes = plt.subplots(1, 5, figsize=(FULL, 1.62))
for k, (ax, name) in enumerate(zip(axes, MODELS)):
    pred = (np.load(f"models/{name}_test_probs.npy") >= cutoffs[name]).astype(int)
    # rows = true class (No DR, DR), columns = predicted class
    m = np.array([[np.sum((y_test == t) & (pred == p)) for p in (0, 1)] for t in (0, 1)])
    pct = m / m.sum(axis=1, keepdims=True) * 100              # % of each true class
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center", fontsize=7,
                    color="white" if pct[i, j] > 55 else "#14213D", linespacing=1.15)
    ax.set_xticks([0, 1], ["No DR", "DR"], fontsize=6.8)
    ax.set_yticks([0, 1], ["No DR", "DR"] if k == 0 else ["", ""], fontsize=6.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    label = name + (" (final)" if name == "VGG16" else "")
    ax.set_title(f"{label}\nF1 = {test_f1[name] * 100:.1f}%", fontsize=7.3, pad=3, linespacing=1.15)
    ax.set_xlabel("Predicted", fontsize=6.8, labelpad=2)
    if k == 0:
        ax.set_ylabel("True", fontsize=6.8, labelpad=2)
fig.tight_layout(pad=0.3, w_pad=0.9)
fig.savefig(OUT + "fig4.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 5: Grad-CAM heatmaps of the final VGG16 model
# Rows: most confident missed DR, most confident false alarms, correctly caught DR (validation photos).
# Labels are read from the notebook figure's titles and typed here.
t5 = find_tiles("ml_pipeline/figures/13_gradcam_examples.png")
lab5 = [["Mild, P(DR) = 0%", "Mild, P(DR) = 1%", "Moderate, P(DR) = 2%", "Moderate, P(DR) = 9%"],
        ["No DR, P(DR) = 99%", "No DR, P(DR) = 98%", "No DR, P(DR) = 78%", "No DR, P(DR) = 66%"],
        ["Proliferative, P(DR) = 100%", "Moderate, P(DR) = 100%", "Proliferative, P(DR) = 100%",
         "Severe, P(DR) = 100%"]]
rowlab = ["Missed DR", "False alarm", "Correct DR"]
fig, axes = plt.subplots(3, 4, figsize=(FULL * 0.86, 4.55))
for i in range(3):
    for j in range(4):
        show_tile(axes[i][j], t5[i][j], lab5[i][j])
    axes[i][0].set_ylabel(rowlab[i], fontsize=8, fontweight="bold", labelpad=4)
fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.3)
fig.savefig(OUT + "fig5.png"); plt.close(fig)

print("Saved fig1.png ... fig5.png in", OUT)
