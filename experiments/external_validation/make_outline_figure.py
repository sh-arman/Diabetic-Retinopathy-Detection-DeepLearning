"""Figure: the outline of the photograph differs between healthy and DR photos in APTOS 2019 (training + validation only).

a  Randomly drawn photos (fixed seed, not hand-picked) and, on the right, the share of all photos whose retina reaches each point.
b  Validation accuracy of the outline alone (outline_check.py) against the five networks at their locked cutoffs.
The locked APTOS test photos are not shown or used. Output: outline_figure.png (300 dpi).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from outline_check import features, outline_model, shape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "sans-serif"], "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6})


def main():
    from external_test import filtered, load_idrid
    D = {s: pd.read_csv(ROOT / f"splits/{s}.csv") for s in ("train", "val")}
    X = {s: np.stack([np.asarray(Image.open(ROOT / p).convert("RGB")) for p in d["path"]]) for s, d in D.items()}
    y = {s: d["label"].to_numpy() for s, d in D.items()}
    idrid = np.stack([filtered(p) for p in load_idrid(ROOT / "data/idrid")["path"]])
    allx, ally = np.concatenate([X["train"], X["val"]]), np.concatenate([y["train"], y["val"]])
    groups = [("APTOS\nno DR", allx[ally == 0]), ("APTOS\nDR", allx[ally == 1]), ("IDRiD\nall photos", idrid)]

    rf = outline_model([features(shape(x)) for x in X["train"]], y["train"])
    p = rf.predict([features(shape(x)) for x in X["val"]])
    acc = [("Outline only", (p == y["val"]).mean() * 100)]
    cut = json.loads((ROOT / "models/cutoffs.json").read_text())
    for m in ("Custom CNN", "MobileNetV2", "InceptionV3", "ResNet50", "VGG16"):
        q = np.load(ROOT / f"models/{m}_val_probs.npy").ravel()
        acc.append((m, ((q >= cut[m]) == y["val"]).mean() * 100))
    print([(k, round(v, 1)) for k, v in acc], [(g.replace("\n", " "), len(x)) for g, x in groups])

    fig = plt.figure(figsize=(6.85, 2.75))
    gs = fig.add_gridspec(3, 5, left=0.085, right=0.665, top=0.875, bottom=0.03, wspace=0.05, hspace=0.05)
    rng = np.random.default_rng(42)
    for r, (name, G) in enumerate(groups):
        for c, i in enumerate(rng.choice(len(G), 4, replace=False)):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(G[i]); ax.axis("off")
            if c == 0:
                ax.text(-0.07, 0.5, f"{name}\n(n={len(G):,})", transform=ax.transAxes, ha="right", va="center", fontsize=6.8)
            if r == 0 and c == 0:
                ax.set_title("Randomly drawn photographs", fontsize=7.5, loc="left", pad=3)
        ax = fig.add_subplot(gs[r, 4])
        im = ax.imshow(np.mean([shape(x) for x in G], 0) * 100, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(True); ax.spines[:].set_color("0.7")
        if r == 0:
            ax.set_title("All photographs", fontsize=7.5, pad=3)
    cax = fig.add_axes([0.675, 0.03, 0.009, 0.25])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 50, 100]); cb.outline.set_linewidth(0.4)
    cb.ax.set_yticklabels(["0%", "50%", "100%"], fontsize=6); cb.ax.tick_params(length=2, width=0.4)
    cb.ax.set_title("Photos with\nretina here", fontsize=6, loc="left", pad=6)

    ax = fig.add_axes([0.835, 0.40, 0.145, 0.475])
    pos = np.arange(len(acc))[::-1]
    for k, (yy, (name, v)) in enumerate(zip(pos, acc)):
        ax.plot(v, yy, "o" if k else "D", ms=5, color="#2a78d6" if k else "#eb6834", clip_on=False)
        ax.text(v + 0.7, yy, f"{v:.1f}", va="center", fontsize=6.8)
    ax.set_yticks(pos, [k for k, _ in acc]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(88, 100); ax.set_xticks([88, 92, 96, 100]); ax.set_ylim(-0.6, 5.6)
    ax.set_axisbelow(True); ax.grid(axis="x", lw=0.4, color="0.88"); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Validation accuracy (%)", fontsize=7)
    ax.set_title("Outline alone vs networks", fontsize=7.5, pad=3, x=0.15)
    for x, s in ((0.005, "a"), (0.725, "b")):
        fig.text(x, 0.94, s, fontsize=10, fontweight="bold")
    fig.savefig(HERE / "outline_figure.png", dpi=300)


if __name__ == "__main__":
    main()
