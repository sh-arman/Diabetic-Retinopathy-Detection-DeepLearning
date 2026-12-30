"""How well does the outline of the photo alone predict DR? APTOS train -> validation; the test set is not used.

The retina is reduced to a filled convex shape, so vessels, lesions, colour and gaps in the edge inside it cannot matter.
Features: distance from the image border to the left and right side of that shape at nine heights.
Repeated at three edge thresholds, with shuffled labels as a control.
"""
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
ROWS = [4, 12, 30, 60, 112, 164, 194, 212, 220]


def shape(x, t=20):
    """Filled convex outline of the retina. Outside it the photo is flat grey, apart from specks, which are dropped."""
    m = (np.abs(x.astype(int) - 128).max(2) > t).astype(np.uint8)
    joined = cv2.morphologyEx(cv2.copyMakeBorder(m, 12, 12, 12, 12, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))[12:-12, 12:-12]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    out = np.zeros((224, 224), np.uint8)
    if n > 1:
        big = [i for i in range(1, n) if stats[i, 2] > 60 or stats[i, 3] > 60]      # long pieces of the edge
        pts = cv2.findNonZero((np.isin(lab, big) & (m > 0)).astype(np.uint8))
        if pts is not None:
            cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out


def features(s):
    out = []
    for r in ROWS:
        c = np.flatnonzero(s[r])
        out += [c[0], 223 - c[-1]] if len(c) else [112, 112]
    return out


def job(a):
    return features(shape(*a))


def outline_model(F, y):
    return RandomForestClassifier(500, min_samples_leaf=10, random_state=42, n_jobs=6).fit(F, y)


def main():
    D = {s: pd.read_csv(ROOT / f"splits/{s}.csv") for s in ("train", "val")}
    X = {s: [np.asarray(Image.open(ROOT / p).convert("RGB")) for p in d["path"]] for s, d in D.items()}
    y = {s: d["label"].to_numpy() for s, d in D.items()}
    with Pool(6) as pool:
        for t in (10, 20, 30):
            F = {s: np.array(pool.map(job, [(x, t) for x in X[s]], chunksize=32)) for s in X}
            p = outline_model(F["train"], y["train"]).predict_proba(F["val"])[:, 1]
            q = outline_model(F["train"], np.random.default_rng(0).permutation(y["train"])).predict_proba(F["val"])[:, 1]
            print(f"threshold {t}: accuracy {accuracy_score(y['val'], p >= .5):.3f}, AUC {roc_auc_score(y['val'], p):.3f}; "
                  f"shuffled labels AUC {roc_auc_score(y['val'], q):.3f}")
    for m, c in {"Custom CNN": .77, "VGG16": .44}.items():
        v = np.load(ROOT / f"models/{m}_val_probs.npy").ravel()
        print(m, "validation accuracy %.3f AUC %.3f" % (accuracy_score(y["val"], v >= c), roc_auc_score(y["val"], v)))


if __name__ == "__main__":
    main()
