"""Why do the models flag healthy IDRiD eyes? Exploratory, written after seeing the IDRiD results.

A. Can the outline of the photo alone (no lesions) predict DR in APTOS? Fitted on train, scored on validation.
B. Among healthy APTOS validation eyes, are those with the IDRiD outline flagged more often?
C. Does filtering IDRiD at a smaller size (closer to a low-resolution camera) change the outcome?
The locked APTOS test set is not used. Add --no-scaling to skip part C (slow).
"""
import tensorflow as tf
import sys
import cv2, numpy as np, pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
import external_test as e
from outline_check import features, outline_model, shape


load = lambda s: (lambda d: (d, np.stack([np.asarray(Image.open(e.ROOT / p).convert("RGB")) for p in d["path"]])))(pd.read_csv(e.ROOT / f"splits/{s}.csv"))
(tr, Xt), (va, Xv) = load("train"), load("val")
g = e.load_idrid(e.ROOT / "data/idrid")
raw = [cv2.imread(str(p)) for p in g["path"]]
Xi = np.stack([e.filtered(p) for p in g["path"]])
Ft, Fv, Fi = (np.array([features(shape(x)) for x in X]) for X in (Xt, Xv, Xi))
yt, yv, yi = tr["label"].to_numpy(), va["label"].to_numpy(), (g["grade"] > 0).to_numpy()
rf = outline_model(Ft, yt)
p = rf.predict_proba(Fv)[:, 1]
print(f"A. outline only -> DR, APTOS validation: accuracy {accuracy_score(yv, p >= .5):.3f}, AUC {roc_auc_score(yv, p):.3f}")
print(f"   the same outline model calls {np.mean(rf.predict_proba(Fi[~yi])[:, 1] >= .5):.1%} of healthy IDRiD eyes DR; IDRiD AUC {roc_auc_score(yi, rf.predict_proba(Fi)[:, 1]):.3f}")
drlike = p >= .5
print(f"B. healthy APTOS validation eyes: {(drlike & (yv == 0)).sum()} with a DR-like outline, {(~drlike & (yv == 0)).sum()} without")
for m, c in e.CUTOFFS.items():
    q = np.load(e.ROOT / f"models/{m}_val_probs.npy").ravel()
    f = lambda k: f"{(q[k] >= c).mean():.1%}"
    print(f"   {m}: false alarms {f(drlike & (yv == 0))} vs {f(~drlike & (yv == 0))}; DR detected with DR-like outline {f(drlike & (yv == 1))} vs other {f(~drlike & (yv == 1))} (n={(~drlike & (yv == 1)).sum()})")
if "--no-scaling" in sys.argv:
    sys.exit()
print("C. IDRiD shrunk before filtering")
for w in (2144, 1072, 640):
    X = []
    for im in raw:
        s = cv2.resize(im, (w, round(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
        X.append(cv2.cvtColor(cv2.resize(e.old_filter(s), (224, 224)), cv2.COLOR_BGR2RGB))
    for m, q in e.predict(np.stack(X)).items():
        s = e.scores(yi, q, e.CUTOFFS[m]); print(f"   width {w} {m}: sensitivity {s['sensitivity']:.1%} specificity {s['specificity']:.1%} AUC {s['AUC']:.3f}")
