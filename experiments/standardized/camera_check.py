"""APTOS: how well does the size of the original photo (a stand-in for the camera) predict DR? Train -> validation.

Also scores the paper's networks on the one common size that holds both classes in good numbers (2588 x 1958),
where size cannot help. The APTOS test set is not used.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
t = pd.read_csv(HERE / "cache/aptos.csv")
tr, va = t[t["split"] == "train"], t[t["split"] == "val"].reset_index(drop=True)
for name, d in (("train + validation", pd.concat([tr, va])),):
    g = d.groupby(["width", "height"])["label"].agg(photos="size", DR="mean").sort_values("photos", ascending=False)
    print(name); print((g.assign(DR=(g["DR"] * 100).round(1))).to_string())
rf = RandomForestClassifier(300, min_samples_leaf=5, random_state=42).fit(tr[["width", "height"]], tr["label"])
p = rf.predict_proba(va[["width", "height"]])[:, 1]
print(f"photo size alone -> DR, validation: accuracy {accuracy_score(va['label'], p >= .5):.3f}, AUC {roc_auc_score(va['label'], p):.3f}")
cut = json.loads((ROOT / "models/cutoffs.json").read_text())
one = ((va["width"] == 2588) & (va["height"] == 1958)).to_numpy()
y = va["label"].to_numpy()
order = pd.read_csv(ROOT / "splits/val.csv")["path"].map(lambda q: Path(q).stem)
assert (order.to_numpy() == va["image_id"].to_numpy()).all()
print(f"validation photos of 2588 x 1958: {one.sum()} ({y[one].sum()} DR)")
for m, c in cut.items():
    q = np.load(ROOT / f"models/{m}_val_probs.npy").ravel()
    f = lambda k: f"AUC {roc_auc_score(y[k], q[k]):.3f}, sensitivity {(q[k & (y == 1)] >= c).mean():.1%}, specificity {(q[k & (y == 0)] < c).mean():.1%}"
    print(f"  paper's {m}: all {f(np.ones(len(y), bool))} | this size {f(one)}")
