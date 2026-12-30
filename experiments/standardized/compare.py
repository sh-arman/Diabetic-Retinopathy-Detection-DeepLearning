"""Old (paper) models against models retrained on standardized photos, paired on the same IDRiD photos; plus checks."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from standardize import KEEP
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = {"ResNet50": "resnet50", "InceptionV3": "inceptionv3", "VGG16": "vgg16", "MobileNetV2": "mobilenetv2", "Custom CNN": "custom_cnn"}
old = pd.read_csv(HERE.parent / "external_validation/results_idrid/predictions.csv")
new = pd.read_csv(HERE / "models/results_idrid/predictions.csv")
assert (old["image_id"] == new["image_id"]).all()
y = (new["grade"] > 0).to_numpy()
c0 = json.loads((ROOT / "models/cutoffs.json").read_text())
c1 = {m: json.loads((HERE / f"models/{f}.json").read_text())["cutoff"] for m, f in FILES.items()}
mc = lambda a, b: (int((a & ~b).sum()), int((~a & b).sum()), binomtest(min((a & ~b).sum(), (~a & b).sum()), max((a ^ b).sum(), 1)).pvalue)
rng = np.random.default_rng(42)
B = [i for i in rng.integers(0, len(y), (2000, len(y))) if 0 < y[i].sum() < len(y)]
print("IDRiD, retrained minus paper")
for m in FILES:
    a, b = new[m].to_numpy(), old[m].to_numpy()
    d = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in B]
    lo, hi = np.percentile(d, [2.5, 97.5]) * 100
    x, z, p = mc((a >= c1[m]) == y, (b >= c0[m]) == y)
    print(f"  {m}: AUC {100 * (roc_auc_score(y, a) - roc_auc_score(y, b)):+.1f} [{lo:.1f} to {hi:.1f}]; right only when retrained {x}, only in paper {z}, McNemar P {p:.1e}")
print("custom CNN against retrained networks")
for name, t in (("APTOS test", pd.read_csv(HERE / "models/results_aptos/predictions.csv")), ("IDRiD", new)):
    yy = (t["grade"] > 0).to_numpy(); ok = {m: (t[m].to_numpy() >= c1[m]) == yy for m in FILES}
    for m in list(FILES)[:4]:
        print("  %s %s: %d vs %d, P %.1e" % ((name, m) + mc(ok[m], ok["Custom CNN"])))
    if name == "APTOS test":
        s = ((t["width"] == 2588) & (t["height"] == 1958)).to_numpy()
        q = {m: np.load(ROOT / f"models/{m}_test_probs.npy").ravel() for m in FILES}
        print(f"  APTOS test photos of 2588 x 1958 only: n={s.sum()}, DR {yy[s].sum()};", {m: (round(roc_auc_score(yy[s], q[m][s]), 3), round(roc_auc_score(yy[s], t[m][s]), 3)) for m in FILES}, "(paper, retrained AUC)")
out = cv2.dilate(cv2.resize(KEEP.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA), np.ones((3, 3))) == 0
print("pixels outside the kept region that are not flat grey:", {d: int((np.load(HERE / f"cache/{d}.npz")["X"][:, out] != 128).sum()) for d in ("aptos", "idrid")})
