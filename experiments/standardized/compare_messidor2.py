"""Messidor-2: paper models against retrained models on the same photos. Written before any score was seen.

Differences use 2,000 bootstrap resamples of patients, because the two eyes of a patient are not independent.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
FILES = {"ResNet50": "resnet50", "InceptionV3": "inceptionv3", "VGG16": "vgg16", "MobileNetV2": "mobilenetv2", "Custom CNN": "custom_cnn"}
old = pd.read_csv(HERE.parent / "external_validation/results_messidor2/predictions.csv")
new = pd.read_csv(HERE / "models/results_messidor2/predictions.csv")
assert (old["image_id"] == new["image_id"]).all()
y = (new["grade"] > 0).to_numpy()
c0 = json.loads((HERE.parents[1] / "models/cutoffs.json").read_text())
c1 = {m: json.loads((HERE / f"models/{f}.json").read_text())["cutoff"] for m, f in FILES.items()}
code, _ = pd.factorize(new["patient"])
eyes = [np.flatnonzero(code == i) for i in range(code.max() + 1)]
rng = np.random.default_rng(42)
B = [np.concatenate([eyes[j] for j in rng.integers(0, len(eyes), len(eyes))]) for _ in range(2000)]


def row(name, a, ca, b, cb):
    f = {"AUC": lambda i: roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]),
         "accuracy": lambda i: ((a[i] >= ca) == y[i]).mean() - ((b[i] >= cb) == y[i]).mean()}
    out = {"comparison": name}
    for k, g in f.items():
        lo, hi = np.percentile([g(i) for i in B], [2.5, 97.5]) * 100
        out[k] = f"{100 * g(np.arange(len(y))):+.1f} [{lo:.1f} to {hi:.1f}]"
    return out


rows = [row(f"{m}: retrained - paper", new[m].to_numpy(), c1[m], old[m].to_numpy(), c0[m]) for m in FILES]
rows += [row(f"{m} - Custom CNN, both retrained", new[m].to_numpy(), c1[m], new["Custom CNN"].to_numpy(), c1["Custom CNN"]) for m in list(FILES)[:4]]
r = pd.DataFrame(rows)
r.to_csv(HERE / "models/results_messidor2/comparison.csv", index=False)
print(f"{len(y)} photos, {len(eyes)} patients, {y.sum()} DR; always 'DR' F1 {2 * y.mean() / (1 + y.mean()):.3f}, always 'no DR' accuracy {1 - y.mean():.3f}")
print(r.to_string(index=False))
print("retrained, moderate or worse found (%):", {m: round(100 * (new[m][new["grade"] >= 2] >= c1[m]).mean(), 1) for m in FILES})
