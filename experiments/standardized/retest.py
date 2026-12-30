"""Score the retrained models with their locked cutoffs, and check that the outline shortcut is gone.

    python3.13 retest.py aptos      # held-out APTOS test photos (second use of this test set: say so in the paper)
    python3.13 retest.py idrid      # external, but it influenced the redesign
    python3.13 retest.py messidor2  # external and untouched: run once, last
"""
import argparse
import tensorflow as tf                    # must be imported before pandas on macOS
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "external_validation"))
from external_test import MODELS, bootstrap, scores


def shortcut_checks(t, X):
    """APTOS train -> validation: how well do things other than the retina's content predict DR?"""
    tr, va = (t["split"] == "train").to_numpy(), (t["split"] == "val").to_numpy()
    y = t["label"].to_numpy()
    flat = (X == 128).all(3).reshape(len(X), -1)[:, ::7]
    for name, F in {"outline of standardized photo": flat[:, flat.std(0) > 0.2] if (flat.std(0) > 0.2).any() else np.zeros((len(X), 1)),
                    "original photo size": t[["height", "width"]].to_numpy(), "covered share": t[["cover"]].to_numpy()}.items():
        rf = RandomForestClassifier(300, min_samples_leaf=10, random_state=42, n_jobs=6).fit(F[tr], y[tr])
        print(f"  {name}: validation AUC {roc_auc_score(y[va], rf.predict_proba(F[va])[:, 1]):.3f} ({F.shape[1]} features)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["aptos", "idrid", "messidor2"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--models", default="models")
    a = ap.parse_args()
    t, X = pd.read_csv(HERE / a.cache / f"{a.dataset}.csv"), np.load(HERE / a.cache / f"{a.dataset}.npz")["X"]
    assert len(t) == len(X)
    if a.dataset == "aptos":
        print("Shortcut checks (0.5 = no information)")
        shortcut_checks(t, X)
        keep = (t["split"] == "test").to_numpy()
        t, X = t[keep].reset_index(drop=True), X[keep]
    todo = [n for n, (f, _) in MODELS.items() if not (HERE / a.models / f"{f}.json").exists()]
    if todo:
        sys.exit(f"Not trained yet: {todo}. Every model must be final before any test photo is scored.")
    y, patient = (t["grade"] > 0).to_numpy(), t["patient"] if "patient" in t else t["image_id"]
    rows, recall = [], {}
    for name, (f, prep) in MODELS.items():
        cut = json.loads((HERE / a.models / f"{f}.json").read_text())["cutoff"]
        model = tf.keras.models.load_model(HERE / a.models / f"{f}.keras")
        p = np.concatenate([model(prep(X[i:i + 32].astype("float32")), training=False).numpy().ravel() for i in range(0, len(X), 32)])
        t[name] = p
        s, ci = scores(y, p, cut), bootstrap(y, p, cut, patient)
        rows.append({"model": name, "cutoff": cut, "n": len(y), **{
            k: f"{v * 100:.1f} [{ci[k].iloc[0] * 100:.1f}-{ci[k].iloc[1] * 100:.1f}]" for k, v in s.items()}})
        recall[name] = [((p >= cut)[t["grade"] == k].mean() * 100).round(1) for k in range(5)]
    out = HERE / a.models / f"results_{a.dataset}"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    pd.DataFrame(recall, index=[f"grade {k}" for k in range(5)]).to_csv(out / "flagged_by_grade.csv")
    t.to_csv(out / "predictions.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(recall).to_string())


if __name__ == "__main__":
    main()
