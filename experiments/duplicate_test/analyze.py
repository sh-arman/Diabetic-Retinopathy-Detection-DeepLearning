"""Compare the arms on identical photos. CIs resample duplicate groups, not photos, because twins are not independent."""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, f1_score
from common import HERE, RUNS, load_table

df = load_table()
parts = [pd.read_csv(f) for f in glob.glob(os.path.join(RUNS, "frozen_*.csv.gz"))]
for f in sorted(glob.glob(os.path.join(RUNS, "*_leaky.npz"))):
    g = f.replace("_leaky", "_clean")
    if os.path.exists(g):
        L, C = np.load(f), np.load(g)
        model, task, _, _ = os.path.basename(f).split("_")
        assert (L["test"] == C["test"]).all()
        parts.append(pd.DataFrame({"model": model + " fine-tuned", "task": task, "repeat": 0, "photo": L["test"],
                                   "leaked": L["leaked"], "leaky": L["pred"], "clean": C["pred"]}))
d = pd.concat(parts, ignore_index=True)
d["group"] = df["group"].to_numpy()[d["photo"]]
rng = np.random.default_rng(42)


def boot(diff, group, n=2000):
    g = pd.DataFrame({"d": diff, "g": group}).groupby("g")["d"].agg(["sum", "count"]).to_numpy()
    i = rng.integers(0, len(g), (n, len(g)))
    return np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1) * 100, [2.5, 97.5])


rows = []
for (task, model), s in d.groupby(["task", "model"]):
    y = df["label" if task == "binary" else "grade"].to_numpy()[s["photo"]]
    a, b = (s["leaky"].to_numpy() == y), (s["clean"].to_numpy() == y)
    lk = s["leaked"].to_numpy()
    for sub, m in (("all test photos", np.ones(len(s), bool)), ("leaked photos", lk), ("other photos", ~lk)):
        lo, hi = boot(a[m].astype(float) - b[m], s["group"].to_numpy()[m])
        r = {"task": task, "model": model, "photos": sub, "n": int(m.sum() / s["repeat"].nunique()),
             "acc_leaky": a[m].mean() * 100, "acc_clean": b[m].mean() * 100, "inflation": (a[m].mean() - b[m].mean()) * 100,
             "ci_low": lo, "ci_high": hi}
        if s["repeat"].nunique() == 1:
            x, z = int((a & ~b & m).sum()), int((~a & b & m).sum())
            r["only_leaky_right"], r["only_clean_right"] = x, z
            r["mcnemar_p"] = binomtest(min(x, z), x + z).pvalue if x + z else 1.0
        if task == "binary":
            r["f1_leaky"], r["f1_clean"] = (f1_score(y[m], s[c].to_numpy()[m]) * 100 for c in ("leaky", "clean"))
        else:
            r["qwk_leaky"], r["qwk_clean"] = (cohen_kappa_score(y[m], s[c].to_numpy()[m], weights="quadratic") for c in ("leaky", "clean"))
        rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "results.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(3).to_string(index=False))
