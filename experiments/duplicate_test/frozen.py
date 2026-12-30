"""Frozen ImageNet features: logistic regression and nearest neighbour, both arms, 5 folds x repeats."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import CACHE, RUNS, N_FOLDS, load_table, make_fold
warnings.filterwarnings("ignore")
name, repeats = sys.argv[1], int(sys.argv[2])
F = np.load(os.path.join(CACHE, f"feat_{name}.npy"))
df = load_table()
MODELS = {"LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.01, class_weight="balanced")),
          "1-NN": lambda: KNeighborsClassifier(1)}
rows = []
for r in range(repeats):
    for k in range(N_FOLDS):
        test, val, leaky, clean, leaked = make_fold(df, k, r)
        for task, col in (("binary", "label"), ("grade5", "grade")):
            y = df[col].to_numpy()
            for m, make in MODELS.items():
                p = {arm: make().fit(F[i], y[i]).predict(F[test]) for arm, i in (("leaky", leaky), ("clean", clean))}
                for j, t in enumerate(test):
                    rows.append((f"{name}+{m}", task, r, t, leaked[j], p["leaky"][j], p["clean"][j]))
import pandas as pd
pd.DataFrame(rows, columns=["model", "task", "repeat", "photo", "leaked", "leaky", "clean"]).to_csv(
    os.path.join(RUNS, f"frozen_{name}.csv.gz"), index=False)
print("done", name, repeats, "repeats")
