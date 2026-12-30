"""Shared data and split code for the duplicate-leakage experiment.

Design (paired, so both arms are scored on exactly the same photos):
  * 5-fold split of all 3,662 photos that ignores duplicates, as a careless study would do.
  * Validation photos have no duplicate anywhere and are identical in both arms.
  * LEAKY arm: training photos may have an identical-hash twin in the test fold.
  * CLEAN arm: those twins are removed.
  * The leaky arm drops the same number of duplicate-free photos (same grades), so both arms
    train on the same number of photos and only the leakage differs.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.environ.get("DR_CACHE", os.path.join(HERE, "cache"))
RUNS = os.path.join(HERE, "runs")
GRADES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
N_FOLDS = 5


def load_table():
    """All 3,662 photos with grade, binary label and duplicate group (64-bit perceptual hash)."""
    return pd.read_csv(os.path.join(HERE, "photo_table.csv"))


def make_fold(df, fold, repeat=0):
    """Return row indices: test, val, train_leaky, train_clean, and a mask of leaked test photos."""
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=42 + repeat)
    rest, test = list(skf.split(df, df["grade"]))[fold]
    single = (~df["is_dup"]).to_numpy()
    rng = np.random.default_rng(1000 * repeat + fold)
    grade = df["grade"].to_numpy()
    group = df["group"].to_numpy()

    rest_single = rest[single[rest]]
    _, val = train_test_split(rest_single, test_size=len(rest) * 15 // 85 / len(rest_single),
                              stratify=grade[rest_single], random_state=repeat * 10 + fold)
    pool = np.setdiff1d(rest, val)
    twin = np.isin(group[pool], group[test])          # training photos with a copy in the test fold
    train_clean = pool[~twin]
    drop = []
    for g, n in zip(*np.unique(grade[pool[twin]], return_counts=True)):
        drop.extend(rng.choice(pool[single[pool] & (grade[pool] == g)], n, replace=False))
    train_leaky = np.setdiff1d(pool, drop)
    leaked = np.isin(group[test], group[pool[twin]])

    assert len(train_leaky) == len(train_clean)
    assert not np.isin(group[train_clean], group[test]).any()
    assert not np.isin(group[val], np.concatenate([group[test], group[pool]])).any()
    assert not set(test) & (set(train_leaky) | set(train_clean) | set(val))
    assert np.isin(group[test[leaked]], group[train_leaky]).all()
    return test, val, train_leaky, train_clean, leaked
