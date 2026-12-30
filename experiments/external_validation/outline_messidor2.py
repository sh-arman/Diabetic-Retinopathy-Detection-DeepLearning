"""Exploratory, after the Messidor-2 scores were seen: what does the APTOS outline-only model say about Messidor-2?"""
import external_test as e              # imports TensorFlow before pandas
from multiprocessing import Pool
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from outline_check import features, outline_model, shape


def copy_features(p):
    return features(shape(np.asarray(Image.open(e.ROOT / p).convert("RGB"))))


def photo_features(p):
    return features(shape(e.filtered(p)))


if __name__ == "__main__":
    tr = pd.read_csv(e.ROOT / "splits/train.csv")
    g = e.load_external(e.ROOT / "data/messidor2")
    with Pool(5) as pool:
        Ft, Fm = np.array(pool.map(copy_features, tr["path"], 32)), np.array(pool.map(photo_features, list(g["path"]), 8))
    p, y = outline_model(Ft, tr["label"].to_numpy()).predict_proba(Fm)[:, 1], (g["grade"] > 0).to_numpy()
    print(f"outline model calls {np.mean(p >= .5):.1%} of Messidor-2 eyes DR ({np.mean(p[~y] >= .5):.1%} of healthy, {np.mean(p[y] >= .5):.1%} of DR); AUC {roc_auc_score(y, p):.3f}")
