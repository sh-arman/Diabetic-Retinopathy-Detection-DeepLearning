"""Retrain the paper's five networks on standardized photos: same splits, recipe and seed as diabetic.ipynb.

    python3.13 train.py [MobileNetV2 ResNet50 ...] [--threads 4]

Uses training and validation photos only. The cutoff follows the paper's rule and is saved with the model.
Finished models are skipped. The paper's own models in models/ are never touched.
"""
import argparse
import tensorflow as tf                    # must be imported before pandas on macOS
ap = argparse.ArgumentParser()
NAMES = ["MobileNetV2", "ResNet50", "InceptionV3", "VGG16", "Custom CNN"]
ap.add_argument("models", nargs="*", default=NAMES)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="models")
ap.add_argument("--quick", action="store_true", help="one epoch per stage, only to test the script")
a = ap.parse_args()
if set(a.models) - set(NAMES):
    ap.error(f"models must be among {NAMES}")
if a.threads:
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "external_validation"))
from external_test import MODELS

L, SEED = tf.keras.layers, 42
CACHE, OUT = HERE / a.cache, HERE / a.out
OUT.mkdir(parents=True, exist_ok=True)
X = np.load(CACHE / "aptos.npz")["X"]
t = pd.read_csv(CACHE / "aptos.csv")
assert len(X) == len(t)
part = {s: np.flatnonzero(t["split"] == s) for s in ("train", "val")}
y = t["label"].to_numpy()
w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[part["train"]])
CW = {0: float(w[0]), 1: float(w[1])}
CUSTOM, HEAD, FINE = (1, 1, 1) if a.quick else (25, 5, 10)


def dataset(idx, prep, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((idx, y[idx].astype("float32")))
    if shuffle:
        ds = ds.shuffle(len(idx), seed=SEED)

    def read(i, label):
        x = tf.numpy_function(lambda k: X[k], [i], tf.uint8)
        x.set_shape((None, 224, 224, 3))
        return prep(tf.cast(x, tf.float32)), label
    return ds.batch(32).map(read).prefetch(1)


def augment():
    return tf.keras.Sequential([L.RandomFlip("horizontal", seed=SEED), L.RandomRotation(0.1, seed=SEED),
                                L.RandomZoom(0.1, seed=SEED)], name="augmentation")


def build(name):
    inp = tf.keras.Input((224, 224, 3))
    x = augment()(inp)
    if name == "Custom CNN":
        for f in (32, 64, 128, 256):
            x = L.MaxPooling2D()(L.Conv2D(f, 3, padding="same", activation="relu")(x))
        base, drop = None, 0.5
    else:
        base = getattr(tf.keras.applications, name)(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
        base.trainable = False
        x, drop = base(x, training=False), 0.3
    out = L.Dense(1, activation="sigmoid")(L.Dropout(drop)(L.GlobalAveragePooling2D()(x)))
    return tf.keras.Model(inp, out), base


def fit(model, tr, va, epochs, lr, patience):
    model.compile(tf.keras.optimizers.Adam(lr), "binary_crossentropy")
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    return pd.DataFrame(model.fit(tr, validation_data=va, epochs=epochs, class_weight=CW, callbacks=[stop], verbose=0).history)


def choose_cutoff(yt, p):
    """The paper's rule: best F1 among cutoffs with recall >= 95%, else best F1; ties go to the higher cutoff."""
    s = pd.DataFrame([(round(float(c), 2), recall_score(yt, p >= c), f1_score(yt, p >= c, zero_division=0))
                      for c in np.arange(0.05, 0.96, 0.01)], columns=["cutoff", "recall", "F1"])
    ok = s[s["recall"] >= 0.95]
    return float((ok if len(ok) else s).sort_values(["F1", "cutoff"], ascending=False)["cutoff"].iloc[0])


for name in a.models:
    file, prep = MODELS[name]
    info = OUT / f"{file}.json"
    if info.exists():
        print(name, "already trained, skipped")
        continue
    start = time.time()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model, base = build(name)
    tr, va = dataset(part["train"], prep, True), dataset(part["val"], prep)
    if base is None:
        hist = fit(model, tr, va, CUSTOM, 1e-3, 5)
    else:
        h1 = fit(model, tr, va, HEAD, 1e-3, 3)
        base.trainable = True
        for layer in base.layers[:len(base.layers) - len(base.layers) // 5]:
            layer.trainable = False
        hist = pd.concat([h1.assign(stage=1), fit(model, tr, va, FINE, 1e-5, 3).assign(stage=2)])
    p = model.predict(va, verbose=0).ravel()
    cut, yv = choose_cutoff(y[part["val"]], p), y[part["val"]]
    model.save(OUT / f"{file}.keras")
    hist.to_csv(OUT / f"{file}_history.csv", index=False)
    info.write_text(json.dumps({"model": name, "cutoff": cut, "val_AUC": roc_auc_score(yv, p), "val_F1": f1_score(yv, p >= cut),
                                "epochs": len(hist), "seconds": round(time.time() - start)}, indent=2))
    print(name, info.read_text().replace("\n", ""), flush=True)
