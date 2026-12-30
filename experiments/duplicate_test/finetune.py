"""Fine-tune one network in both arms, with the paper's recipe (diabetic.ipynb, Cells 12 and 15).

    python3.13 finetune.py MobileNetV2 binary [--folds 0 1 2 3 4] [--threads 4] [--smoke]

Finished runs are saved in runs/ and skipped, so the script can be stopped and restarted.
"""
import argparse
import tensorflow as tf          # must be imported before pandas on macOS
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["MobileNetV2", "ResNet50"])
ap.add_argument("task", choices=["binary", "grade5"])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
if a.threads:
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
import os, time
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from common import CACHE, RUNS, load_table, make_fold

A, L = tf.keras.applications, tf.keras.layers
NET, PREP = {"MobileNetV2": (A.MobileNetV2, A.mobilenet_v2.preprocess_input),
             "ResNet50": (A.ResNet50, A.resnet50.preprocess_input)}[a.model]
X = np.load(os.path.join(CACHE, "pixels.npy"), mmap_mode="r")
df = load_table()
Y = df["label" if a.task == "binary" else "grade"].to_numpy()
HEAD, FINE = (1, 1) if a.smoke else (5, 10)


def dataset(idx, shuffle_seed=None):
    ds = tf.data.Dataset.from_tensor_slices((idx.astype("int32"), Y[idx].astype("float32")))
    if shuffle_seed is not None:
        ds = ds.shuffle(len(idx), seed=shuffle_seed)
    def load(i, y):
        x = tf.numpy_function(lambda k: np.asarray(X[k]), [i], tf.uint8)
        x.set_shape((None, 224, 224, 3))
        return PREP(tf.cast(x, tf.float32)), y
    return ds.batch(32).map(load).prefetch(1)


def fit(model, tr, va, epochs, lr, cw):
    model.compile(tf.keras.optimizers.Adam(lr),
                  "binary_crossentropy" if a.task == "binary" else "sparse_categorical_crossentropy")
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    return len(model.fit(tr, validation_data=va, epochs=epochs, class_weight=cw, callbacks=[stop], verbose=0).epoch)


def train(train_idx, val_idx, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)              # same start and shuffling in both arms
    base = NET(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    base.trainable = False
    inp = tf.keras.Input((224, 224, 3))
    x = tf.keras.Sequential([L.RandomFlip("horizontal", seed=seed), L.RandomRotation(0.1, seed=seed),
                             L.RandomZoom(0.1, seed=seed)])(inp)
    x = L.Dropout(0.3, seed=seed)(L.GlobalAveragePooling2D()(base(x, training=False)))
    out = L.Dense(1, activation="sigmoid")(x) if a.task == "binary" else L.Dense(5, activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    c = np.unique(Y)
    cw = dict(zip(c.tolist(), compute_class_weight("balanced", classes=c, y=Y[train_idx]).tolist()))
    tr, va = dataset(train_idx, seed), dataset(val_idx)
    e1 = fit(model, tr, va, HEAD, 1e-3, cw)
    base.trainable = True                              # stage 2: top 20% of the base
    for layer in base.layers[:len(base.layers) - len(base.layers) // 5]:
        layer.trainable = False
    e2 = fit(model, tr, va, FINE, 1e-5, cw)
    return model, (e1, e2)


for fold in a.folds:
    test, val, leaky, clean, leaked = make_fold(df, fold)
    if a.smoke:
        leaky, clean, val, test, leaked = leaky[::20], clean[::20], val[::10], test[::10], leaked[::10]
    for arm, idx in (("leaky", leaky), ("clean", clean)):
        f = os.path.join(RUNS, f"{a.model}_{a.task}_fold{fold}_{arm}.npz")
        if os.path.exists(f) and not a.smoke:
            continue
        t = time.time()
        model, ep = train(idx, val, 42 + fold)
        p = model.predict(dataset(test), verbose=0)
        pred = (p[:, 0] >= 0.5).astype(int) if a.task == "binary" else p.argmax(1)
        ok = pred == Y[test]
        if not a.smoke:
            np.savez(f + ".tmp.npz", test=test, leaked=leaked, prob=p, pred=pred, epochs=ep)
            os.replace(f + ".tmp.npz", f)
        print(f"{a.model} {a.task} fold {fold} {arm}: n_train {len(idx)} epochs {ep} acc {ok.mean():.4f} "
              f"leaked acc {ok[leaked].mean() if leaked.any() else float('nan'):.4f} ({leaked.sum()}) {time.time() - t:.0f}s", flush=True)
