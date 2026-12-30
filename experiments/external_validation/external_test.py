"""Score the five saved models on Messidor-2 or IDRiD (DR vs no DR). Nothing is trained, tuned or chosen here.

    python3.13 external_test.py --check                       # reproduce the saved APTOS validation predictions
    python3.13 external_test.py messidor2                     # external test, photos in data/messidor2
    python3.13 external_test.py idrid                         # external test, photos in data/idrid

data/messidor2 must hold, in any subfolders, the official Messidor-2 images, their pairing spreadsheet, and
messidor_data.csv (adjudicated grades, kaggle.com/datasets/google-brain/messidor2-dr-grades).
data/idrid must hold the unzipped "B. Disease Grading" folder. IDRiD's own training and test parts are both used,
because no model here was trained on either. It has no patient IDs, so its CIs treat every photo as independent.

Fixed before any external image was seen:
  * weights and cutoffs: models/*.keras and models/cutoffs.json, as used in the paper
  * preprocessing: the code that made the APTOS copy used for training
    (github.com/sovit-123/Diabetic-Retinopathy-NN, src/label_gaussian.ipynb), applied to the original image
  * target: any DR (grade >= 1) on images graded as gradable
  * 95% CIs: 2,000 bootstrap resamples of patients (both eyes together)
"""
import argparse
import tensorflow as tf            # must be imported before pandas on macOS
import csv, hashlib, json, os, re, sys
from collections import Counter
from pathlib import Path
import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A = tf.keras.applications
MODELS = {"ResNet50": ("resnet50", A.resnet50.preprocess_input),
          "InceptionV3": ("inceptionv3", A.inception_v3.preprocess_input),
          "VGG16": ("vgg16", A.vgg16.preprocess_input),
          "MobileNetV2": ("mobilenetv2", A.mobilenet_v2.preprocess_input),
          "Custom CNN": ("custom_cnn", lambda x: x / 255.0)}
CUTOFFS = json.loads((ROOT / "models/cutoffs.json").read_text())
IMAGES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# The training copy was made with an old OpenCV that rounded the blur weights to 1/256, so they sum to 0.984, not 1.
# This leaves a faint tint of the original colour. Current OpenCV does not, so the old weights are rebuilt here.
# standardized/check_raw.py confirms the match (mean difference at most 0.2 on a 0-255 scale).
OLD_BLUR = np.round(cv2.getGaussianKernel(61, 10) * 256) / 256


def old_filter(img):
    f = img.astype(np.float32)
    blur = np.round(cv2.sepFilter2D(f, -1, OLD_BLUR, OLD_BLUR, borderType=cv2.BORDER_REFLECT_101))
    return np.clip(4 * f - 4 * blur + 128, 0, 255).astype(np.uint8)


def filtered(path):
    """Original photo -> 224 x 224 RGB, exactly as the APTOS training copy was made."""
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Cannot read {path}")
    return cv2.cvtColor(cv2.resize(old_filter(img), (224, 224)), cv2.COLOR_BGR2RGB)


def predict(X):
    out = {}
    for name, (file, prep) in MODELS.items():
        model = tf.keras.models.load_model(ROOT / f"models/{file}.keras")
        out[name] = np.concatenate([model(prep(X[i:i + 32].astype("float32")), training=False).numpy().ravel()
                                    for i in range(0, len(X), 32)])
        print("scored", name, flush=True)
    return out


def find_patients(files, stems):
    """Read the pairing spreadsheet: any row that names two known images links them to one patient."""
    pairs = {}
    for f in files:
        if f.suffix.lower() == ".csv" and f.name != "messidor_data.csv":
            rows = [re.split(r"[;,\t]", l) for l in f.read_text(errors="replace").splitlines()]
        elif f.suffix.lower() in {".xls", ".xlsx"}:
            rows = pd.read_excel(f, header=None).astype(str).values.tolist()
        else:
            continue
        for r in rows:
            hit = [s for s in (Path(c.strip().strip('"')).stem.lower() for c in r) if s in stems]
            if len(hit) == 2 and hit[0] != hit[1]:
                pairs[hit[0]] = pairs[hit[1]] = hit[0]
    return pairs


def load_external(folder):
    files = [f for f in Path(folder).rglob("*") if f.is_file() and not f.name.startswith("._")]
    grades = [f for f in files if f.name == "messidor_data.csv"]
    if len(grades) != 1:
        sys.exit(f"Need exactly one messidor_data.csv in {folder}, found {len(grades)}. See README.md.")
    g = pd.read_csv(grades[0])
    need = ["image_id", "adjudicated_dr_grade", "adjudicated_gradable"]
    if not set(need) <= set(g):
        sys.exit(f"Unexpected columns in {grades[0]}: {list(g)}")
    imgs = [f for f in files if f.suffix.lower() in IMAGES]
    twice = [s for s, n in Counter(f.stem.lower() for f in imgs).items() if n > 1]
    if twice:
        sys.exit(f"{len(twice)} image names occur twice, e.g. {twice[:3]}. Keep one copy of each.")
    by_stem = {f.stem.lower(): f for f in imgs}
    g["stem"] = [Path(i).stem.lower() for i in g["image_id"]]
    total, g = len(g), g[g["adjudicated_gradable"] == 1].copy()
    missing = g.loc[~g["stem"].isin(by_stem), "image_id"].tolist()
    if missing:
        sys.exit(f"{len(missing)} of {len(g)} graded images not found, e.g. {missing[:3]}. The test needs all of them.")
    g["path"] = g["stem"].map(by_stem)
    g["grade"] = g["adjudicated_dr_grade"].astype(int)
    pairs = find_patients(files, set(by_stem))
    g["patient"] = g["stem"].map(pairs)
    n = int(g["patient"].isna().sum())
    if n:
        print(f"WARNING: no pairing found for {n} of {len(g)} images; each is treated as its own patient, "
              "so confidence intervals may be too narrow.")
    g["patient"] = g["patient"].fillna(g["stem"])
    print(f"{total} rows, {len(g)} gradable, {g['patient'].nunique()} patients, grades {g['grade'].value_counts().sort_index().to_dict()}")
    return g.reset_index(drop=True)


def load_idrid(folder):
    """IDRiD reuses names (IDRiD_001) in its training and test parts, so photos are matched within each part."""
    parts = []
    for part in ("Training", "Testing"):
        labels = [f for f in Path(folder).rglob(f"*Disease Grading_{part} Labels.csv") if not f.name.startswith("._")]
        if len(labels) != 1:
            sys.exit(f"Need exactly one IDRiD {part} label file in {folder}, found {len(labels)}. See README.md.")
        g = pd.read_csv(labels[0])
        g = g[["Image name", "Retinopathy grade"]].dropna()
        photos = {f.stem: f for f in Path(folder).rglob("*.jpg") if part in f.parent.name and not f.name.startswith("._")}
        if g["Image name"].duplicated().any() or set(g["Image name"]) != set(photos):
            sys.exit(f"IDRiD {part}: {len(g)} labels and {len(photos)} photos do not match one to one.")
        parts.append(pd.DataFrame({"image_id": part + "/" + g["Image name"], "path": g["Image name"].map(photos),
                                   "grade": g["Retinopathy grade"].astype(int)}))
    g = pd.concat(parts, ignore_index=True)
    g["patient"] = g["image_id"]
    print(f"{len(g)} photos, grades {g['grade'].value_counts().sort_index().to_dict()}")
    return g


def scores(y, p, cut):
    d = p >= cut
    tp, fp, fn, tn = (d & y).sum(), (d & ~y).sum(), (~d & y).sum(), (~d & ~y).sum()
    return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "precision": tp / max(tp + fp, 1),
            "F1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tp + tn) / len(y), "AUC": roc_auc_score(y, p)}


def bootstrap(y, p, cut, patient, n=2000):
    rng = np.random.default_rng(42)
    code = pd.factorize(patient)[0]
    members = [np.flatnonzero(code == c) for c in range(code.max() + 1)]
    draws = [scores(y[i], p[i], cut) for i in
             (np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(n))]
    return pd.DataFrame(draws).quantile([0.025, 0.975])


def check():
    val = pd.read_csv(ROOT / "splits/val.csv")
    X = np.stack([np.asarray(Image.open(ROOT / p).convert("RGB")) for p in val["path"]])
    ok = True
    for name, p in predict(X).items():
        old = np.load(ROOT / f"models/{name}_val_probs.npy").ravel()
        same = ((p >= CUTOFFS[name]) == (old >= CUTOFFS[name])).mean()
        good = np.abs(p - old).max() < 1e-3 and same == 1
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: max difference {np.abs(p - old).max():.1e}, same decisions {same:.1%}")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", choices=["messidor2", "idrid"])
    ap.add_argument("--data", help="default: data/<dataset>")
    ap.add_argument("--out", help="default: results_<dataset>")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    if not a.dataset:
        ap.error("name a dataset (messidor2 or idrid) or use --check")
    data = Path(a.data or ROOT / "data" / a.dataset)
    g = load_idrid(data) if a.dataset == "idrid" else load_external(data)
    X = np.stack([filtered(p) for p in g["path"]])
    h = [str(imagehash.phash(Image.fromarray(x))) for x in X]
    aptos = {str(imagehash.phash(Image.open(ROOT / p).convert("RGB"))) for s in ("train", "val")
             for p in pd.read_csv(ROOT / f"splits/{s}.csv")["path"]}
    dup = pd.Series(h).duplicated(keep=False)
    print(f"identical-hash photos inside {a.dataset}: {int(dup.sum())}; shared with APTOS train/val: {sum(x in aptos for x in h)}")

    y, probs, rows, recall = (g["grade"] > 0).to_numpy(), predict(X), [], {}
    for name, p in probs.items():
        cut = CUTOFFS[name]
        s, ci = scores(y, p, cut), bootstrap(y, p, cut, g["patient"])
        rows.append({"model": name, "cutoff": cut, "n": len(y), "DR": int(y.sum()),
                     "missed_DR": int((y & (p < cut)).sum()), "false_alarms": int((~y & (p >= cut)).sum()),
                     **{k: f"{v * 100:.1f} [{ci[k].iloc[0] * 100:.1f}-{ci[k].iloc[1] * 100:.1f}]" for k, v in s.items()}})
        recall[name] = [((p >= cut)[g["grade"] == k].mean() * 100).round(1) for k in range(5)]
    out = Path(a.out or HERE / f"results_{a.dataset}")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    by_grade = pd.DataFrame(recall, index=[f"grade {k} (n={(g['grade'] == k).sum()})" for k in range(5)])
    table.to_csv(out / "results.csv", index=False)
    by_grade.to_csv(out / "flagged_by_grade.csv")
    pd.DataFrame({"image_id": g["image_id"], "patient": g["patient"], "grade": g["grade"], "phash": h, **probs}).to_csv(
        out / "predictions.csv", index=False)
    (out / "locked.json").write_text(json.dumps({"cutoffs": CUTOFFS, "sha256": {
        f: hashlib.sha256((ROOT / f"models/{f}.keras").read_bytes()).hexdigest() for f, _ in MODELS.values()}}, indent=2))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(table.to_string(index=False)); print("\nShare flagged as DR (%), by grade"); print(by_grade.to_string())


if __name__ == "__main__":
    main()
