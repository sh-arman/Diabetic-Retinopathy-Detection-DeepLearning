"""Give every photo the same outline, scale and filter, so camera shape cannot reveal the label.

    python3.13 standardize.py aptos     # data/aptos_raw/**/<id_code>.png -> cache/aptos.npz
    python3.13 standardize.py idrid     # data/idrid                      -> cache/idrid.npz
    python3.13 standardize.py messidor2 # data/messidor2                  -> cache/messidor2.npz

Steps: find the retina circle, scale it to a radius of 300 px, subtract the local mean (as in the paper, sigma 10),
then keep only the region present in nearly every camera (85% of the radius, middle 60% of the height) on flat grey.
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
R = 300
_y, _x = np.mgrid[-R:R, -R:R] + 0.5
KEEP = (np.hypot(_x, _y) <= 0.85 * R) & (np.abs(_y) <= 0.60 * R)


def find_circle(img):
    """Centre and radius of the retina, fitted to its left and right edges; edges cut off by the photo are ignored."""
    s = 512 / max(img.shape[:2])
    g = cv2.GaussianBlur(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).max(2), (0, 0), 2)
    k = max(4, min(g.shape) // 40)                       # some cameras have a dark grey, not black, background
    dark = min(float(np.median(c)) for c in (g[:k, :k], g[:k, -k:], g[-k:, :k], g[-k:, -k:]))
    top = float(np.percentile(g, 95))
    m = (g > max(dark + 6, dark + 0.15 * (top - dark), 12)).astype(np.uint8) if dark < 0.5 * top else np.ones(g.shape, np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    w, pts = m.shape[1], []
    for y in np.flatnonzero(m.any(1)):
        x = np.flatnonzero(m[y])
        pts += [(v, y) for v in (x[0], x[-1]) if 1 < v < w - 2]
    if len(pts) < 40:
        return None
    p = np.array(pts, float)
    for _ in range(4):                                   # least squares, dropping the camera notch and other outliers
        a, b, c = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(c + a * a + b * b)
        e = np.abs(np.hypot(p[:, 0] - a, p[:, 1] - b) - r)
        p = p[e <= max(1.0, 2 * np.median(e))]
    return a / s, b / s, r / s


def standardize(path):
    """Return the 224 x 224 RGB photo, the share of the kept region that holds real image, and the original size."""
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Cannot read {path}")
    h, w = img.shape[:2]
    c = find_circle(img)
    if c is None or not 0.25 * max(h, w) < c[2] < 1.0 * max(h, w):
        return np.full((224, 224, 3), 128, np.uint8), 0.0, h, w
    k = R / c[2]
    if k < 0.5:                                          # shrink with averaging first, to avoid noise from skipping pixels
        img = cv2.resize(img, None, fx=2 * k, fy=2 * k, interpolation=cv2.INTER_AREA)
        c, k = [v * 2 * k for v in c], 0.5
    M = np.float32([[k, 0, R - k * c[0]], [0, k, R - k * c[1]]])
    x = cv2.warpAffine(img, M, (2 * R, 2 * R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.ones(img.shape[:2], np.uint8), M, (2 * R, 2 * R), flags=cv2.INTER_NEAREST) > 0
    x = cv2.addWeighted(x, 4, cv2.GaussianBlur(x, (0, 0), 10), -4, 128)
    x[~KEEP] = 128
    x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB), inside[KEEP].mean(), h, w


def load(dataset, folder):
    if dataset == "aptos":
        t = pd.concat([pd.read_csv(ROOT / f"splits/{s}.csv").assign(split=s) for s in ("train", "val", "test")], ignore_index=True)
        t["image_id"] = [Path(p).stem for p in t["path"]]
        found = {}
        for f in Path(folder).rglob("*.png"):
            if not f.name.startswith("._"):
                found.setdefault(f.stem, f)
        missing = [i for i in t["image_id"] if i not in found]
        if missing:
            sys.exit(f"{len(missing)} of {len(t)} APTOS photos not found in {folder}, e.g. {missing[:3]}. See README.md.")
        t["copy"], t["path"] = t["path"], t["image_id"].map(found)
        return t
    sys.path.insert(0, str(HERE.parent / "external_validation"))
    import external_test as e
    return (e.load_idrid if dataset == "idrid" else e.load_external)(folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["aptos", "idrid", "messidor2"])
    ap.add_argument("--data")
    ap.add_argument("--out")
    a = ap.parse_args()
    t = load(a.dataset, a.data or ROOT / "data" / ("aptos_raw" if a.dataset == "aptos" else a.dataset))
    with Pool(6) as pool:
        X, cover, h, w = zip(*pool.imap(standardize, t["path"], chunksize=8))
    X, t["cover"], t["height"], t["width"] = np.stack(X), cover, h, w
    out = Path(a.out or CACHE / f"{a.dataset}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X)
    t.drop(columns=["path"]).to_csv(out.with_suffix(".csv"), index=False)
    dr = np.where(t["grade"] > 0, "DR", "no DR")
    print(t.groupby(dr)["cover"].describe(percentiles=[0.01, 0.05, 0.5]).round(3).to_string())
    print("retina not found:", int((t["cover"] == 0).sum()), "| covered < 97%:", t["cover"].lt(0.97).groupby(dr).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
