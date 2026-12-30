"""Hash every photo (same method as the paper), cache pixels, extract frozen ImageNet features."""
import tensorflow as tf
import os
import imagehash, numpy as np, pandas as pd
from PIL import Image
from common import CACHE, GRADES, HERE, ROOT

os.makedirs(CACHE, exist_ok=True)
df = pd.read_csv(os.path.join(ROOT, "data/train.csv")).rename(columns={"diagnosis": "grade"})
df["path"] = ["data/%s/%s.png" % (GRADES[g], i) for g, i in zip(df["grade"], df["id_code"])]
X = np.zeros((len(df), 224, 224, 3), np.uint8)
h = []
for i, p in enumerate(df["path"]):
    im = Image.open(os.path.join(ROOT, p)).convert("RGB")
    X[i] = np.asarray(im)
    h.append(str(imagehash.phash(im)))
df["label"] = (df["grade"] > 0).astype(int)
df["group"] = pd.factorize(pd.Series(h))[0]
df["is_dup"] = df.duplicated("group", keep=False)
df.to_csv(os.path.join(HERE, "photo_table.csv"), index=False)
np.save(os.path.join(CACHE, "pixels.npy"), X)
g = df[df["is_dup"]].groupby("group")
print("photos", len(df), "| dup photos", int(df["is_dup"].sum()), "| groups", g.ngroups,
      "| binary conflicts", int((g["label"].nunique() > 1).sum()), "| 5-grade conflicts", int((g["grade"].nunique() > 1).sum()))
A = tf.keras.applications
for name, net, prep in [("MobileNetV2", A.MobileNetV2, A.mobilenet_v2.preprocess_input),
                        ("ResNet50", A.ResNet50, A.resnet50.preprocess_input)]:
    m = net(include_top=False, weights="imagenet", pooling="avg", input_shape=(224, 224, 3))
    F = np.concatenate([m(prep(X[i:i + 64].astype("float32")), training=False).numpy() for i in range(0, len(X), 64)])
    np.save(os.path.join(CACHE, f"feat_{name}.npy"), F)
    print(name, F.shape, flush=True)
