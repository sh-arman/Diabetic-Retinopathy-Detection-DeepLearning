"""Confirm that the raw APTOS photos, filtered as the dataset author did, give the paper's copy (200 random photos)."""
import sys
import tensorflow as tf                    # must be imported before pandas on macOS
import numpy as np
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "external_validation")]
from external_test import filtered
from standardize import ROOT, load
t = load("aptos", sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/aptos_raw").sample(200, random_state=42)
d = np.array([np.abs(filtered(p).astype(int) - np.asarray(Image.open(ROOT / c).convert("RGB")).astype(int)).mean() for p, c in zip(t["path"], t["copy"])])
print(f"identical: {(d == 0).mean():.1%}; mean pixel difference: median {np.median(d):.2f}, largest {d.max():.2f} (0-255 scale)")
