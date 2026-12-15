"""Extract the 10 tomato classes from PlantVillage (HF: BrandonFors/Plant-Diseases-PlantVillage-Dataset),
resize to 128x128 and store compact numpy arrays.

train pool (official train split) -> train: 300/class, val: 60/class
official test split               -> test : 150/class
"""
import glob
import io
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
TOMATO = list(range(28, 38))
NAMES = ["Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold", "Septoria_leaf_spot",
         "Spider_mites", "Target_Spot", "Yellow_Leaf_Curl_Virus", "Mosaic_virus", "Healthy"]
N_TR, N_VA, N_TE = 300, 60, 150
rng = np.random.RandomState(42)


def read(pattern):
    xs, ys = [], []
    for f in sorted(glob.glob(os.path.join(RAW, pattern))):
        t = pq.read_table(f).to_pandas()
        t = t[t["label"].isin(TOMATO)]
        for img, lab in zip(t["image"], t["label"]):
            xs.append(img["bytes"])
            ys.append(TOMATO.index(lab))
    return xs, np.array(ys)


def decode(bs):
    return np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((128, 128), Image.BILINEAR))
                     for b in bs])


def pick(y, k):
    return {c: rng.permutation(np.where(y == c)[0])[:k] for c in range(10)}


tr_bytes, tr_y = read("train-*.parquet")
te_bytes, te_y = read("test-*.parquet")
print("tomato train pool per class:", np.bincount(tr_y), "test pool:", np.bincount(te_y))

perm = {c: rng.permutation(np.where(tr_y == c)[0]) for c in range(10)}
va_idx = np.concatenate([perm[c][:N_VA] for c in range(10)])  # reserve val first (Mosaic has only 299)
tr_idx = np.concatenate([perm[c][N_VA:N_VA + N_TR] for c in range(10)])
te_idx = np.concatenate(list(pick(te_y, N_TE).values()))

out = dict(
    x_train=decode([tr_bytes[i] for i in tr_idx]), y_train=tr_y[tr_idx],
    x_val=decode([tr_bytes[i] for i in va_idx]), y_val=tr_y[va_idx],
    x_test=decode([te_bytes[i] for i in te_idx]), y_test=te_y[te_idx],
    classes=np.array(NAMES), pool_train=np.bincount(tr_y), pool_test=np.bincount(te_y),
)
np.savez_compressed(os.path.join(ROOT, "data", "tomato_128.npz"), **out)
print({k: v.shape for k, v in out.items()})
