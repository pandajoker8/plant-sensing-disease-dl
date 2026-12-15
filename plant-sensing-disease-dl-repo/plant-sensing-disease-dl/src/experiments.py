"""Exp-1: model comparison (classic ML vs CNN from scratch vs transfer learning).
Exp-2: ablation (pretraining x augmentation) and data-efficiency.
Exp-3: robustness to simulated field-sensing degradations.
Usage: python src/experiments.py {exp1|exp2|exp3}
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from common import (EVAL_TF, RESULTS, NpDataset, build_model, build_tf, degrade, load_split, n_params,
                    predict, save_json, seed_all, subsample, train)

MODELS = os.path.join(RESULTS, "models")
os.makedirs(MODELS, exist_ok=True)
(XTR, YTR), (XVA, YVA), (XTE, YTE), CLASSES = load_split()
NC = len(CLASSES)


def evaluate(model, x=XTE, y=YTE, corrupt=None):
    p, t = predict(model, DataLoader(NpDataset(x, y, EVAL_TF, corrupt), 128, num_workers=2))
    return {"acc": float(accuracy_score(t, p)), "macro_f1": float(f1_score(t, p, average="macro"))}, p


def latency_ms(model, n=50):
    model.eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t0 = time.time()
        for _ in range(n):
            model(x)
    return (time.time() - t0) / n * 1000


def run(name, aug="basic", pretrained=True, per_class=300, epochs=10, lr=1e-3, seed=0, tag=None):
    seed_all(seed)
    x, y = subsample(XTR, YTR, per_class, seed)
    model = build_model(name, NC, pretrained)
    tag = tag or f"{name}_{'pt' if pretrained else 'scratch'}_{aug}_n{per_class}_s{seed}"
    t0 = time.time()
    hist = train(model, NpDataset(x, y, build_tf(aug)), NpDataset(XVA, YVA, EVAL_TF), epochs, lr, log=tag)
    train_min = (time.time() - t0) / 60
    m, p = evaluate(model)
    res = dict(tag=tag, model=name, aug=aug, pretrained=pretrained, per_class=per_class, seed=seed,
               params_M=n_params(model) / 1e6, train_min=train_min, history=hist, **m)
    torch.save(model.state_dict(), os.path.join(MODELS, tag + ".pt"))
    np.save(os.path.join(MODELS, tag + "_pred.npy"), p)
    print(f"==> {tag}: acc={m['acc']:.4f} f1={m['macro_f1']:.4f}", flush=True)
    return res, model


# ---------------- classic baseline: hand-crafted colour/texture features + SVM ----------------
def handcrafted(x):
    feats = []
    for im in x:
        hsv = np.asarray(Image.fromarray(im).convert("HSV")).reshape(-1, 3)
        h = [np.histogram(hsv[:, c], 32, (0, 256), density=True)[0] for c in range(3)]
        g = np.asarray(Image.fromarray(im).convert("L"), dtype=np.float32)
        gx, gy = np.gradient(g)
        mag, ang = np.hypot(gx, gy), np.arctan2(gy, gx)
        hog = np.histogram(ang, 18, (-np.pi, np.pi), weights=mag)[0]
        hog = hog / (hog.sum() + 1e-6)
        stats = [hsv.mean(0) / 255, hsv.std(0) / 255, [mag.mean() / 50, mag.std() / 50]]
        feats.append(np.concatenate(h + [hog] + [np.concatenate(stats)]))
    return np.array(feats)


def exp1():
    out = []
    t0 = time.time()
    clf = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
    clf.fit(handcrafted(XTR), YTR)
    p = clf.predict(handcrafted(XTE))
    out.append(dict(tag="hsv_hog_svm", model="HSV+HOG+SVM", acc=float(accuracy_score(YTE, p)),
                    macro_f1=float(f1_score(YTE, p, average="macro")), train_min=(time.time() - t0) / 60,
                    params_M=None))
    np.save(os.path.join(MODELS, "hsv_hog_svm_pred.npy"), p)
    print("svm", out[-1], flush=True)
    for name, lr, ep in [("mobilenet_v3_small", 1e-3, 10), ("smallcnn", 3e-3, 10), ("resnet18", 5e-4, 8)]:
        r, m = run(name, lr=lr, epochs=ep)
        r["latency_ms"] = latency_ms(m)
        out.append(r)
        save_json(out, "exp1_models.json")
    p = np.load(os.path.join(MODELS, "mobilenet_v3_small_pt_basic_n300_s0_pred.npy"))
    save_json({"classes": CLASSES, "cm": confusion_matrix(YTE, p).tolist()}, "exp1_cm_mobilenet.json")


def _load_existing_records():
    rec = {}
    for fn in ["exp1_models.json", "exp2_ablation.json"]:
        p = os.path.join(RESULTS, fn)
        if os.path.exists(p):
            for r in json.load(open(p)):
                if "tag" in r:
                    rec[r["tag"]] = r
    return rec


def exp2():
    existing = _load_existing_records()
    out = [r for k, r in existing.items() if k.startswith("mobilenet_v3_small_") and k != "mobilenet_v3_small_pt_basic_n300_s0"]
    seen = {r["tag"] for r in out}

    # Progressive component ablation on full training split (n=300/class, seed=0)
    ablation_configs = [
        (True, "none", 300, 10),
        (True, "sensor", 300, 10),
        (False, "none", 300, 10),
        (False, "basic", 300, 10),
    ]
    # Data-efficiency curve across sample sizes (aug="basic", seed=0)
    dataeff_configs = [
        (pt, "basic", n, 10 if n >= 100 else 16)
        for n in [10, 30, 100]
        for pt in [True, False]
    ]

    for pt, aug, n, ep in ablation_configs + dataeff_configs:
        tag = f"mobilenet_v3_small_{'pt' if pt else 'scratch'}_{aug}_n{n}_s0"
        pt_path = os.path.join(MODELS, tag + ".pt")
        if os.path.exists(pt_path) and tag in seen:
            print(f"[skip existing] {tag}", flush=True)
            continue
        r, _ = run("mobilenet_v3_small", aug, pt, per_class=n, epochs=ep, seed=0, lr=1e-3 if pt else 3e-3)
        out = [x for x in out if x["tag"] != tag] + [r]
        seen.add(tag)
        save_json(out, "exp2_ablation.json")


def exp3():
    kinds, levels = ["noise", "blur", "dark", "jpeg"], [0, 1, 2, 3, 4, 5]
    specs = [
        ("mobilenet_v3_small_pt_none_n300_s0", "mobilenet_v3_small"),
        ("mobilenet_v3_small_pt_basic_n300_s0", "mobilenet_v3_small"),
        ("mobilenet_v3_small_pt_sensor_n300_s0", "mobilenet_v3_small"),
        ("mobilenet_v3_small_scratch_basic_n300_s0", "mobilenet_v3_small"),
        ("resnet18_pt_basic_n300_s0", "resnet18"),
        ("smallcnn_pt_basic_n300_s0", "smallcnn"),
    ]
    loaded = {}
    for tag, arch in specs:
        f = os.path.join(MODELS, tag + ".pt")
        if os.path.exists(f):
            m = build_model(arch, NC, pretrained=False)
            m.load_state_dict(torch.load(f, map_location="cpu"))
            m.eval()
            loaded[tag] = m

    out = {tag: {k: [0.0] * len(levels) for k in kinds} for tag in loaded}
    # Level 0 (clean) evaluated once per model
    for tag, m in loaded.items():
        clean_acc = evaluate(m, XTE, YTE, corrupt=None)[0]["acc"]
        for k in kinds:
            out[tag][k][0] = clean_acc
        print(f"[clean] {tag}: {clean_acc:.4f}", flush=True)

    # Levels 1..5: generate identical degraded test images once per (kind, level)
    for k in kinds:
        for lv in levels[1:]:
            seed_all(123 + lv)
            x_deg = np.stack([np.asarray(degrade(Image.fromarray(im), k, lv)) for im in XTE])
            for tag, m in loaded.items():
                acc = evaluate(m, x_deg, YTE, corrupt=None)[0]["acc"]
                out[tag][k][lv] = acc
            print(f"[{k} lv={lv}] " + " ".join(f"{t.split('_')[2]}={out[t][k][lv]:.3f}" for t in loaded), flush=True)
        save_json(out, "exp3_robustness.json")


if __name__ == "__main__":
    {"exp1": exp1, "exp2": exp2, "exp3": exp3}[sys.argv[1]]()
