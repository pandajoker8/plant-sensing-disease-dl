"""Shared utilities: dataset, models, sensing-degradation simulation, training & evaluation."""
import io
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "tomato_128.npz")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
IMG = 128
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

torch.set_num_threads(os.cpu_count() or 2)


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def load_split():
    d = np.load(DATA, allow_pickle=True)
    classes = list(d["classes"])
    return (d["x_train"], d["y_train"]), (d["x_val"], d["y_val"]), (d["x_test"], d["y_test"]), classes


def subsample(x, y, per_class, seed=0):
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        idx.extend(rng.choice(ci, min(per_class, len(ci)), replace=False))
    idx = np.array(sorted(idx))
    return x[idx], y[idx]


# ---------------------------------------------------------------------------
# Sensing degradations: simulate low-cost field camera / sensor-node artefacts
# ---------------------------------------------------------------------------
def degrade(img: Image.Image, kind: str, level: int) -> Image.Image:
    """level in 0..5 (0 = clean)."""
    if level == 0 or kind == "clean":
        return img
    if kind == "noise":  # sensor read / shot noise
        sigma = [0, 8, 16, 24, 32, 48][level]
        a = np.asarray(img).astype(np.float32) + np.random.randn(*np.asarray(img).shape) * sigma
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "blur":  # defocus / motion of leaves in wind
        r = [0, 0.8, 1.2, 1.6, 2.0, 2.8][level]
        return img.filter(ImageFilter.GaussianBlur(r))
    if kind == "dark":  # low illumination / under-exposure
        f = [1, 0.7, 0.5, 0.35, 0.25, 0.15][level]
        a = np.asarray(img).astype(np.float32) * f
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "jpeg":  # bandwidth-limited wireless transmission
        q = [100, 40, 20, 12, 8, 5][level]
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(kind)


class SensorAug:
    """Randomly applies one sensing degradation during training (sensor-aware augmentation)."""

    def __init__(self, p=0.5, max_level=3):
        self.p, self.max_level = p, max_level

    def __call__(self, img):
        if random.random() < self.p:
            kind = random.choice(["noise", "blur", "dark", "jpeg"])
            img = degrade(img, kind, random.randint(1, self.max_level))
        return img


def build_tf(aug: str):
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    geo = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
           transforms.RandomRotation(20), transforms.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    if aug == "none":
        return transforms.Compose(norm)
    if aug == "basic":
        return transforms.Compose(geo + norm)
    if aug == "sensor":
        return transforms.Compose(geo + [SensorAug()] + norm)
    raise ValueError(aug)


EVAL_TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class NpDataset(Dataset):
    def __init__(self, x, y, tf, corrupt=None):
        self.x, self.y, self.tf, self.corrupt = x, y, tf, corrupt

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])
        if self.corrupt is not None:
            img = degrade(img, *self.corrupt)
        return self.tf(img), int(self.y[i])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """4-block plain CNN trained from scratch (baseline)."""

    def __init__(self, n):
        super().__init__()
        chs = [3, 24, 48, 96, 192]
        layers = []
        for a, b in zip(chs[:-1], chs[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, n))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, n, pretrained=True):
    if name == "smallcnn":
        return SmallCNN(n)
    if name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
        return m
    if name == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n)
        return m
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        ps.append(model(x).argmax(1))
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def train(model, tr, va, epochs=12, lr=1e-3, bs=32, log=None):
    tl = DataLoader(tr, bs, shuffle=True, num_workers=2, persistent_workers=True)
    vl = DataLoader(va, 64, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(tl))
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in tl:
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        p, t = predict(model, vl)
        acc = float((p == t).mean())
        hist.append({"epoch": ep + 1, "loss": tot / n, "val_acc": acc, "sec": time.time() - t0})
        if log:
            print(f"[{log}] ep{ep + 1} loss={tot / n:.4f} val_acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return hist


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
