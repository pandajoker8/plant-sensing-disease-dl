"""Generate all publication-style figures and summary JSON for the technical report."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import EVAL_TF, RESULTS, build_model, degrade, load_split

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8.5

FIG = os.path.join(RESULTS, "figures")
os.makedirs(FIG, exist_ok=True)
J = lambda n: json.load(open(os.path.join(RESULTS, n)))
(_, _), (_, _), (XTE, YTE), CLASSES = load_split()
CN = ["细菌性斑点", "早疫病", "晚疫病", "叶霉病", "斑枯病", "红蜘蛛", "靶斑病", "黄化曲叶", "花叶病毒", "健康"]
KN = {"noise": "高斯噪声(读出噪声)", "blur": "高斯模糊(失焦/风动)", "dark": "低照度(冠层遮阴)", "jpeg": "JPEG压缩(窄带回传)"}


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(7.4, 2.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.7)
    ax.axis("off")

    boxes = [
        (0.15, 0.55, 1.65, 1.6, "#E8F5E9", "#2E7D32", "田间植物视觉传感\n\nPlantVillage番茄10类\n4,963张叶片图像\n128×128 RGB采样"),
        (2.15, 0.55, 1.85, 1.6, "#E3F2FD", "#1565C0", "传感感知数据增强\n\n常规几何/色彩变换\n+ 随机注入4类传感退化\n(噪声/模糊/暗光/JPEG)"),
        (4.35, 0.55, 2.0, 1.6, "#FFF3E0", "#EF6C00", "轻量化迁移学习主干\n\nMobileNetV3-Small\n深度可分离卷积 + SE注意力\nImageNet预训练微调(1.53M)"),
        (6.70, 1.42, 1.45, 0.82, "#F3E5F5", "#6A1B9A", "优化与推理\nAdamW + OneCycleLR\n标签平滑 (ε=0.05)"),
        (6.70, 0.42, 1.45, 0.82, "#FCE4EC", "#AD1457", "对比基线\nHSV+HOG+SVM\nSmallCNN / ResNet18"),
        (8.45, 0.55, 1.42, 1.6, "#E0F2F1", "#00695C", "多维验证与解释\n\n常规/退化测试集评估\n数据效率与消融实验\nGrad-CAM病斑定位"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
                                       facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(rect)
        lines = txt.split("\n")
        ax.text(x + w / 2, y + h - 0.23, lines[0], ha="center", va="center", fontsize=8.3,
                fontweight="bold", color=ec)
        body = "\n".join(l for l in lines[1:] if l)
        ax.text(x + w / 2, y + (h - 0.3) / 2, body, ha="center", va="center", fontsize=7.2, color="#222222")

    arrows = [
        ((1.83, 1.35), (2.12, 1.35)),
        ((4.03, 1.35), (4.32, 1.35)),
        ((6.38, 1.60), (6.67, 1.78)),
        ((6.38, 1.10), (6.67, 0.85)),
        ((8.18, 1.78), (8.43, 1.50)),
        ((8.18, 0.85), (8.43, 1.18)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="#455A64"))

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(FIG, "fig_pipeline.png"), dpi=240)
    plt.close()


def draw_degrade():
    img = Image.fromarray(XTE[np.where(YTE == 1)[0][3]])
    fig, ax = plt.subplots(4, 6, figsize=(7.2, 4.4))
    short = {"noise": "高斯噪声", "blur": "失焦模糊", "dark": "低照度", "jpeg": "JPEG压缩"}
    for i, k in enumerate(short):
        for lv in range(6):
            np.random.seed(0)
            ax[i, lv].imshow(degrade(img, k, lv))
            ax[i, lv].set_xticks([])
            ax[i, lv].set_yticks([])
            if i == 0:
                ax[i, lv].set_title(f"等级 {lv}" + (" (清晰)" if lv == 0 else ""), fontsize=8)
        ax[i, 0].set_ylabel(short[k], fontsize=8.2)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG, "fig_degrade.png"), dpi=220)
    plt.close()


def draw_curves_and_cm():
    e1 = J("exp1_models.json")
    cm = np.array(J("exp1_cm_mobilenet.json")["cm"])
    cmn = cm / cm.sum(1, keepdims=True)

    fig = plt.figure(figsize=(7.4, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    styles = {
        "smallcnn": ("SmallCNN (从零训练)", "#E53935", "--"),
        "resnet18": ("ResNet-18 (迁移微调)", "#1E88E5", "-."),
        "mobilenet_v3_small": ("MobileNetV3-Small (迁移微调)", "#2E7D32", "-"),
    }
    for r in e1:
        if "history" not in r:
            continue
        h = r["history"]
        lbl, col, ls = styles[r["model"]]
        ax0.plot([x["epoch"] for x in h], [x["val_acc"] * 100 for x in h], marker="o", ms=3.5,
                 color=col, linestyle=ls, linewidth=1.5, label=lbl)
    ax0.set_xlabel("训练轮次 (Epoch)")
    ax0.set_ylabel("验证集准确率 (%)")
    ax0.set_title("(a) 不同深度网络验证集收敛曲线", fontsize=8.8)
    ax0.set_ylim(30, 100)
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=7.3, loc="lower right")

    im = ax1.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax1.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.5,
                         color="white" if cmn[i, j] > 0.5 else "#111111")
    ax1.set_xticks(range(10))
    ax1.set_xticklabels(CN, rotation=45, ha="right", fontsize=7)
    ax1.set_yticks(range(10))
    ax1.set_yticklabels(CN, fontsize=7)
    ax1.set_xlabel("预测类别")
    ax1.set_ylabel("真实类别")
    ax1.set_title("(b) MobileNetV3-Small 测试集混淆矩阵", fontsize=8.8)

    fig.subplots_adjust(bottom=0.22, top=0.90, left=0.08, right=0.98, wspace=0.28)
    plt.savefig(os.path.join(FIG, "fig_curves_cm.png"), dpi=230, bbox_inches="tight", pad_inches=0.05)
    plt.close()


def draw_ablation_and_dataeff():
    e1 = {r["tag"]: r for r in J("exp1_models.json")}
    e2_list = J("exp2_ablation.json")
    e2 = {r["tag"]: r for r in e2_list}
    all_rec = {**e1, **e2}
    e3 = J("exp3_robustness.json")

    def mean_deg(tag):
        if tag not in e3:
            return None
        vals = [e3[tag][k][lv] for k in e3[tag] for lv in range(1, 6)]
        return float(np.mean(vals)) * 100

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 2.75))

    order = [
        ("mobilenet_v3_small_scratch_none_n300_s0", "从零+\n无增强"),
        ("mobilenet_v3_small_scratch_basic_n300_s0", "从零+\n常规增强"),
        ("mobilenet_v3_small_pt_none_n300_s0", "预训练+\n无增强"),
        ("mobilenet_v3_small_pt_basic_n300_s0", "预训练+\n常规增强"),
        ("mobilenet_v3_small_pt_sensor_n300_s0", "预训练+\n传感增强"),
    ]
    present = [(t, lbl) for t, lbl in order if t in all_rec]
    xs = np.arange(len(present))
    clean_vals = [all_rec[t]["acc"] * 100 for t, _ in present]
    deg_vals = [mean_deg(t) for t, _ in present]

    w = 0.36
    b1 = ax0.bar(xs - w / 2, clean_vals, width=w, color="#1E88E5", label="清晰测试集")
    has_deg = [v if v is not None else 0 for v in deg_vals]
    b2 = ax0.bar(xs + w / 2, has_deg, width=w, color="#FB8C00", label="退化测试均值(1-5级)")
    for b in b1:
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=6.5)
    for b, raw in zip(b2, deg_vals):
        if raw is not None:
            ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{raw:.1f}",
                     ha="center", va="bottom", fontsize=6.5)
    ax0.set_xticks(xs)
    ax0.set_xticklabels([lbl for _, lbl in present], fontsize=7.2)
    ax0.set_ylim(0, 108)
    ax0.set_ylabel("测试准确率 (%)")
    ax0.set_title("(a) 预训练与数据增强策略消融对比", fontsize=8.8)
    ax0.grid(axis="y", alpha=0.3)
    ax0.legend(fontsize=7.2, loc="lower right")

    for pt, name, col, mk in [(True, "ImageNet预训练微调", "#2E7D32", "o"), (False, "随机初始化从零训练", "#D32F2F", "s")]:
        pts = {}
        for r in all_rec.values():
            if r.get("model") == "mobilenet_v3_small" and r.get("aug") == "basic" and r.get("pretrained") == pt:
                pts[r["per_class"]] = r["acc"] * 100
        xs_n = sorted(pts.keys())
        ys_n = [pts[k] for k in xs_n]
        ax1.plot(xs_n, ys_n, marker=mk, color=col, linewidth=1.6, ms=4.5, label=name)
        for xk, yk in zip(xs_n, ys_n):
            ax1.annotate(f"{yk:.1f}%", (xk, yk), textcoords="offset points",
                         xytext=(0, 5 if pt else -11), ha="center", fontsize=6.8, color=col)
    ax1.set_xscale("log")
    ax1.set_xticks([10, 30, 100, 300])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("每类训练样本数 (张/类)")
    ax1.set_ylabel("清晰测试集准确率 (%)")
    ax1.set_ylim(20, 105)
    ax1.set_title("(b) 小样本数据效率对比曲线", fontsize=8.8)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.3, loc="lower right")

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG, "fig_ablation_dataeff.png"), dpi=230)
    plt.close()


def draw_robust():
    e3 = J("exp3_robustness.json")
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.35), sharey=True)
    series = [
        ("mobilenet_v3_small_pt_none_n300_s0", "MBV3-无增强", "#757575", "--", "^"),
        ("mobilenet_v3_small_pt_basic_n300_s0", "MBV3-常规增强", "#1E88E5", "-", "o"),
        ("mobilenet_v3_small_pt_sensor_n300_s0", "MBV3-传感感知增强", "#2E7D32", "-", "s"),
        ("resnet18_pt_basic_n300_s0", "ResNet18-常规增强", "#8E24AA", ":", "d"),
    ]
    robust_summary = {}
    for tag, label, col, ls, mk in series:
        if tag not in e3:
            continue
        robust_summary[label] = {}
        for i, k in enumerate(KN):
            vals = [v * 100 for v in e3[tag][k]]
            ax[i].plot(range(6), vals, color=col, linestyle=ls, marker=mk, ms=3.5, linewidth=1.4, label=label)
            robust_summary[label][k] = vals
    for i, k in enumerate(KN):
        ax[i].set_title(KN[k], fontsize=8.2)
        ax[i].set_xlabel("退化等级")
        ax[i].set_xticks(range(6))
        ax[i].set_ylim(10, 103)
        ax[i].grid(alpha=0.3)
    ax[0].set_ylabel("测试准确率 (%)")
    ax[0].legend(fontsize=6.5, loc="lower left")
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG, "fig_robust.png"), dpi=230)
    plt.close()
    json.dump(robust_summary, open(os.path.join(RESULTS, "robust_summary.json"), "w"), indent=2, ensure_ascii=False)


def draw_gradcam():
    ckpt = os.path.join(RESULTS, "models", "mobilenet_v3_small_pt_sensor_n300_s0.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(RESULTS, "models", "mobilenet_v3_small_pt_basic_n300_s0.pt")
    m = build_model("mobilenet_v3_small", 10, pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    feats = {}
    layer = m.features[-1]
    layer.register_forward_hook(lambda mod, i, o: feats.__setitem__("a", o))
    layer.register_full_backward_hook(lambda mod, gi, go: feats.__setitem__("g", go[0]))

    def gradcam(im):
        x = EVAL_TF(Image.fromarray(im))[None]
        out = m(x)
        prob = torch.softmax(out, dim=1)[0]
        c = out.argmax(1).item()
        m.zero_grad()
        out[0, c].backward()
        w = feats["g"].mean((2, 3), keepdim=True)
        cam = F.relu((w * feats["a"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, (128, 128), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
        return cam / (cam.max() + 1e-8), c, float(prob[c].detach())

    pick = [0, 1, 2, 3, 4, 7]
    fig, ax = plt.subplots(2, 6, figsize=(7.4, 3.05))
    for j, c in enumerate(pick):
        im = XTE[np.where(YTE == c)[0][5]]
        cam, p, conf = gradcam(im)
        ax[0, j].imshow(im)
        ax[0, j].set_title(f"真实: {CN[c]}", fontsize=7.5, pad=3)
        ax[1, j].imshow(im)
        ax[1, j].imshow(cam, cmap="jet", alpha=0.45)
        ax[1, j].set_title(f"预测: {CN[p]} ({conf*100:.0f}%)", fontsize=7.2, pad=3)
        for a in ax[:, j]:
            a.axis("off")
    fig.subplots_adjust(hspace=0.26, wspace=0.08)
    plt.savefig(os.path.join(FIG, "fig_gradcam.png"), dpi=230, bbox_inches="tight", pad_inches=0.05)
    plt.close()


if __name__ == "__main__":
    draw_pipeline()
    draw_degrade()
    draw_curves_and_cm()
    draw_ablation_and_dataeff()
    draw_robust()
    draw_gradcam()
    print("All figures generated successfully.")
