# 面向田间植物视觉传感的番茄叶片病害轻量化识别与退化鲁棒性研究

> **深度学习课程设计（2026-秋季）项目代码库** — 专业方向：植物传感（Plant Sensing / AI for Science）

## 1. 项目简介

针对田间与温室**植物视觉传感节点**（边缘端无独立 GPU 算力受限，且面临**传感器读出噪声、风吹叶片失焦模糊、冠层遮阴低照度、无线窄带回传 JPEG 压缩伪影**等成像退化）的病害识别难题，本项目基于公开数据集 **PlantVillage** 的全部 **10 个番茄健康与病害类别**（共 4,963 张均衡评估图像，分辨率 `128×128`），开展了以下实验研究：

1. **多范式算法对比（Exp-1）**：对比传统手工颜色纹理特征 `HSV+HOG+SVM`、从零训练 4 层卷积网络 `SmallCNN`、以及基于 ImageNet 迁移微调的 `ResNet-18` 与轻量化 `MobileNetV3-Small`（精度、Macro-F1、参数量、CPU 单帧推理延迟、混淆矩阵）。
2. **核心模块消融与小样本数据效率（Exp-2）**：逐步验证 `ImageNet 预训练权重`、`常规几何/色彩增强` 与本文提出的 **`传感感知数据增强（Sensor-Aware Augmentation）`** 的独立贡献，并测试每类 `10 / 30 / 100 / 300` 张标注样本下的数据效率曲线。
3. **4 类 × 6 级田间视觉传感退化鲁棒性与可解释性（Exp-3）**：在 20 种未对齐传感退化工况下量化准确率衰减特性，并通过 **Grad-CAM** 热力图验证模型的植物病理学病斑定位合理性。

## 2. 目录结构

```text
plant-disease-dl/
├── src/
│   ├── prepare_data.py     # 从 PlantVillage 提取番茄 10 类并构建训练/验证/测试隔离划分
│   ├── common.py           # 数据加载、4 类传感退化物理仿真算子、网络结构与训练循环
│   ├── experiments.py      # Exp-1 模型对比、Exp-2 消融与数据效率、Exp-3 退化鲁棒性评测
│   ├── make_figures.py     # 生成报告全部可视化图表与 Grad-CAM 热力图
│   └── build_report.py     # 基于实测 JSON 自动排版生成 Word 与 PDF 技术报告
├── results/
│   ├── exp1_models.json    # 实验一定量结果与训练历史
│   ├── exp1_cm_mobilenet.json
│   ├── exp2_ablation.json  # 实验二消融与小样本数据效率结果
│   ├── exp3_robustness.json# 实验三 4 类 × 6 级退化鲁棒性结果
│   └── figures/            # 论文级高分辨率实验图表
├── report/
│   ├── 202020202-xxx.docx  # 课程设计技术报告（Word 可编辑版，4-6 页）
│   └── 202020202-xxx.pdf   # 课程设计技术报告（PDF 提交版）
└── README.md
```

## 3. 复现实验

```bash
pip install torch torchvision scikit-learn matplotlib python-docx pandas pyarrow

# 1. 下载 PlantVillage 数据并生成 128x128 番茄 10 类评测集
python3 src/prepare_data.py

# 2. 依次运行三组实验
cd src
python3 experiments.py exp1
python3 experiments.py exp2
python3 experiments.py exp3

# 3. 生成全部图表与技术报告
python3 make_figures.py
python3 build_report.py
```

## 4. 数据与开源工具出处声明

- **数据集**：PlantVillage（Mohanty et al., *Frontiers in Plant Science*, 2016），HuggingFace 镜像 `BrandonFors/Plant-Diseases-PlantVillage-Dataset`（CC0-1.0 协议）。
- **预训练模型与开源库**：PyTorch / Torchvision（`IMAGENET1K_V1` 预训练权重）、Scikit-learn、Matplotlib、python-docx。
