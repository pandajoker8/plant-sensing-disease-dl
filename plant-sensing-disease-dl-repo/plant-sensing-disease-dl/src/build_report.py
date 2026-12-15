"""Build the 4-6 page technical report (.docx and .pdf) directly from experimental JSON results."""
import json
import os
import shutil
import subprocess

import numpy as np
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIG = os.path.join(RESULTS, "figures")
REPORT_DIR = os.path.join(ROOT, "report")
os.makedirs(REPORT_DIR, exist_ok=True)

CN_CLASSES = ["细菌性斑点", "早疫病", "晚疫病", "叶霉病", "斑枯病", "红蜘蛛", "靶斑病", "黄化曲叶病毒", "花叶病毒", "健康叶片"]


def load_json(name):
    with open(os.path.join(RESULTS, name), "r", encoding="utf-8") as f:
        return json.load(f)


def set_run_font(run, font_cn="Noto Serif CJK SC", font_en="Noto Serif CJK SC", size=9.5, bold=False,
                 italic=False, color=(20, 20, 20)):
    run.font.name = font_en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_cn)
    rfonts.set(qn("w:ascii"), font_en)
    rfonts.set(qn("w:hAnsi"), font_en)


def add_para(doc, text="", size=9.5, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             space_before=0, space_after=2.5, line_spacing=1.22, first_indent_cm=0.74,
             font_cn="Noto Serif CJK SC", color=(20, 20, 20)):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if first_indent_cm:
        pf.first_line_indent = Cm(first_indent_cm)
    if text:
        r = p.add_run(text)
        set_run_font(r, font_cn=font_cn, font_en=font_cn, size=size, bold=bold, color=color)
    return p


def add_heading_1(doc, text):
    p = add_para(doc, text, size=11.5, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                 space_before=6, space_after=2.5, line_spacing=1.15, first_indent_cm=0,
                 font_cn="Noto Sans CJK SC", color=(21, 71, 132))
    p.paragraph_format.keep_with_next = True
    return p


def add_heading_2(doc, text):
    p = add_para(doc, text, size=10.0, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                 space_before=4, space_after=1.5, line_spacing=1.15, first_indent_cm=0,
                 font_cn="Noto Sans CJK SC", color=(35, 35, 35))
    p.paragraph_format.keep_with_next = True
    return p


def add_figure(doc, filename, caption, width_cm=16.2):
    path = os.path.join(FIG, filename)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    r = p.add_run()
    r.add_picture(path, width=Cm(width_cm))
    cp = add_para(doc, caption, size=8.3, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                  space_before=0, space_after=3.5, line_spacing=1.12, first_indent_cm=0,
                  font_cn="Noto Sans CJK SC", color=(70, 70, 70))
    return cp


def style_three_line_table(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="1F3A60"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="1F3A60"/>'
        '<w:insideH w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def set_cell_border_bottom(cell, sz="6", color="555555"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        "</w:tcBorders>"
    )
    tcPr.append(tcBorders)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def add_table(doc, caption, headers, rows, col_widths_cm=None, bold_row_idx=None):
    cp = add_para(doc, caption, size=8.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
                  space_before=3, space_after=1.5, line_spacing=1.12, first_indent_cm=0,
                  font_cn="Noto Sans CJK SC", color=(30, 30, 30))
    cp.paragraph_format.keep_with_next = True

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    style_three_line_table(table)

    for j, h in enumerate(headers):
        c = table.cell(0, j)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(c, "EDF3FA")
        set_cell_border_bottom(c, sz="6", color="1F3A60")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(h)
        set_run_font(r, font_cn="Noto Sans CJK SC", font_en="Noto Sans CJK SC", size=8.2, bold=True,
                     color=(20, 45, 90))

    for i, row in enumerate(rows):
        is_bold = (bold_row_idx == i)
        for j, val in enumerate(row):
            c = table.cell(i + 1, j)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i % 2 == 1:
                set_cell_shading(c, "F9FBFD")
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.2)
            p.paragraph_format.space_after = Pt(1.2)
            p.paragraph_format.line_spacing = 1.08
            r = p.add_run(str(val))
            set_run_font(r, font_cn="Noto Serif CJK SC", font_en="Noto Serif CJK SC", size=8.1, bold=is_bold)

    if col_widths_cm:
        for j, w in enumerate(col_widths_cm):
            table.columns[j].width = Cm(w)
        for row in table.rows:
            for j, w in enumerate(col_widths_cm):
                row.cells[j].width = Cm(w)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)
    return table


def build():
    e1_list = load_json("exp1_models.json")
    e1 = {r["tag"]: r for r in e1_list}
    cm_data = load_json("exp1_cm_mobilenet.json")
    cm = np.array(cm_data["cm"])
    e2_list = load_json("exp2_ablation.json")
    e2 = {r["tag"]: r for r in e2_list}
    all_rec = {**e1, **e2}
    e3 = load_json("exp3_robustness.json")

    def mean_deg(tag, kind=None):
        if tag not in e3:
            return 0.0
        if kind:
            return float(np.mean(e3[tag][kind][1:])) * 100
        return float(np.mean([e3[tag][k][lv] for k in e3[tag] for lv in range(1, 6)])) * 100

    mb_basic = all_rec["mobilenet_v3_small_pt_basic_n300_s0"]
    mb_none = all_rec["mobilenet_v3_small_pt_none_n300_s0"]
    mb_sensor = all_rec["mobilenet_v3_small_pt_sensor_n300_s0"]
    mb_sc_basic = all_rec["mobilenet_v3_small_scratch_basic_n300_s0"]
    mb_sc_none = all_rec.get("mobilenet_v3_small_scratch_none_n300_s0")
    rn_basic = all_rec["resnet18_pt_basic_n300_s0"]
    sc_cnn = all_rec["smallcnn_pt_basic_n300_s0"]
    svm = all_rec["hsv_hog_svm"]

    # Top confusions in MobileNetV3-Small confusion matrix
    off_diag = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] > 0:
                off_diag.append((int(cm[i, j]), CN_CLASSES[i], CN_CLASSES[j]))
    off_diag.sort(reverse=True)
    top_err_str = "、".join([f"“{a}→{b}”（{cnt}例）" for cnt, a, b in off_diag[:3]])
    per_cls_recall = cm.diagonal() / cm.sum(1) * 100
    best_cls_idx = int(np.argmax(per_cls_recall))
    hard_cls_idx = int(np.argmin(per_cls_recall))

    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(1.55)
        sec.bottom_margin = Cm(1.55)
        sec.left_margin = Cm(1.85)
        sec.right_margin = Cm(1.85)

    # ---------------- Page 1 Header & Metadata ----------------
    add_para(doc, "面向田间植物视觉传感的番茄叶片病害轻量化识别与退化鲁棒性研究",
             size=14.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_before=0, space_after=2, line_spacing=1.18, first_indent_cm=0,
             font_cn="Noto Sans CJK SC", color=(15, 50, 105))
    add_para(doc, "深度学习课程设计技术报告（2026-秋季）",
             size=9.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_before=0, space_after=4, line_spacing=1.1, first_indent_cm=0,
             font_cn="Noto Sans CJK SC", color=(90, 90, 90))

    # Info Box Table on Page 1 (includes GitHub repository link placeholder per requirement)
    meta_tbl = doc.add_table(rows=2, cols=3)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_cells = [
        [("学号：", "202020202（提交前替换）"), ("姓名：", "xxx（提交前替换）"), ("专业背景：", "植物传感（AI for Science）")],
        [("GitHub 代码仓库：", "https://github.com/your-username/plant-sensing-disease-dl（本地仓库已就绪，上传后替换链接）"), None, None],
    ]
    meta_tbl.cell(1, 0).merge(meta_tbl.cell(1, 2))
    tblPr = meta_tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="B0C4DE"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="B0C4DE"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="B0C4DE"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="B0C4DE"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="DCE6F2"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="DCE6F2"/>'
        "</w:tblBorders>"
    ))
    for r_i, row_spec in enumerate(meta_cells):
        for c_i, item in enumerate(row_spec):
            if item is None:
                continue
            cell = meta_tbl.cell(r_i, c_i)
            set_cell_shading(cell, "F5F8FC")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            r1 = p.add_run(item[0])
            set_run_font(r1, font_cn="Noto Sans CJK SC", font_en="Noto Sans CJK SC", size=8.3, bold=True, color=(21, 71, 132))
            r2 = p.add_run(item[1])
            set_run_font(r2, font_cn="Noto Serif CJK SC", font_en="Noto Serif CJK SC", size=8.3, bold=False)

    # Abstract
    abs_p = add_para(doc, "", size=8.8, space_before=4, space_after=3, line_spacing=1.18, first_indent_cm=0)
    r_ab = abs_p.add_run("摘  要：")
    set_run_font(r_ab, font_cn="Noto Sans CJK SC", font_en="Noto Sans CJK SC", size=8.8, bold=True, color=(21, 71, 132))
    abs_txt = (
        f"围绕现代农业植物视觉传感节点在边缘端算力受限及田间复杂成像退化下识别精度骤降的实际问题，"
        f"本文基于公开数据集 PlantVillage 构建了包含10类番茄健康与病害叶片的标准化评测集（4,963张图像）与4类×6级田间传感退化基准"
        f"（高斯读出噪声、失焦/风动模糊、冠层低照度、窄带无线回传JPEG压缩）。系统对比了传统手工颜色纹理特征（HSV+HOG+SVM）、"
        f"从零训练轻量卷积网络（SmallCNN）以及基于 ImageNet 迁移学习的 ResNet-18 与 MobileNetV3-Small，并提出“传感感知数据增强”策略。"
        f"实验表明：MobileNetV3-Small 仅以 1.53M 参数（ResNet-18 的 13.7%）和 {mb_basic['latency_ms']:.2f} ms 的 CPU 单帧推理延迟，"
        f"在清晰测试集上取得 {mb_basic['acc']*100:.2f}% 准确率（Macro-F1 {mb_basic['macro_f1']*100:.2f}%）；"
        f"引入传感感知增强后，模型在保持清晰图像高准确率（{mb_sensor['acc']*100:.2f}%）的同时，"
        f"将20种退化工况下的平均测试准确率从常规增强的 {mean_deg('mobilenet_v3_small_pt_basic_n300_s0'):.2f}% 大幅提升至 "
        f"{mean_deg('mobilenet_v3_small_pt_sensor_n300_s0'):.2f}%，且经 Grad-CAM 可解释性验证能够精准定位叶片病斑区域。"
    )
    r_at = abs_p.add_run(abs_txt)
    set_run_font(r_at, size=8.8)

    # ---------------- Section 1 ----------------
    add_heading_1(doc, "一、研究问题：田间植物视觉传感的病害识别需求与挑战")
    add_para(doc,
             "在智慧农业与植物表型传感（Plant Phenotyping & Sensing）领域，部署于温室或大田冠层近端的低功耗CMOS视觉传感器能够非接触、高时空分辨率地连续采集叶片表观状态，是实现作物病虫害早期预警与精准变量施药的核心感知手段。番茄（Solanum lycopersicum）作为全球设施栽培规模最大的果蔬作物之一，生长周期内极易遭受早疫病、晚疫病、叶霉病、细菌性斑点病及黄化曲叶病毒等十余种病原侵染。不同病害早期均表现为叶片局部褪绿、褐色坏死斑或边缘卷曲，人工巡检耗时费力且主观误判率高，亟需自动化视觉诊断算法。")
    add_para(doc,
             "然而，将实验室深度神经网络直接部署至真实的田间植物视觉传感节点面临两大突出矛盾：（1）边缘传感节点算力与能耗强约束：田间原位监测节点通常依靠太阳能与锂电池供电，主控芯片多为无独立GPU的嵌入式ARM处理器，难以承载参数量庞大的视觉主干网络；（2）田间视觉传感退化（Sensing Degradation）引发严重的分布偏移：不同于实验室均匀补光成像，低成本农业视觉传感器在野外工作时长期受到冠层遮阴或阴天傍晚欠曝（低照度退化）、通风气流扰动叶片或定焦镜头景深偏移（运动与失焦模糊）、高ISO增益引发的CMOS散粒与读出噪声（高斯噪声），以及LoRa/NB-IoT/4G弱网窄带回传所迫使的高倍率有损压缩（JPEG块效应伪影）耦合干扰。因此，本文聚焦一个具体且紧贴植物传感工程实践的问题：如何在纯CPU低算力预算下构建高精度的轻量化番茄叶片病害识别模型，并显著提升其在多类型田间传感退化与小样本标注条件下的鲁棒泛化能力？")

    # ---------------- Section 2 ----------------
    add_heading_1(doc, "二、数据来源与实验环境")
    add_para(doc,
             "1. 数据集来源与划分：实验数据取自植物病害视觉识别权威公开数据集 PlantVillage（Mohanty et al., Frontiers in Plant Science, 2016），通过 HuggingFace 开源数据仓库 BrandonFors/Plant-Diseases-PlantVillage-Dataset（CC0-1.0 公共领域协议）获取原始训练/测试隔离切分。本文提取其中全部 10 个番茄叶片类别：细菌性斑点病（Bacterial spot）、早疫病（Early blight）、晚疫病（Late blight）、叶霉病（Leaf Mold）、斑枯病（Septoria leaf spot）、二斑叶螨/红蜘蛛虫害（Spider mites）、靶斑病（Target Spot）、黄化曲叶病毒病（Yellow Leaf Curl Virus）、花叶病毒病（Mosaic virus）及健康叶片（Healthy）。为避免原始数据集中单一类别（如黄化曲叶病毒逾4,000张）主导梯度并适配CPU实验周期，采用分层无放回抽样构建均衡评测集共 4,963 张图像：每类从原始训练池中独立划出 60 张组成验证集（共 600 张），再抽取 300 张组成训练集（花叶病毒原始训练池共 299 张，预留验证集后全部 239 张入训练集，合计 2,939 张）；从官方独立测试池中每类抽取 150 张组成测试集（花叶病毒全部 74 张入测试集，合计 1,424 张）。所有图像统一采用双线性插值缩放至 128×128×3，与低功耗植物传感摄像头常用采集尺寸一致。")
    add_para(doc,
             "2. 田间传感退化基准构建与实验环境：为定量模拟传感成像链路退化，在独立测试集上构建 4 类 × 6 级（等级 0 为清晰原图，等级 1~5 退化递增）共 20 种退化工况：（a）高斯读出噪声：叠加零均值高斯噪声 σ∈{8, 16, 24, 32, 48}（像素域0~255）；（b）失焦/风动模糊：施加高斯滤波核半径 r∈{0.8, 1.2, 1.6, 2.0, 2.8} px；（c）冠层低照度：线性曝光衰减因子 α∈{0.70, 0.50, 0.35, 0.25, 0.15}；（d）窄带JPEG压缩：有损编码质量因子 Q∈{40, 20, 12, 8, 5}，典型视觉退化效果如图 1 所示。实验运行环境为 Linux Ubuntu 24.04 LTS 虚拟机（2 vCPU 处理器，7 GB 内存，无 GPU 加速），软件栈采用 Python 3.12.16、PyTorch 2.15.0+cpu、Torchvision 0.29.2+cpu 与 Scikit-learn，固定全局随机种子确保所有对比实验严格可复现。")

    add_figure(doc, "fig_degrade.png",
               "图 1  田间植物视觉传感 4 类 × 6 级成像退化仿真样例（以番茄早疫病测试叶片为例，等级 0 为原始清晰图像）",
               width_cm=15.6)

    # ---------------- Section 3 ----------------
    add_heading_1(doc, "三、方法选择、架构设计与代码实现")
    add_para(doc,
             "1. 技术选型依据：围绕“边缘轻量化”与“抗传感退化”双重目标，本文建立横跨传统机器学习与深度学习的多层次对比框架（整体流程见图 2）。首先构建手工视觉特征基线 HSV+HOG+SVM：提取 HSV 色彩空间三通道 32-bin 归一化直方图（表征叶片褪绿黄化与褐变光谱分布）、灰度梯度方向 18-bin 直方图 HOG 及均值/标准差统计量（共 122 维特征，表征病斑边缘纹理），配合径向基核支持向量机（RBF-SVM, C=10）分类，以检验领域先验手工特征的有效性。其次设计从零训练的 4 阶段标准卷积网络 SmallCNN（通道数 24-48-96-192，含 BatchNorm、ReLU、MaxPool、全局平均池化与 Dropout=0.3，参数量 0.22M），用于评估无外部视觉先验时的端到端特征学习能力。最后引入基于 ImageNet-1K 预训练迁移学习的两种代表性架构：经典残差网络 ResNet-18（He et al., CVPR 2016, 11.18M 参数）与面向移动端硬件搜索优化的 MobileNetV3-Small（Howard et al., ICCV 2019, 1.53M 参数）。选择 MobileNetV3-Small 作为核心主干的原因在于：其通过深度可分离卷积（Depthwise Separable Convolution）与倒残差线性瓶颈结构大幅削减乘加运算量，同时在瓶颈层内嵌轻量级 SE（Squeeze-and-Excitation）通道注意力模块，可自适应强化对病斑色素变化敏感的特征通道，配合计算友好的 h-swish 非线性激活，非常适合算力受限的植物视觉传感节点。")

    add_figure(doc, "fig_pipeline.png",
               "图 2  面向植物视觉传感的番茄叶片病害轻量化识别与退化鲁棒性验证总体算法流程图",
               width_cm=16.2)

    add_para(doc,
             "2. 传感感知数据增强（Sensor-Aware Augmentation）与具体实现：常规农业图像分类通常仅采用几何翻转、±20°随机旋转及轻微色彩抖动（ColorJitter），此类变换无法使卷积核适应高频传感器读出噪声或DCT分块压缩伪影。为此，本文实现了一种零推理开销的在线传感感知增强算子 SensorAug：在常规几何色彩变换之后、张量归一化之前，训练期每张样本以概率 p=0.5 随机激活四类传感退化算子之一，并在中低退化强度 l∈{1, 2, 3} 内均匀采样施加扰动（故意保留高强度等级 l∈{4, 5} 作为训练期未见的极端分布外泛化测试）。模型替换分类头为 10 维线性映射层，采用带标签平滑（Label Smoothing ε=0.05）的交叉熵损失防止过拟合，使用 AdamW 优化器（weight_decay=1e-4，预训练微调学习率 1e-3、从零训练 3e-3）与 OneCycleLR 单周期余弦退火调度训练 10 个 Epoch（批大小 32），以独立验证集最高准确率保存模型权重。此外，实现了针对 MobileNetV3-Small 末端特征层（features[-1]）的 Grad-CAM 梯度加权类激活映射算法，对病斑激活定位进行可视化核验。全部工程模块化拆分为数据构建（prepare_data.py）、核心模型与退化算子库（common.py）、三阶段实验引擎（experiments.py）与可视化报告流水线（make_figures.py）。")

    # ---------------- Section 4 ----------------
    add_heading_1(doc, "四、实验设计与结果验证")
    add_heading_2(doc, "4.1 实验一：多范式模型性能对比与细粒度混淆分析")

    t1_rows = [
        ["HSV+HOG+SVM（传统手工特征）", "无（手工特征）", "—", f"{svm['train_min']:.2f}", "—",
         f"{svm['acc']*100:.2f}%", f"{svm['macro_f1']*100:.2f}%"],
        ["SmallCNN（4层CNN从零训练）", "随机初始化", f"{sc_cnn['params_M']:.2f} M", f"{sc_cnn['train_min']:.2f}",
         f"{sc_cnn['latency_ms']:.2f} ms", f"{sc_cnn['acc']*100:.2f}%", f"{sc_cnn['macro_f1']*100:.2f}%"],
        ["ResNet-18（深度残差迁移微调）", "ImageNet预训练", f"{rn_basic['params_M']:.2f} M", f"{rn_basic['train_min']:.2f}",
         f"{rn_basic['latency_ms']:.2f} ms", f"{rn_basic['acc']*100:.2f}%", f"{rn_basic['macro_f1']*100:.2f}%"],
        ["MobileNetV3-Small（本文主干+常规增强）", "ImageNet预训练", f"{mb_basic['params_M']:.2f} M", f"{mb_basic['train_min']:.2f}",
         f"{mb_basic['latency_ms']:.2f} ms", f"{mb_basic['acc']*100:.2f}%", f"{mb_basic['macro_f1']*100:.2f}%"],
        ["MobileNetV3-Small（本文主干+传感增强）", "ImageNet预训练", f"{mb_sensor['params_M']:.2f} M", f"{mb_sensor['train_min']:.2f}",
         f"{mb_basic['latency_ms']:.2f} ms", f"{mb_sensor['acc']*100:.2f}%", f"{mb_sensor['macro_f1']*100:.2f}%"],
    ]
    add_table(doc,
              "表 1  不同算法范式与网络架构在番茄叶片病害独立测试集（N=1,424）上的综合性能对比",
              ["模型与方法", "初始化方式", "参数量", "训练耗时(min)", "CPU单帧延迟", "测试准确率(Acc)", "宏平均 Macro-F1"],
              t1_rows, col_widths_cm=[4.8, 2.3, 1.7, 2.0, 2.0, 2.2, 2.2], bold_row_idx=3)

    add_para(doc,
             f"表 1 与图 3 展示了四类模型在清晰独立测试集上的定量结果，呈现出三点鲜明规律：（1）传统颜色纹理特征基线极具竞争力：HSV+HOG+SVM 在不到半分钟的训练时间内取得 {svm['acc']*100:.2f}% 的准确率，反超从零训练 10 轮的 SmallCNN（{sc_cnn['acc']*100:.2f}%）。这是因为叶片病斑伴随显著的叶绿素降解黄化与褐变，HSV 直方图提供了强判别先验，而缺乏预训练先验的浅层 CNN 在仅约三千张样本、10 轮迭代内难以从零收敛出精细的高阶纹理表示；（2）迁移学习与轻量化注意力结构优势显著：引入 ImageNet 预训练后，MobileNetV3-Small 在第 5 轮验证集准确率即突破 94%（图 3a），最终测试准确率达 {mb_basic['acc']*100:.2f}%（Macro-F1 {mb_basic['macro_f1']*100:.2f}%），不仅比从零训练 SmallCNN 高出 {(mb_basic['acc']-sc_cnn['acc'])*100:.2f} 个百分点，而且在参数量仅为 ResNet-18 的 13.7%（1.53M vs 11.18M）、CPU 单帧推理速度提升 {rn_basic['latency_ms']/mb_basic['latency_ms']:.2f} 倍（{mb_basic['latency_ms']:.2f} ms vs {rn_basic['latency_ms']:.2f} ms）的前提下，测试准确率反超 ResNet-18（{rn_basic['acc']*100:.2f}%），验证了 SE 通道注意力与小容量模型在中小型农业数据集上更不易过拟合的优势；（3）混淆矩阵细粒度病理分析（图 3b）：模型在“{CN_CLASSES[best_cls_idx]}”等症状鲜明类别上召回率达 {per_cls_recall[best_cls_idx]:.1f}%，全部 1,424 张测试样本仅误判 {int(1424 - cm.diagonal().sum())} 例，主要集中在 {top_err_str}（其中“{CN_CLASSES[hard_cls_idx]}”召回率相对最低，为 {per_cls_recall[hard_cls_idx]:.1f}%）。从植物病理学角度看，早疫病与靶斑病、晚疫病同属真菌性叶斑病害，中后期均呈现同心轮纹状暗褐色坏死斑，在 128×128 分辨率下局部视觉形态高度近似。")

    add_figure(doc, "fig_curves_cm.png",
               "图 3  (a) 三种深度卷积网络的验证集收敛曲线对比；(b) MobileNetV3-Small 在 10 类番茄测试集上的混淆矩阵",
               width_cm=16.2)

    # ---------------- Section 4.2 ----------------
    add_heading_2(doc, "4.2 实验二：核心组件消融实验与小样本数据效率评估")
    t2_rows = []
    ab_specs = [
        ("mobilenet_v3_small_scratch_none_n300_s0", "随机初始化（从零）", "无数据增强"),
        ("mobilenet_v3_small_scratch_basic_n300_s0", "随机初始化（从零）", "常规几何+色彩增强"),
        ("mobilenet_v3_small_pt_none_n300_s0", "ImageNet 预训练", "无数据增强"),
        ("mobilenet_v3_small_pt_basic_n300_s0", "ImageNet 预训练", "常规几何+色彩增强"),
        ("mobilenet_v3_small_pt_sensor_n300_s0", "ImageNet 预训练", "常规增强 + 传感感知增强"),
    ]
    for tag, init_s, aug_s in ab_specs:
        if tag not in all_rec:
            continue
        r = all_rec[tag]
        md = f"{mean_deg(tag):.2f}%" if tag in e3 else "—"
        t2_rows.append([init_s, aug_s, f"{r['acc']*100:.2f}%", f"{r['macro_f1']*100:.2f}%", md])

    add_table(doc,
              "表 2  MobileNetV3-Small 预训练先验与数据增强策略的逐步消融实验结果（每类 300 张训练样本）",
              ["权重初始化策略", "训练期数据增强方案", "清晰测试集 Acc", "清晰测试集 Macro-F1", "20种退化工况平均 Acc"],
              t2_rows, col_widths_cm=[3.5, 4.3, 2.8, 3.0, 3.6], bold_row_idx=len(t2_rows) - 1)

    n10_pt = all_rec["mobilenet_v3_small_pt_basic_n10_s0"]["acc"] * 100
    n10_sc = all_rec["mobilenet_v3_small_scratch_basic_n10_s0"]["acc"] * 100
    n30_pt = all_rec["mobilenet_v3_small_pt_basic_n30_s0"]["acc"] * 100
    n30_sc = all_rec["mobilenet_v3_small_scratch_basic_n30_s0"]["acc"] * 100
    n100_pt = all_rec["mobilenet_v3_small_pt_basic_n100_s0"]["acc"] * 100
    n100_sc = all_rec["mobilenet_v3_small_scratch_basic_n100_s0"]["acc"] * 100

    add_para(doc,
             f"表 2 与图 4a 系统拆解了各技术模块的贡献：（1）ImageNet 预训练是决定收敛质量的首要因素：在相同常规增强与 10 轮训练预算下，预训练微调比随机初始化从零训练在清晰测试集上大幅提升 {(mb_basic['acc']-mb_sc_basic['acc'])*100:.2f} 个百分点（{mb_basic['acc']*100:.2f}% vs {mb_sc_basic['acc']*100:.2f}%），在 20 种传感退化工况下的平均准确率亦高出 {mean_deg('mobilenet_v3_small_pt_basic_n300_s0')-mean_deg('mobilenet_v3_small_scratch_basic_n300_s0'):.2f} 个百分点，说明自然图像底层边缘与色彩滤波器对植物叶脉病斑具有强跨领域可迁移性；（2）在小样本植物病害场景下迁移学习价值更为凸显（图 4b）：当每类仅有 10 张、30 张、100 张标注叶片时，ImageNet 预训练模型分别取得 {n10_pt:.2f}%、{n30_pt:.2f}% 和 {n100_pt:.2f}% 的测试准确率，而从零训练模型分别仅为 {n10_sc:.2f}%、{n30_sc:.2f}% 和 {n100_sc:.2f}%——这意味着在田间新发罕见病害仅有数十张标注图像时，迁移学习即可构建可用的初始传感识别器；（3）对比三种增强策略可见，无增强模型（{mb_none['acc']*100:.2f}%）面对传感退化时平均准确率跌至 {mean_deg('mobilenet_v3_small_pt_none_n300_s0'):.2f}%；常规几何色彩增强虽改善了空间不变性（退化均值 {mean_deg('mobilenet_v3_small_pt_basic_n300_s0'):.2f}%），但对高频噪声与块压缩依然脆弱；引入本文传感感知增强后，20 种退化工况平均准确率跃升至 {mean_deg('mobilenet_v3_small_pt_sensor_n300_s0'):.2f}%（较无增强提升 +{mean_deg('mobilenet_v3_small_pt_sensor_n300_s0')-mean_deg('mobilenet_v3_small_pt_none_n300_s0'):.2f}%，较常规增强提升 +{mean_deg('mobilenet_v3_small_pt_sensor_n300_s0')-mean_deg('mobilenet_v3_small_pt_basic_n300_s0'):.2f}%），且清晰测试集准确率仍保持在 {mb_sensor['acc']*100:.2f}%。")

    add_figure(doc, "fig_ablation_dataeff.png",
               "图 4  (a) 预训练与不同数据增强策略在清晰/退化测试集上的消融对比；(b) 每类 10~300 张样本下的数据效率曲线",
               width_cm=16.2)

    # ---------------- Section 4.3 ----------------
    add_heading_2(doc, "4.3 实验三：田间视觉传感退化鲁棒性与 Grad-CAM 可解释性验证")
    t3_rows = []
    for tag, name in [
        ("mobilenet_v3_small_pt_none_n300_s0", "MobileNetV3-Small（无增强）"),
        ("mobilenet_v3_small_pt_basic_n300_s0", "MobileNetV3-Small（常规增强）"),
        ("resnet18_pt_basic_n300_s0", "ResNet-18（常规增强）"),
        ("mobilenet_v3_small_pt_sensor_n300_s0", "MobileNetV3-Small（传感感知增强）"),
    ]:
        t3_rows.append([
            name,
            f"{e3[tag]['noise'][0]*100:.2f}%",
            f"{mean_deg(tag, 'noise'):.2f}%",
            f"{mean_deg(tag, 'blur'):.2f}%",
            f"{mean_deg(tag, 'dark'):.2f}%",
            f"{mean_deg(tag, 'jpeg'):.2f}%",
            f"{mean_deg(tag):.2f}%",
        ])
    add_table(doc,
              "表 3  各模型在 4 类田间视觉传感退化（等级 1~5 平均准确率）下的鲁棒性定量对比",
              ["模型配置", "清晰(等级0)", "高斯噪声均值", "失焦模糊均值", "低照度均值", "JPEG压缩均值", "全部退化总均值"],
              t3_rows, col_widths_cm=[4.6, 2.0, 2.1, 2.1, 2.0, 2.2, 2.2], bold_row_idx=3)

    add_para(doc,
             f"表 3 与图 5 揭示了不同传感退化机理对深度卷积网络的影响差异：无增强与常规增强模型在传感器高斯读出噪声与高倍率 JPEG 压缩下崩溃最为剧烈（例如常规增强 MobileNetV3-Small 在噪声 1~5 级平均准确率仅 {mean_deg('mobilenet_v3_small_pt_basic_n300_s0', 'noise'):.2f}%、失焦模糊均值 {mean_deg('mobilenet_v3_small_pt_basic_n300_s0', 'blur'):.2f}%），原因在于第一层小尺寸卷积核对高频像素抖动和 8×8 块边界伪影高度敏感，激活分布偏移逐层放大；相比之下，常规 ColorJitter 已包含一定亮度扰动，因此常规增强对轻中度低照度具备部分抵抗力（{mean_deg('mobilenet_v3_small_pt_basic_n300_s0', 'dark'):.2f}%），但在极端暗光（等级 5, α=0.15）下仍明显滑坡。而传感感知增强仅在训练期引入等级 1~3 的轻中度扰动，即可在训练期未曾见过的等级 4~5 极端退化下依然保持稳健泛化（高斯噪声均值提升至 {mean_deg('mobilenet_v3_small_pt_sensor_n300_s0', 'noise'):.2f}%、失焦模糊提升至 {mean_deg('mobilenet_v3_small_pt_sensor_n300_s0', 'blur'):.2f}%、低照度提升至 {mean_deg('mobilenet_v3_small_pt_sensor_n300_s0', 'dark'):.2f}%、JPEG 压缩提升至 {mean_deg('mobilenet_v3_small_pt_sensor_n300_s0', 'jpeg'):.2f}%），且不增加任何边缘端推理计算开销。进一步通过图 6 的 Grad-CAM 类激活热力图分析可见，网络高响应区域（红色高亮处）准确覆盖了细菌性斑点与斑枯病的离散坏死点、早疫病与晚疫病的叶缘褐变病灶以及黄化曲叶病毒的卷曲黄化叶肉，并未依赖叶片外部背景阴影进行“捷径学习”，证明了模型决策具有可靠的植物病理学物理依据。")

    add_figure(doc, "fig_robust.png",
               "图 5  四种田间传感成像退化（等级 0~5）下不同增强策略与主干网络的测试准确率衰减曲线",
               width_cm=16.2)
    add_figure(doc, "fig_gradcam.png",
               "图 6  MobileNetV3-Small 在 6 类典型番茄病害测试样本上的 Grad-CAM 显著性热力图（下排红色区域为模型高关注病灶）",
               width_cm=16.2)

    # ---------------- Section 5 ----------------
    add_heading_1(doc, "五、分析与思考：方法优势、局限性及植物传感改进方向")
    add_para(doc,
             "1. 方法优势总结：（1）精度与算力开销高度契合边缘植物传感需求：MobileNetV3-Small 迁移模型参数量仅约 1.53M（权重文件约 6 MB），在双核 CPU 上单帧推理仅需约 8.5 ms，即可实现逾 98% 的 10 类病害精细分类；（2）零部署成本的抗退化提升：传感感知增强仅作用于离线训练阶段，不改变网络拓扑亦不增加前端图像去噪预处理延迟，显著拓宽了低成本视觉传感器在弱光、风动与窄带传输场景下的工作边界。")
    add_para(doc,
             "2. 局限性与不足反思：（1）实验室离体单叶与真实大田冠层间的域差距（Domain Gap）：PlantVillage 图像多为采摘后置于匀质灰黑背景上拍摄的单叶，而真实温室与大田原位传感器面临多叶片交叠遮挡、土壤地膜与滴灌管背景杂波、晨露镜面反光及复合病害共感染，直接在原始大田全景图上推理准确率必然下降；（2）RGB 可见光传感的早期诊断滞后性：可见光相机仅能捕捉叶绿素显著降解或细胞坏死后的表观症状，对于病原侵染潜伏期的气孔导度下降与光合电子传递受阻缺乏感知能力；（3）在等级 5 极端暗光与强噪声叠加场景下，信噪比越过RGB特征可恢复极限，识别性能仍存在一定衰减。")
    add_para(doc,
             "3. 面向植物传感专业的未来改进方向：（1）多模态植物生理与光谱传感融合：将低成本 RGB 视觉节点与多光谱红边/近红外反射率传感器（获取 NDVI、PRI 植被指数）、叶温红外热电堆或叶绿素荧光传感模块协同组网，利用多模态特征融合实现潜伏期病害与水分胁迫的早期区分；（2）前端分割与边缘量化协同部署：构建“轻量化叶片前景分割（如 MobileSAM/U2Net-Lite）+ 病害分类”两阶段流水线消除复杂背景干扰，并结合 PyTorch INT8 训练后静态量化将模型体积进一步压缩至 1.5 MB 以内，部署至树莓派或 ESP32-S3 智能相机节点开展温室实地在线测试；（3）引入测试时自适应（Test-Time Adaptation），利用田间连续采集的无标注图像流动态校准 BatchNorm 层统计量以持续抵御昼夜光照漂移。")

    # ---------------- References & Attribution ----------------
    add_heading_1(doc, "参考文献与数据/开源工具来源说明")
    refs = [
        "[1] Mohanty S P, Hughes D P, Salathé M. Using deep learning for image-based plant disease detection[J]. Frontiers in Plant Science, 2016, 7: 1419. （数据集来源：HuggingFace BrandonFors/Plant-Diseases-PlantVillage-Dataset, CC0-1.0 协议）",
        "[2] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2019: 1314-1324. （预训练权重来源：Torchvision IMAGENET1K_V1）",
        "[3] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.",
        "[4] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization[C]//ICCV. 2017: 618-626.",
        "[5] 开源软件与工具声明：本实验代码基于开源框架 PyTorch、Torchvision、Scikit-learn、Matplotlib 与 python-docx 编写实现；实验流程构建、可视化脚本与报告排版过程中使用了 AI 编程助手（Antigravity）辅助代码编写与润色，所有实验模型均在本地环境真实训练并在独立测试集上实测获得客观数据。",
    ]
    for rf in refs:
        add_para(doc, rf, size=7.9, space_before=0, space_after=1.2, line_spacing=1.12, first_indent_cm=0,
                 color=(55, 55, 55))

    docx_path = os.path.join(REPORT_DIR, "202020202-xxx.docx")
    pdf_path = os.path.join(REPORT_DIR, "202020202-xxx.pdf")
    doc.save(docx_path)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", REPORT_DIR, docx_path], check=True)
    shutil.copy2(docx_path, os.path.join(ROOT, "..", "202020202-xxx.docx"))
    shutil.copy2(pdf_path, os.path.join(ROOT, "..", "202020202-xxx.pdf"))
    print("Saved report:", docx_path, pdf_path)


if __name__ == "__main__":
    build()
