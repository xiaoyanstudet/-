#!/usr/bin/env python3
import copy
import html
import os
import re
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "presentation" / "video_processing_report.pptx"
OUT = ROOT / "outputs" / "ppt_report_build" / "video_processing_report_edited.pptx"

IMAGES = {
    "type": ROOT / "results" / "figures" / "accuracy_by_type.png",
    "resolution": ROOT / "results" / "figures" / "accuracy_by_resolution.png",
    "cumulative": ROOT / "results" / "figures" / "cumulative_accuracy.png",
    "distance": ROOT / "results" / "figures" / "distance_histogram.png",
    "scatter": ROOT / "results" / "figures" / "scale_correction_scatter.png",
}

P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"

ET.register_namespace("p", P)
ET.register_namespace("a", A)
ET.register_namespace("r", R)

EMU = 914400
W = 20 * EMU
H = 11.25 * EMU

NAVY = "1D3F78"
BLUE = "2F80ED"
SKY = "EAF4FF"
CYAN = "34B6E4"
GREEN = "19A974"
RED = "E25C5C"
TEXT = "26364D"
MUTED = "64748B"
LIGHT = "F6FAFF"
LINE = "BFD7F5"


def q(ns, name):
    return f"{{{ns}}}{name}"


def emu(v):
    return int(round(v * EMU))


def node(ns, tag, attrs=None, children=None, text=None):
    e = ET.Element(q(ns, tag), attrs or {})
    if text is not None:
        e.text = text
    for child in children or []:
        e.append(child)
    return e


def srgb(color):
    return node(A, "srgbClr", {"val": color})


def solid_fill(color):
    return node(A, "solidFill", children=[srgb(color)])


def no_fill():
    return node(A, "noFill")


def line(color=LINE, width=12700):
    return node(A, "ln", {"w": str(width)}, [solid_fill(color)])


def xfrm(x, y, w, h):
    return node(A, "xfrm", children=[
        node(A, "off", {"x": str(emu(x)), "y": str(emu(y))}),
        node(A, "ext", {"cx": str(emu(w)), "cy": str(emu(h))}),
    ])


def prst_geom(kind="rect"):
    return node(A, "prstGeom", {"prst": kind}, [node(A, "avLst")])


def run(text, size=18, color=TEXT, bold=False, font="Microsoft YaHei"):
    rpr = node(A, "rPr", {"lang": "zh-CN", "sz": str(int(size * 100))})
    if bold:
        rpr.set("b", "1")
    rpr.append(solid_fill(color))
    rpr.append(node(A, "latin", {"typeface": font}))
    rpr.append(node(A, "ea", {"typeface": font}))
    rr = node(A, "r")
    rr.append(rpr)
    rr.append(node(A, "t", text=text))
    return rr


def paragraph(text="", size=18, color=TEXT, bold=False, align="l", font="Microsoft YaHei"):
    p = node(A, "p")
    p.append(node(A, "pPr", {"algn": align}))
    if text:
        p.append(run(text, size=size, color=color, bold=bold, font=font))
    p.append(node(A, "endParaRPr", {"lang": "zh-CN", "sz": str(int(size * 100))}))
    return p


def text_shape(shape_id, name, x, y, w, h, paragraphs, fill=None, outline=None, radius="roundRect", margin=0.12, anchor="t"):
    sp = node(P, "sp")
    nv = node(P, "nvSpPr", children=[
        node(P, "cNvPr", {"id": str(shape_id), "name": name}),
        node(P, "cNvSpPr"),
        node(P, "nvPr"),
    ])
    sppr = node(P, "spPr", children=[xfrm(x, y, w, h), prst_geom(radius)])
    if fill:
        sppr.append(solid_fill(fill))
    else:
        sppr.append(no_fill())
    if outline:
        sppr.append(line(outline, 12700))
    else:
        sppr.append(node(A, "ln", children=[no_fill()]))
    body = node(A, "bodyPr", {
        "wrap": "square",
        "lIns": str(emu(margin)),
        "rIns": str(emu(margin)),
        "tIns": str(emu(margin)),
        "bIns": str(emu(margin)),
        "anchor": anchor,
    })
    tx = node(P, "txBody", children=[body, node(A, "lstStyle")])
    for p in paragraphs:
        tx.append(p)
    sp.extend([nv, sppr, tx])
    return sp


def rect_shape(shape_id, name, x, y, w, h, fill, outline=None, radius="rect"):
    sp = node(P, "sp")
    sp.append(node(P, "nvSpPr", children=[
        node(P, "cNvPr", {"id": str(shape_id), "name": name}),
        node(P, "cNvSpPr"),
        node(P, "nvPr"),
    ]))
    sppr = node(P, "spPr", children=[xfrm(x, y, w, h), prst_geom(radius), solid_fill(fill)])
    sppr.append(line(outline, 9000) if outline else node(A, "ln", children=[no_fill()]))
    sp.append(sppr)
    return sp


def line_shape(shape_id, name, x1, y1, x2, y2, color=BLUE, width=19050):
    sp = node(P, "sp")
    sp.append(node(P, "nvSpPr", children=[
        node(P, "cNvPr", {"id": str(shape_id), "name": name}),
        node(P, "cNvSpPr"),
        node(P, "nvPr"),
    ]))
    sp.append(node(P, "spPr", children=[
        node(A, "xfrm", children=[
            node(A, "off", {"x": str(emu(x1)), "y": str(emu(y1))}),
            node(A, "ext", {"cx": str(emu(x2 - x1)), "cy": str(emu(y2 - y1))}),
        ]),
        prst_geom("line"),
        line(color, width),
    ]))
    return sp


def picture_shape(shape_id, name, rel_id, x, y, w, h):
    pic = node(P, "pic")
    pic.append(node(P, "nvPicPr", children=[
        node(P, "cNvPr", {"id": str(shape_id), "name": name}),
        node(P, "cNvPicPr", children=[node(A, "picLocks", {"noChangeAspect": "1"})]),
        node(P, "nvPr"),
    ]))
    pic.append(node(P, "blipFill", children=[
        node(A, "blip", {q(R, "embed"): rel_id}),
        node(A, "stretch", children=[node(A, "fillRect")]),
    ]))
    pic.append(node(P, "spPr", children=[xfrm(x, y, w, h), prst_geom("rect")]))
    return pic


class SlideBuilder:
    def __init__(self, index, title):
        self.index = index
        self.title = title
        self.items = []
        self.next_id = 20

    def sid(self):
        self.next_id += 1
        return self.next_id

    def add(self, item):
        self.items.append(item)

    def header(self, section=None):
        self.add(rect_shape(self.sid(), "top accent", 0, 0, 20, 0.18, NAVY))
        self.add(rect_shape(self.sid(), "left accent", 0, 0.18, 0.14, 11.07, BLUE))
        self.add(text_shape(self.sid(), "page number", 0.85, 0.56, 1.0, 0.5, [
            paragraph(f"{self.index:02d}", 19, BLUE, True, align="c")
        ], fill=SKY, outline=LINE, radius="roundRect", margin=0.02, anchor="ctr"))
        self.add(text_shape(self.sid(), "title", 2.0, 0.52, 14.8, 0.72, [
            paragraph(self.title, 28, NAVY, True)
        ], margin=0.02))
        if section:
            self.add(text_shape(self.sid(), "section", 16.8, 0.61, 2.1, 0.42, [
                paragraph(section, 11, MUTED, False, align="r")
            ], margin=0.02))
        self.add(line_shape(self.sid(), "title rule", 2.0, 1.33, 18.7, 1.33, LINE, 12700))

    def footer(self):
        self.add(text_shape(self.sid(), "footer", 15.8, 10.65, 3.3, 0.3, [
            paragraph("GUI Grounding Experiment", 10, MUTED, False, align="r")
        ], margin=0.01))


def bullet_list(items, size=17, color=TEXT):
    return [paragraph(f"• {item}", size, color) for item in items]


def metric_card(sb, x, y, w, h, value, label, color=BLUE):
    sb.add(text_shape(sb.sid(), label, x, y, w, h, [
        paragraph(value, 31, color, True, align="c"),
        paragraph(label, 12, MUTED, False, align="c"),
    ], fill="FFFFFF", outline=LINE, radius="roundRect", margin=0.08, anchor="ctr"))


def make_slide_xml(builder, images):
    sld = node(P, "sld")
    csld = node(P, "cSld")
    bg = node(P, "bg", children=[node(P, "bgPr", children=[solid_fill("FFFFFF"), node(A, "effectLst")])])
    sp_tree = node(P, "spTree", children=[
        node(P, "nvGrpSpPr", children=[
            node(P, "cNvPr", {"id": "1", "name": ""}),
            node(P, "cNvGrpSpPr"),
            node(P, "nvPr"),
        ]),
        node(P, "grpSpPr", children=[node(A, "xfrm", children=[
            node(A, "off", {"x": "0", "y": "0"}),
            node(A, "ext", {"cx": "0", "cy": "0"}),
            node(A, "chOff", {"x": "0", "y": "0"}),
            node(A, "chExt", {"cx": "0", "cy": "0"}),
        ])]),
    ])
    for item in builder.items:
        sp_tree.append(item)
    csld.extend([bg, sp_tree])
    sld.append(csld)
    sld.append(node(P, "clrMapOvr", children=[node(A, "masterClrMapping")]))
    return ET.tostring(sld, encoding="utf-8", xml_declaration=True, short_empty_elements=True)


def make_rels(layout_target, notes_num=None, image_targets=None):
    root = ET.Element("Relationships", {"xmlns": PKG})
    rid = 1
    ET.SubElement(root, "Relationship", {
        "Id": f"rId{rid}",
        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
        "Target": layout_target,
    })
    rid += 1
    if notes_num:
        ET.SubElement(root, "Relationship", {
            "Id": f"rId{rid}",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide",
            "Target": f"../notesSlides/notesSlide{notes_num}.xml",
        })
        rid += 1
    for _, target in image_targets or []:
        ET.SubElement(root, "Relationship", {
            "Id": f"rId{rid}",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            "Target": target,
        })
        rid += 1
    return ET.tostring(root, encoding="utf-8", xml_declaration=True, short_empty_elements=True)


def make_notes_xml(text):
    notes = node(P, "notes")
    sp_tree = node(P, "spTree", children=[
        node(P, "nvGrpSpPr", children=[
            node(P, "cNvPr", {"id": "1", "name": ""}),
            node(P, "cNvGrpSpPr"),
            node(P, "nvPr"),
        ]),
        node(P, "grpSpPr", children=[node(A, "xfrm", children=[
            node(A, "off", {"x": "0", "y": "0"}),
            node(A, "ext", {"cx": "0", "cy": "0"}),
            node(A, "chOff", {"x": "0", "y": "0"}),
            node(A, "chExt", {"cx": "0", "cy": "0"}),
        ])]),
        node(P, "sp", children=[
            node(P, "nvSpPr", children=[
                node(P, "cNvPr", {"id": "2", "name": "幻灯片图像占位符 1"}),
                node(P, "cNvSpPr", children=[node(A, "spLocks", {"noGrp": "1", "noRot": "1", "noChangeAspect": "1"})]),
                node(P, "nvPr", children=[node(P, "ph", {"type": "sldImg", "idx": "2"})]),
            ]),
            node(P, "spPr"),
        ]),
    ])
    paras = [paragraph(line, 12, TEXT) for line in text.split("\n") if line.strip()]
    sp_tree.append(text_shape(3, "演讲备注", 0, 0, 6, 3, paras, margin=0.05))
    notes.append(node(P, "cSld", children=[sp_tree]))
    notes.append(node(P, "clrMapOvr", children=[node(A, "masterClrMapping")]))
    return ET.tostring(notes, encoding="utf-8", xml_declaration=True, short_empty_elements=True)


def make_notes_rels(slide_num):
    root = ET.Element("Relationships", {"xmlns": PKG})
    ET.SubElement(root, "Relationship", {
        "Id": "rId1",
        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide",
        "Target": f"../slides/slide{slide_num}.xml",
    })
    ET.SubElement(root, "Relationship", {
        "Id": "rId2",
        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster",
        "Target": "../notesMasters/notesMaster1.xml",
    })
    return ET.tostring(root, encoding="utf-8", xml_declaration=True, short_empty_elements=True)


def content_type_with_notes(original, note_nums):
    s = original.decode("utf-8")
    insert = ""
    for n in note_nums:
        part = f'/ppt/notesSlides/notesSlide{n}.xml'
        if part not in s:
            insert += f'<Override PartName="{part}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
    if insert:
        s = s.replace("</Types>", insert + "</Types>")
    return s.encode("utf-8")


def collect_layout_targets(z):
    targets = {}
    for i in range(1, 10):
        rel = z.read(f"ppt/slides/_rels/slide{i}.xml.rels").decode("utf-8")
        m = re.search(r'Type="[^"]*/slideLayout" Target="([^"]+)"', rel)
        targets[i] = m.group(1) if m else "../slideLayouts/slideLayout7.xml"
    return targets


def build_slides():
    slides = []

    s = SlideBuilder(1, "")
    s.add(rect_shape(s.sid(), "cover band", 0, 2.0, 20, 3.2, NAVY))
    s.add(rect_shape(s.sid(), "cover side", 0, 0, 0.22, 11.25, BLUE))
    s.add(text_shape(s.sid(), "cover title", 1.55, 2.45, 16.8, 1.7, [
        paragraph("基于多模态大模型的", 29, "FFFFFF", True, align="c"),
        paragraph("GUI 元素定位实验报告", 43, "FFFFFF", True, align="c"),
    ], margin=0.02, anchor="ctr"))
    s.add(text_shape(s.sid(), "subtitle", 3.1, 5.65, 13.8, 0.72, [
        paragraph("ScreenSpot-v2 · Point-in-BBox · 自适应坐标校准", 20, NAVY, True, align="c")
    ], fill=SKY, outline=LINE, radius="roundRect", anchor="ctr"))
    s.add(text_shape(s.sid(), "cover info", 6.2, 7.65, 7.6, 1.0, [
        paragraph("汇报人：XXX", 17, TEXT, False, align="c"),
        paragraph("时间：2026.05.19", 17, TEXT, False, align="c"),
    ], margin=0.02, anchor="ctr"))
    s.add(text_shape(s.sid(), "cover hint", 1.4, 10.32, 17.2, 0.38, [
        paragraph("最终全量 501 条样本达到 92.02% Point-in-BBox 准确率", 14, MUTED, False, align="c")
    ], margin=0.01))
    slides.append(s)

    s = SlideBuilder(2, "目录")
    s.header("CONTENTS")
    entries = [
        ("01", "研究背景", "任务输入为屏幕截图与自然语言指令，输出目标 UI 元素位置。"),
        ("02", "问题定位", "低准确率根因来自坐标系统、评测指标与标签目标不一致。"),
        ("03", "最终方法", "中心点预测、Point-in-BBox、自适应坐标校准与图片压缩。"),
        ("04", "实验结果", "全量 501 条样本命中 461 条，最终准确率 92.02%。"),
        ("05", "可视化分析", "从类型、分辨率、累计稳定性、误差距离和坐标校正解释结果。"),
        ("06", "结论展望", "剩余问题集中在图标类目标与相似控件混淆。"),
    ]
    for idx, (num, title, desc) in enumerate(entries):
        x = 1.8 + (idx % 2) * 8.8
        y = 2.05 + (idx // 2) * 2.45
        s.add(text_shape(s.sid(), f"toc {num}", x, y, 1.0, 0.74, [paragraph(num, 22, "FFFFFF", True, align="c")], fill=BLUE, radius="roundRect", margin=0.02, anchor="ctr"))
        s.add(text_shape(s.sid(), f"toc title {num}", x + 1.25, y - 0.02, 6.6, 0.58, [paragraph(title, 21, NAVY, True)], margin=0.02))
        s.add(text_shape(s.sid(), f"toc desc {num}", x + 1.25, y + 0.62, 6.8, 0.76, [paragraph(desc, 13, MUTED)], margin=0.02))
    s.footer()
    slides.append(s)

    s = SlideBuilder(3, "研究背景与任务定义")
    s.header("BACKGROUND")
    s.add(text_shape(s.sid(), "question", 1.55, 1.85, 7.0, 1.05, [
        paragraph("核心问题", 15, BLUE, True),
        paragraph("让多模态大模型根据截图和自然语言指令，定位可点击的 GUI 元素。", 18, TEXT),
    ], fill=LIGHT, outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "task io", 1.55, 3.35, 7.0, 2.4, [
        paragraph("任务输入", 15, BLUE, True),
        paragraph("• 屏幕截图", 17, TEXT),
        paragraph("• 自然语言指令，如 open the camera", 17, TEXT),
        paragraph("任务输出", 15, BLUE, True),
        paragraph("• 目标元素点击点或位置坐标", 17, TEXT),
    ], fill="FFFFFF", outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "dataset", 10.1, 1.85, 7.8, 3.9, [
        paragraph("ScreenSpot-v2 数据集", 22, NAVY, True),
        *bullet_list([
            "手机端 GUI 截图，共使用 screenspot_mobile_v2.json 全量 501 条样本",
            "目标类型分为 text 与 icon",
            "标注框格式为 [x, y, width, height]",
            "包含 1080x2400、1170x2532、2360x1640 等多种分辨率",
        ], 16),
    ], fill="FFFFFF", outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "why hard", 1.55, 6.45, 16.4, 2.15, [
        paragraph("为什么这个任务难？", 20, NAVY, True),
        paragraph("多模态模型能够理解目标语义，但输出坐标可能来自内部缩放画布；当评测端直接按原图像素判断时，会产生稳定比例偏差。", 18, TEXT),
    ], fill=SKY, outline=LINE, radius="roundRect"))
    s.footer()
    slides.append(s)

    s = SlideBuilder(4, "问题定位：低准确率不是单纯 Prompt 问题")
    s.header("DIAGNOSIS")
    metric_card(s, 1.55, 1.95, 3.2, 1.45, "约25%→30%", "Prompt 优化阶段", CYAN)
    metric_card(s, 5.25, 1.95, 3.2, 1.45, "约52%", "未校准 50 条", RED)
    metric_card(s, 8.95, 1.95, 3.2, 1.45, "约90%", "校准后 50 条", GREEN)
    metric_card(s, 12.65, 1.95, 3.2, 1.45, "92.02%", "最终全量准确率", BLUE)
    s.add(text_shape(s.sid(), "three problems", 1.55, 4.08, 7.7, 3.0, [
        paragraph("早期 bbox + IoU 路线的问题", 21, NAVY, True),
        *bullet_list([
            "数据标注是 [x, y, w, h]，模型输出常被要求成 [x1, y1, x2, y2]",
            "模型坐标可能是绝对坐标、归一化坐标或内部缩放坐标",
            "GUI 自动化关注点击是否成功，而不是检测框是否高度重合",
        ], 16),
    ], fill="FFFFFF", outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "core finding", 10.0, 4.08, 7.9, 3.0, [
        paragraph("关键发现", 21, NAVY, True),
        paragraph("正确样本不是随机分布，而是集中在某些分辨率上。这说明模型多数时候找到了目标，真正的瓶颈是坐标体系没有对齐。", 18, TEXT),
    ], fill=SKY, outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "quote", 2.35, 8.0, 15.0, 1.1, [
        paragraph("结论：需要把任务从“框检测”重构为“点击点预测”，并在评测端显式做坐标校准。", 22, BLUE, True, align="c")
    ], fill="FFFFFF", outline=BLUE, radius="roundRect", anchor="ctr"))
    s.footer()
    slides.append(s)

    s = SlideBuilder(5, "最终方法：中心点预测 + 自适应校准")
    s.header("METHOD")
    steps = [
        ("1", "中心点击点预测", "Prompt 只要求输出 {\"point\": [x, y]}，降低 bbox 回归难度。"),
        ("2", "Point-in-BBox 评测", "只要预测点落入目标框，即判定点击成功，更贴近 GUI 自动化。"),
        ("3", "自适应坐标校准", "根据横竖屏估计模型内部视觉画布，把坐标映射回原图像素。"),
        ("4", "API 前图片压缩", "大 PNG 在发送前转 JPEG，保持宽高不变，避免接口拒绝。"),
    ]
    for i, (num, title, desc) in enumerate(steps):
        x = 1.6 + i * 4.35
        s.add(text_shape(s.sid(), f"step num {num}", x, 2.0, 0.85, 0.85, [paragraph(num, 22, "FFFFFF", True, align="c")], fill=BLUE, radius="roundRect", margin=0.02, anchor="ctr"))
        s.add(text_shape(s.sid(), f"step {num}", x - 0.25, 3.05, 3.7, 2.3, [
            paragraph(title, 18, NAVY, True, align="c"),
            paragraph(desc, 14, TEXT, align="c"),
        ], fill="FFFFFF", outline=LINE, radius="roundRect", anchor="ctr"))
        if i < 3:
            s.add(line_shape(s.sid(), f"arrow {num}", x + 3.45, 2.43, x + 4.0, 2.43, CYAN, 19050))
    s.add(text_shape(s.sid(), "formula", 2.0, 6.25, 16.0, 1.05, [
        paragraph("Point-in-BBox：x1 <= pred_x <= x2 且 y1 <= pred_y <= y2", 20, NAVY, True, align="c")
    ], fill=SKY, outline=LINE, radius="roundRect", anchor="ctr"))
    s.add(text_shape(s.sid(), "scale", 2.15, 7.95, 15.7, 1.45, [
        paragraph("自适应缩放默认规则", 16, BLUE, True, align="c"),
        paragraph("竖屏：scale = 原图高度 / 1490；横屏：scale = 原图高度 / 820；若不符合内部画布假设则保持 scale = 1.0。", 17, TEXT, align="c"),
    ], fill="FFFFFF", outline=LINE, radius="roundRect", anchor="ctr"))
    s.footer()
    slides.append(s)

    s = SlideBuilder(6, "总体结果：全量评测稳定收敛到 92.02%")
    s.header("RESULT")
    s.add(picture_shape(s.sid(), "cumulative_accuracy", "rId3", 1.25, 1.85, 12.1, 6.9))
    metric_card(s, 14.1, 2.05, 3.9, 1.25, "501", "全量样本数", NAVY)
    metric_card(s, 14.1, 3.65, 3.9, 1.25, "461", "命中样本数", GREEN)
    metric_card(s, 14.1, 5.25, 3.9, 1.25, "92.02%", "Point-in-BBox", BLUE)
    s.add(text_shape(s.sid(), "interpret", 14.1, 7.0, 3.9, 2.05, [
        paragraph("图表解释", 16, BLUE, True),
        paragraph("• 前期小样本波动明显", 13, TEXT),
        paragraph("• 样本增加后曲线稳定在 92% 左右", 13, TEXT),
        paragraph("• 说明校准后的流程具备全量稳定性", 13, TEXT),
    ], fill=LIGHT, outline=LINE, radius="roundRect"))
    s.footer()
    slides.append(s)

    s = SlideBuilder(7, "分类与分辨率结果：text 更稳，分辨率仍影响表现")
    s.header("ANALYSIS")
    s.add(picture_shape(s.sid(), "accuracy_by_type", "rId3", 0.95, 1.85, 8.5, 5.2))
    s.add(picture_shape(s.sid(), "accuracy_by_resolution", "rId4", 10.1, 1.85, 8.9, 4.65))
    s.add(text_shape(s.sid(), "type note", 1.2, 7.35, 8.0, 1.45, [
        paragraph("目标类型解释", 16, BLUE, True),
        paragraph("text 目标准确率 95.86%，icon 为 86.73%。文字目标语义更明确；图标更小、相似度更高，容易相邻控件混淆。", 14, TEXT),
    ], fill=LIGHT, outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "resolution note", 10.35, 7.35, 8.0, 1.45, [
        paragraph("分辨率解释", 16, BLUE, True),
        paragraph("1080x2400 与 1170x2532 表现稳定；2360x1640 和 1280x2774 较低，说明坐标校准虽然有效，但分辨率与布局仍是关键变量。", 14, TEXT),
    ], fill=LIGHT, outline=LINE, radius="roundRect"))
    s.footer()
    slides.append(s)

    s = SlideBuilder(8, "误差与坐标校准：失败样本具有可解释模式")
    s.header("ERROR ANALYSIS")
    s.add(picture_shape(s.sid(), "distance_histogram", "rId3", 0.95, 1.7, 8.75, 5.0))
    s.add(picture_shape(s.sid(), "scale_correction_scatter", "rId4", 10.25, 1.7, 7.2, 6.0))
    s.add(text_shape(s.sid(), "distance note", 1.25, 7.05, 8.0, 1.8, [
        paragraph("误差距离分布", 16, BLUE, True),
        paragraph("hit 样本集中在较小像素距离；miss 样本长尾明显，少量预测点偏离很远。接近边界的 miss 暗示可进一步分析标注容忍度。", 14, TEXT),
    ], fill=LIGHT, outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "scatter note", 10.25, 7.95, 7.2, 1.4, [
        paragraph("坐标校正散点图", 16, BLUE, True),
        paragraph("校正后坐标与原始模型坐标呈稳定缩放关系，证明输出并非始终处于原图像素坐标系。", 14, TEXT),
    ], fill=LIGHT, outline=LINE, radius="roundRect"))
    s.footer()
    slides.append(s)

    s = SlideBuilder(9, "结论与后续改进")
    s.header("CONCLUSION")
    s.add(text_shape(s.sid(), "conclusion", 1.55, 1.95, 7.9, 3.5, [
        paragraph("实验结论", 23, NAVY, True),
        *bullet_list([
            "将 bbox 回归重构为中心点击点预测，降低任务难度",
            "Point-in-BBox 比 IoU 更符合 GUI 自动化点击逻辑",
            "自适应坐标校准是准确率提升的关键",
            "图片压缩解决了全量评测中的工程边界问题",
        ], 16),
    ], fill="FFFFFF", outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "future", 10.25, 1.95, 7.8, 3.5, [
        paragraph("后续方向", 23, NAVY, True),
        *bullet_list([
            "针对 icon 类目标加入候选区域检测",
            "对接 OCR，将文字目标与图标目标分流",
            "引入更多视觉模型进行横向对比",
            "对 40 个失败样本做人工归类与专项优化",
        ], 16),
    ], fill=SKY, outline=LINE, radius="roundRect"))
    s.add(text_shape(s.sid(), "final", 2.25, 6.55, 15.5, 1.75, [
        paragraph("最终成果", 17, BLUE, True, align="c"),
        paragraph("在 ScreenSpot-v2 mobile 全量 501 条样本上，最终方案达到 92.02% Point-in-BBox 准确率。", 25, NAVY, True, align="c"),
    ], fill="FFFFFF", outline=BLUE, radius="roundRect", anchor="ctr"))
    s.add(text_shape(s.sid(), "thanks", 7.3, 9.25, 5.4, 0.55, [
        paragraph("感谢观看", 28, NAVY, True, align="c")
    ], margin=0.01))
    slides.append(s)

    return slides


NOTES = {
    1: "开场说明本次汇报主题：基于多模态大模型做 GUI 元素定位。强调最终不是只做模型调用，而是完成了一套可复现评测流程，最终在 501 条样本上达到 92.02%。",
    2: "用目录说明 8 分钟节奏：先讲任务和问题，再讲方法演进，随后用五张结果图解释实验结果，最后总结结论和后续方向。",
    3: "介绍任务定义：输入是截图和自然语言指令，输出是目标 UI 元素位置。指出 ScreenSpot-v2 的标注是 bbox，但真实 GUI 自动化关注的是点击是否成功。",
    4: "说明早期准确率低不是简单 prompt 问题。正确样本集中在特定分辨率，提示根因是坐标体系没有对齐；因此从 bbox/IoU 转向点击点和坐标校准。",
    5: "讲最终方法四个模块：中心点预测、Point-in-BBox 评测、自适应坐标校准、图片压缩。重点强调校准规则把模型内部坐标映射回原图像素。",
    6: "解释累计准确率曲线：前期样本少所以波动大，样本量增加后稳定在 92% 左右。最终 501 条中命中 461 条，说明方案能跑完整个数据集且结果稳定。",
    7: "解释两张柱状图：text 准确率高于 icon，因为文字语义更明确；不同分辨率仍有差异，说明多分辨率坐标对齐是关键。",
    8: "解释误差距离和坐标校正图：hit 多集中在小距离，miss 有长尾；散点图说明原始坐标与校正坐标存在稳定缩放关系，支持校准模块的必要性。",
    9: "收束结论：核心贡献是把任务重构成点击点预测并解决坐标校准与工程鲁棒性问题。后续重点优化 icon、小目标和相似控件混淆。",
}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    media_map = {
        "cumulative": "ppt/media/image_gui_report_cumulative.png",
        "type": "ppt/media/image_gui_report_type.png",
        "resolution": "ppt/media/image_gui_report_resolution.png",
        "distance": "ppt/media/image_gui_report_distance.png",
        "scatter": "ppt/media/image_gui_report_scatter.png",
    }

    with zipfile.ZipFile(SOURCE, "r") as zin:
        layout_targets = collect_layout_targets(zin)
        originals = {name: zin.read(name) for name in zin.namelist()}

    slides = build_slides()
    slide_images = {
        6: [("cumulative", "../media/image_gui_report_cumulative.png")],
        7: [("type", "../media/image_gui_report_type.png"), ("resolution", "../media/image_gui_report_resolution.png")],
        8: [("distance", "../media/image_gui_report_distance.png"), ("scatter", "../media/image_gui_report_scatter.png")],
    }

    skip = set()
    for i in range(1, 10):
        skip.add(f"ppt/slides/slide{i}.xml")
        skip.add(f"ppt/slides/_rels/slide{i}.xml.rels")
    for i in range(1, 10):
        skip.add(f"ppt/notesSlides/notesSlide{i}.xml")
        skip.add(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels")
    skip.update(media_map.values())
    skip.add("[Content_Types].xml")

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in originals.items():
            if name in skip:
                continue
            zout.writestr(name, data)

        zout.writestr("[Content_Types].xml", content_type_with_notes(originals["[Content_Types].xml"], range(1, 10)))

        for i, builder in enumerate(slides, start=1):
            zout.writestr(f"ppt/slides/slide{i}.xml", make_slide_xml(builder, slide_images.get(i, [])))
            zout.writestr(
                f"ppt/slides/_rels/slide{i}.xml.rels",
                make_rels(layout_targets[i], notes_num=i, image_targets=slide_images.get(i, [])),
            )
            zout.writestr(f"ppt/notesSlides/notesSlide{i}.xml", make_notes_xml(NOTES[i]))
            zout.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", make_notes_rels(i))

        for key, dest in media_map.items():
            zout.write(IMAGES[key], dest)

    print(OUT)


if __name__ == "__main__":
    main()
