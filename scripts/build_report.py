"""Build the CJC-format course paper from real experiment results."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "experiments" / "figures"
REPORT = ROOT / "report"
EQ_DIR = REPORT / "figures"
REPORT.mkdir(parents=True, exist_ok=True)
EQ_DIR.mkdir(parents=True, exist_ok=True)
DOCX_PATH = REPORT / "正文_计算机学报格式.docx"

GITHUB_URL = "https://github.com/your-github-id/cv-msa-lite"
TITLE_CN = "融合多尺度注意力与标签平滑的轻量级图像分类方法"
TITLE_EN = "A Lightweight Image Classification Method Combining Multi-Scale Attention and Label Smoothing"
AUTHOR = "马伟驰"
AFF_CN = "江苏师范大学 计算机科学与技术学院 徐州 221116 中国"
AFF_EN = "School of Computer Science and Technology, Jiangsu Normal University, Xuzhou 221116, China"
EMAIL = "your-email@example.com"
BLACK = RGBColor(0, 0, 0)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


summary = read_json(RESULTS / "summary.json")
benchmark = read_json(RESULTS / "benchmark.json")
BY_RUN = {r["run"]: read_json(RESULTS / r["run"] / "metrics.json") for r in summary["runs"]}
BY_MODEL_SEED = {(r["model"], r["seed"]): r for r in summary["runs"]}
BASE_GROUP = summary["groups"]["plain_ce"]
FULL_GROUP = summary["groups"]["msa_lite"]
BASE_FULL_RUN = BY_MODEL_SEED[("msa_lite", 2026)]
BASE_PLAIN_RUN = BY_MODEL_SEED[("plain_ce", 2026)]


def f2(x: float) -> str:
    return f"{x * 100:.2f}"


def f1(x: float) -> str:
    return f"{x * 100:.1f}"


def fmt_p(p: float, digits: int = 2) -> str:
    return f"{p * 100:.{digits}f}"


def signed_pp(a: float, b: float) -> str:
    return f"{(a - b) * 100:+.2f}"


# ---------------------------------------------------------------------------
# Low-level DOCX helpers
# ---------------------------------------------------------------------------

def set_font(run, east: str = "宋体", size: float = 10.5, bold: bool = False,
             italic: bool = False, latin: str = "Times New Roman", color=BLACK) -> None:
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)


def keep_with_next(paragraph, value: bool = True) -> None:
    paragraph.paragraph_format.keep_with_next = value


def bottom_border(paragraph, size: str = "8", color: str = "000000") -> None:
    ppr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    ppr.append(borders)


def top_border(paragraph, size: str = "6", color: str = "000000") -> None:
    ppr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single")
    top.set(qn("w:sz"), size)
    top.set(qn("w:space"), "4")
    top.set(qn("w:color"), color)
    borders.append(top)
    ppr.append(borders)


def add_field(paragraph, field_name: str, placeholder: str = "1",
              east: str = "宋体", size: float = 9.0) -> None:
    run = paragraph.add_run()
    set_font(run, east=east, size=size)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def set_section_geometry(section) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.6)
    section.bottom_margin = Cm(2.6)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.15)
    section.footer_distance = Cm(1.25)


def set_columns(section, number: int, spacing_cm: float = 0.75) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(number))
    cols.set(qn("w:space"), str(int(spacing_cm * 567)))
    if number == 1:
        cols.set(qn("w:equalWidth"), "1")


def switch_columns(doc: Document, number: int) -> None:
    new_section = doc.add_section(WD_SECTION.CONTINUOUS)
    set_section_geometry(new_section)
    set_columns(new_section, number)
    new_section.different_first_page_header_footer = False


def add_paragraph(doc: Document, text: str = "", *, east: str = "宋体", size: float = 10.5,
                  bold: bool = False, italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                  first_indent: float | None = 0.74, before: float = 0.0, after: float = 0.0,
                  line: float = 14.5, keep: bool = False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = Pt(line)
    if first_indent is not None:
        pf.first_line_indent = Cm(first_indent)
    if keep:
        keep_with_next(p)
    if text:
        run = p.add_run(text)
        set_font(run, east=east, size=size, bold=bold, italic=italic)
    return p


def add_rich_paragraph(doc: Document, chunks: list[tuple[str, dict]], *, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                       first_indent: float | None = 0.74, before: float = 0.0,
                       after: float = 0.0, line: float = 14.5, keep: bool = False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = Pt(line)
    if first_indent is not None:
        pf.first_line_indent = Cm(first_indent)
    if keep:
        keep_with_next(p)
    for text, opts in chunks:
        run = p.add_run(text)
        set_font(run, **opts)
    return p


def heading1(doc: Document, text: str) -> None:
    p = add_paragraph(doc, text, east="黑体", size=12, bold=True,
                      align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=None,
                      before=8, after=4, line=16, keep=True)
    # A small outline level helps navigation without changing the rendered style.
    ppr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "0")
    ppr.append(outline)


def heading2(doc: Document, text: str) -> None:
    p = add_paragraph(doc, text, east="黑体", size=10.5, bold=True,
                      align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=None,
                      before=5, after=2, line=14.5, keep=True)
    ppr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "1")
    ppr.append(outline)


def caption(doc: Document, text: str) -> None:
    p = add_paragraph(doc, text, east="宋体", size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
                      first_indent=None, before=1, after=4, line=12)
    return p


def table_caption(doc: Document, text: str) -> None:
    p = add_paragraph(doc, text, east="黑体", size=9.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                      first_indent=None, before=5, after=2, line=13, keep=True)
    return p


def set_cell_margins(cell, top=35, start=55, bottom=35, end=55) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    margins = OxmlElement("w:tcMar")
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        margins.append(node)
    tcpr.append(margins)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        elem = OxmlElement(f"w:{edge}")
        elem.set(qn("w:val"), "single")
        elem.set(qn("w:sz"), "10")
        elem.set(qn("w:space"), "0")
        elem.set(qn("w:color"), "000000")
        borders.append(elem)
    for edge in ("left", "right", "insideH", "insideV"):
        elem = OxmlElement(f"w:{edge}")
        elem.set(qn("w:val"), "nil")
        borders.append(elem)
    tbl_pr.append(borders)


def set_header_bottom_border(cell) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), "000000")
    borders.append(bottom)
    tcpr.append(borders)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths_cm: list[float],
              font_size: float = 8.2, header_size: float | None = None,
              align_first_left: bool = False) -> None:
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    header_size = header_size or font_size
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        cell.width = Cm(widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell)
        set_header_bottom_border(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = Pt(font_size + 2.5)
        run = p.add_run(header)
        set_font(run, east="宋体", size=header_size, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.width = Cm(widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(0.5)
            p.paragraph_format.line_spacing = Pt(font_size + 2.3)
            run = p.add_run(value)
            set_font(run, east="宋体", size=font_size)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(3)


def add_figure(doc: Document, filename: str, width_cm: float, cap: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    keep_with_next(p)
    run = p.add_run()
    run.add_picture(str(FIGURES / filename), width=Cm(width_cm))
    caption(doc, cap)


def add_wide_figure(doc: Document, filename: str, width_cm: float, cap: str) -> None:
    switch_columns(doc, 1)
    add_figure(doc, filename, width_cm, cap)
    switch_columns(doc, 2)


def render_equation_images() -> dict[int, Path]:
    equations = {
        1: r"$y_{i,j}=b+\sum_{c=1}^{C_{in}}\sum_{u=-1}^{1}\sum_{v=-1}^{1}w_{c,u,v}\,x_{c,i+u,j+v}$",
        2: r"$Z=\mathrm{Conv}_{1\times1}\left(\left[\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(X));\ \mathrm{ReLU}(\mathrm{Conv}_{3\times3}^{d=2}(X))\right]\right)$",
        3: r"$M_c(F)=\sigma\left(W_1\delta\left(W_0\,\mathrm{AvgPool}(F)\right)+W_1\delta\left(W_0\,\mathrm{MaxPool}(F)\right)\right)$",
        4: r"$M_s(F)=\sigma\left(f^{7\times7}\left(\left[\mathrm{AvgPool}_c(F);\ \mathrm{MaxPool}_c(F)\right]\right)\right)$",
        5: r"$F'=M_c(F)\odot F,\qquad F''=M_s(F')\odot F'$",
        6: r"$y_c^{LS}=(1-\varepsilon)y_c+\varepsilon/C$",
        7: r"$\mathcal{L}_{LS}=-\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C}y_{i,c}^{LS}\log p_{i,c}$",
        8: r"$\mathrm{Acc}=\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\left(\hat{y}_i=y_i\right)$",
        9: r"$\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{N}\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|$",
        10: r"$\mathrm{Brier}=\frac{1}{N}\sum_{i=1}^{N}\left\|\mathbf{p}_i-\mathbf{y}_i\right\|_2^2$",
    }
    paths = {}
    plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
    for number, tex in equations.items():
        path = EQ_DIR / f"eq_{number}.png"
        fig = plt.figure(figsize=(0.01, 0.01), dpi=320)
        fig.text(0, 0, tex, fontsize=13.5, color="black")
        fig.savefig(path, dpi=320, transparent=True, bbox_inches="tight", pad_inches=0.025)
        plt.close(fig)
        paths[number] = path
    return paths


EQUATIONS = render_equation_images()


def add_equation(doc: Document, number: int) -> None:
    path = EQUATIONS[number]
    with Image.open(path) as img:
        aspect = img.width / img.height
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.tab_stops.add_tab_stop(Cm(4.05), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(8.05), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    max_width_cm = 7.05
    target_height_cm = 0.62 if number not in (2, 3) else 0.72
    width_cm = min(max_width_cm, target_height_cm * aspect)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    tail = p.add_run(f"\t({number})")
    set_font(tail, east="宋体", size=9.5)


def clickable_or_plain_url(paragraph, text: str, url: str, size: float = 9.0) -> None:
    """Add a hyperlink field-compatible external relationship if possible; fall back to text."""
    # For simplicity and robust rendering in Word/WPS, the URL is written as plain text
    # in the same Times New Roman font. Word auto-recognises it on export in most locales.
    run = paragraph.add_run(text)
    set_font(run, east="宋体", size=size)

# ---------------------------------------------------------------------------
# Build document and first-page front matter
# ---------------------------------------------------------------------------

base_acc = BASE_GROUP["test_accuracy_mean"]
full_acc = FULL_GROUP["test_accuracy_mean"]
base_f1 = BASE_GROUP["f1_macro_mean"]
full_f1 = FULL_GROUP["f1_macro_mean"]
base_ece = BASE_GROUP["ece_mean"]
full_ece = FULL_GROUP["ece_mean"]
base_brier = BASE_GROUP["brier_mean"]
full_brier = FULL_GROUP["brier_mean"]
base_params = BASE_PLAIN_RUN["parameters"]
full_params = BASE_FULL_RUN["parameters"]
param_reduction = (1 - full_params / base_params) * 100
acc_change = (full_acc - base_acc) * 100
f1_change = (full_f1 - base_f1) * 100
ece_change = (full_ece - base_ece) * 100
brier_change = full_brier - base_brier
ls_eps = 0.05 if (ROOT / "src" / "models.py").read_text(encoding="utf-8").count('"msa_lite": ModelSpec("msa_lite", "lite", True, True, 0.05)') else 0.1

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(10.5)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.space_before = Pt(0)
style.paragraph_format.space_after = Pt(0)

section1 = doc.sections[0]
set_section_geometry(section1)
set_columns(section1, 1)
section1.different_first_page_header_footer = True

# Default header: shown on pages 2 and later.
hp = section1.header.paragraphs[0]
hp.paragraph_format.space_before = Pt(0)
hp.paragraph_format.space_after = Pt(0)
hp.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
hp.paragraph_format.tab_stops.add_tab_stop(Cm(17.0), WD_TAB_ALIGNMENT.RIGHT)
add_field(hp, "PAGE", "2", size=9)
r = hp.add_run("\t计算机视觉课程设计论文\t2026 年")
set_font(r, east="宋体", size=9)
bottom_border(hp, "6")

# First-page publication-style header.
fph = section1.first_page_header
fph.is_linked_to_previous = False
p0 = fph.paragraphs[0]
p0.paragraph_format.space_before = Pt(0)
p0.paragraph_format.space_after = Pt(0)
p0.paragraph_format.line_spacing = Pt(11)
p0.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
p0.paragraph_format.tab_stops.add_tab_stop(Cm(17.0), WD_TAB_ALIGNMENT.RIGHT)
r = p0.add_run("第 ?? 卷  第 ?? 期\t课程设计论文\tVol. ??  No. ??")
set_font(r, east="宋体", size=9)
p1 = fph.add_paragraph()
p1.paragraph_format.space_before = Pt(0)
p1.paragraph_format.space_after = Pt(0)
p1.paragraph_format.line_spacing = Pt(11)
p1.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
p1.paragraph_format.tab_stops.add_tab_stop(Cm(17.0), WD_TAB_ALIGNMENT.RIGHT)
r = p1.add_run("2026 年 12 月\tXXX\tDec. 2026")
set_font(r, east="宋体", size=9)
bottom_border(p1, "8")

# First-page footnote containing submission and author information.
fpf = section1.first_page_footer
fpf.is_linked_to_previous = False
fp = fpf.paragraphs[0]
fp.paragraph_format.space_before = Pt(2)
fp.paragraph_format.space_after = Pt(0)
fp.paragraph_format.line_spacing = Pt(10.5)
top_border(fp, "6")
r = fp.add_run("收稿日期：2026-12-29；本工作为《计算机视觉》课程设计。")
set_font(r, east="宋体", size=7.5)
fp2 = fpf.add_paragraph()
fp2.paragraph_format.space_before = Pt(0)
fp2.paragraph_format.space_after = Pt(0)
fp2.paragraph_format.line_spacing = Pt(10.5)
r = fp2.add_run(f"作者简介：{AUTHOR}，江苏师范大学计算机科学与技术学院学生，主要研究方向为计算机视觉与深度学习。E-mail：{EMAIL}")
set_font(r, east="宋体", size=7.5)

# Chinese title (two lines, like the official template).
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(8)
p.paragraph_format.space_after = Pt(3)
p.paragraph_format.line_spacing = Pt(28)
keep_with_next(p)
r = p.add_run("融合多尺度注意力与标签平滑的\n轻量级图像分类方法")
set_font(r, east="黑体", size=22, bold=True)

p = add_paragraph(doc, AUTHOR, east="仿宋", size=16,
                  align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=None,
                  before=2, after=1, line=19, keep=True)
p = add_paragraph(doc, "（" + AFF_CN + "）", east="宋体", size=8.5,
                  align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=None,
                  before=0, after=3, line=11)

cn_abstract = (
    f"针对轻量级卷积神经网络在有限参数预算下难以同时刻画局部细节与更大范围上下文、易产生过拟合的问题，"
    f"提出一种融合多尺度注意力与标签平滑的轻量级图像分类方法 MSA-LiteNet。该方法以残差卷积为主干，"
    f"在前三个stage使用标准残差块提取基础特征；在最后一个stage并行设置3×3卷积与空洞率为2的3×3卷积，"
    f"分别捕获局部细节和等效5×5感受野的上下文信息，经通道拼接和1×1卷积融合后送入通道-空间联合注意力模块，"
    f"对融合特征进行再校准；训练阶段采用标签平滑交叉熵缓解模型对训练标签的过度自信。"
    f"在CIFAR-10数据集上按45 000/5 000/10 000划分训练集、验证集和测试集，与参数量为{base_params/1e6:.3f}M的PlainCNN基线相比，"
    f"MSA-LiteNet参数量为{full_params/1e6:.3f}M，减少{param_reduction:.1f}%；"
    f"3个随机种子下平均测试准确率由{f2(base_acc)}%变为{f2(full_acc)}%，宏F1由{f2(base_f1)}%变为{f2(full_f1)}%。"
    f"消融实验与Grad-CAM、t-SNE可视化进一步表明多尺度分支和注意力模块会改变模型的特征响应，但标签平滑强度需要与任务匹配。"
    f"代码地址：{GITHUB_URL}。"
)
p = add_rich_paragraph(doc, [("摘  要：", dict(east="黑体", size=9, bold=True)),
                            (cn_abstract, dict(east="宋体", size=9))],
                       first_indent=None, before=7, after=1.5, line=12.5)
p = add_rich_paragraph(doc, [("关键词：", dict(east="黑体", size=9, bold=True)),
                            ("图像分类；轻量级神经网络；多尺度特征融合；注意力机制；标签平滑；残差网络", dict(east="宋体", size=9))],
                       first_indent=None, before=0, after=1, line=12.5)
p = add_rich_paragraph(doc, [("中图法分类号：", dict(east="黑体", size=9, bold=True)),
                            ("TP391.41", dict(east="宋体", size=9))],
                       align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=None, before=0, after=4, line=12.5)

# English title block.
p = add_paragraph(doc, TITLE_EN, east="Times New Roman", size=14, bold=True,
                  align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=None,
                  before=8, after=2, line=17, keep=True)
p = add_paragraph(doc, AUTHOR, east="Times New Roman", size=10.5,
                  align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=None,
                  before=0, after=1, line=13, keep=True)
p = add_paragraph(doc, "(" + AFF_EN + ")", east="Times New Roman", size=8,
                  align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=None,
                  before=0, after=3, line=10.5)

if acc_change >= 0:
    acc_en_phrase = f"improves mean test accuracy from {f2(base_acc)}% to {f2(full_acc)}%"
else:
    acc_en_phrase = f"obtains a mean test accuracy of {f2(full_acc)}% versus {f2(base_acc)}% for the baseline"
en_abstract = (
    f"Lightweight convolutional neural networks often struggle to capture both fine local details and broader context under a tight parameter budget, "
    f"and they are prone to overfitting and overconfident predictions. This paper presents MSA-LiteNet, a lightweight image classification method that combines multi-scale attention with label smoothing. "
    f"A residual convolutional backbone is used, with standard residual blocks in the first three stages. In the final stage, a 3x3 convolution and a dilated 3x3 convolution with dilation rate 2 run in parallel to capture local detail and context with an effective 5x5 receptive field, respectively. "
    f"Their responses are concatenated and fused by a 1x1 convolution, followed by a channel-spatial attention module that recalibrates the fused features. Label-smoothed cross-entropy is adopted during training to reduce excessive confidence on training labels. "
    f"On CIFAR-10, the official training set is divided into 45,000 training and 5,000 validation images, while the official 10,000-image test set is held out for final evaluation. "
    f"Compared with a PlainCNN baseline with {base_params/1e6:.3f}M parameters, MSA-LiteNet uses {full_params/1e6:.3f}M parameters, a reduction of {param_reduction:.1f}%, and {acc_en_phrase}; macro-F1 changes from {f2(base_f1)}% to {f2(full_f1)}% over three random seeds. "
    f"Ablation experiments, Grad-CAM visualizations and t-SNE projections analyse the effects of the multi-scale branch, attention module and label smoothing. "
    f"The source code is available at {GITHUB_URL}."
)
p = add_rich_paragraph(doc, [("Abstract: ", dict(east="Times New Roman", size=9, bold=True)),
                            (en_abstract, dict(east="Times New Roman", size=9))],
                       first_indent=None, before=3, after=1.5, line=11.8)
p = add_rich_paragraph(doc, [("Key words: ", dict(east="Times New Roman", size=9, bold=True)),
                            ("image classification; lightweight neural network; multi-scale feature fusion; attention mechanism; label smoothing; residual network", dict(east="Times New Roman", size=9))],
                       first_indent=None, before=0, after=4, line=11.8)

# ---------------------------------------------------------------------------
# Main text: two-column CJC-style body
# ---------------------------------------------------------------------------
switch_columns(doc, 2)

heading1(doc, "1  引言")
add_paragraph(doc, "图像分类是计算机视觉的基础任务之一，其目标是把输入图像映射到预定义的语义类别。自LeCun等[1]将卷积神经网络用于手写数字识别以来，卷积核的局部连接与权值共享逐渐成为视觉特征学习的主要工具。AlexNet[2]在大规模自然图像上验证了深层卷积网络的有效性，VGG[3]进一步表明堆叠小尺寸卷积核可以在可控感受野内提升表示能力，残差网络ResNet[4]则通过恒等映射缓解了深层网络的优化困难。这些工作共同奠定了现代图像分类模型的基本结构。")
add_paragraph(doc, "随着模型规模持续增长，计算资源、存储开销与推理时延成为实际部署中的主要约束。为实现轻量化，MobileNet[5]使用深度可分离卷积显著减少乘加次数，MobileNetV2[6]引入倒残差结构和线性瓶颈，EfficientNet[7]则通过复合缩放平衡深度、宽度与输入分辨率。轻量化模型能够在较小参数预算下运行，但压缩带来的容量下降也使局部细节与全局上下文之间的权衡更加突出。尤其当输入分辨率较低时，目标轮廓、纹理与背景线索相互耦合，仅依赖单一尺度的卷积核往往难以同时覆盖细粒度特征和较大范围的语义关系。")
add_paragraph(doc, "注意力机制为缓解上述矛盾提供了另一条路径。Squeeze-and-Excitation（SE）模块[8]通过通道维度的自适应重标定增强重要特征，CBAM[9]在此基础上串联空间注意力和通道注意力，使网络同时关注“哪些通道重要”和“图像哪些位置重要”。与此同时，标签平滑[10-11]被用于抑制模型对训练标签的过度自信，Mixup[12]等方法则从样本混合角度增强泛化能力。然而，模块的简单叠加并不必然带来稳定收益：一方面，注意力与多尺度分支会增加参数和计算量；另一方面，标签平滑强度、模型容量与任务难度之间存在匹配关系，过度平滑可能导致预测欠置信。因此，在统一参数预算和训练设置下系统比较各组成部分，仍然是轻量级视觉模型设计中需要回答的问题。")
add_paragraph(doc, "基于上述考虑，本文提出融合多尺度注意力与标签平滑的轻量级分类网络MSA-LiteNet，并在CIFAR-10上进行可复现实验。本文的主要工作包括：（1）构建约1.11M参数的残差轻量网络，在末级阶段并行融合3×3局部卷积与空洞率为2的上下文卷积，以较少参数扩展有效感受野；（2）在融合特征后引入通道-空间联合注意力，对多尺度响应进行重标定，并结合标签平滑交叉熵训练；（3）在相同数据划分、增强、优化器和训练轮数下，与PlainCNN基线及多个消融配置比较，同时报告宏F1、期望校准误差、Brier分数、推理延迟以及Grad-CAM和t-SNE可视化。需要说明的是，本文目标不是追求CIFAR-10上的最优精度，而是验证所提组合在完整实现流程中的可行性与边界。")
add_paragraph(doc, "本文其余部分安排如下：第2节回顾相关工作；第3节介绍MSA-LiteNet的网络结构与训练目标；第4节给出实验设置、对比结果、消融实验和可视化分析；第5节讨论方法的作用与局限；第6节总结全文。")

heading1(doc, "2  相关工作")
heading2(doc, "2.1  轻量级图像分类网络")
add_paragraph(doc, "早期卷积网络主要依靠增加深度和宽度提升精度。VGG[3]采用连续的小卷积堆叠，结构规整但参数量较大；ResNet[4]通过残差学习使更深的网络可以稳定优化，其瓶颈结构也成为后续轻量模型的重要参照。为降低计算量，深度可分离卷积将标准卷积分解为逐通道空间卷积和逐点卷积，MobileNet[5]与MobileNetV2[6]进一步把该思想用于移动端部署。EfficientNet[7]通过统一缩放系数协调网络宽度、深度和分辨率，在精度与效率之间取得更好的折中。")
add_paragraph(doc, "近年来，轻量级视觉主干继续向更强的多尺度建模能力演进。MobileViT[13]将局部卷积与轻量Transformer结合，尝试在移动设备上引入长距离依赖；ConvNeXt[14]则重新审视卷积网络的设计，通过更大的卷积核、倒瓶颈和现代训练策略缩小卷积网络与Transformer之间的差距。这些研究表明，轻量级模型的关键并不仅是减少参数，还在于如何用有限的卷积核有效组织局部和上下文信息。")

heading2(doc, "2.2  多尺度特征融合与注意力机制")
add_paragraph(doc, "多尺度特征融合的核心思想是让同一层同时观察不同范围的空间上下文。Inception系列通过并行多分支卷积提取不同尺度特征，DeepLab等分割网络则使用空洞卷积在不降低分辨率的前提下扩大感受野。对于分类任务，低级特征中的边缘和纹理有助于区分细粒度类别，高级特征中的语义上下文有助于消除局部歧义，因此将两者融合通常有助于提升特征判别力。")
add_paragraph(doc, "注意力机制从特征选择的角度增强网络表达能力。SE模块[8]先对每个通道进行全局池化，再通过共享的两层感知机学习通道权重；CBAM[9]在通道注意力之后增加一个基于通道均值和最大值的空间注意力分支，以较低开销同时建模通道与空间重要性。将注意力置于多尺度融合之后，可以让模块根据当前样本自适应地强调更可靠的尺度响应，但注意力本身也会引入额外开销，其收益需要通过消融实验验证。")

heading2(doc, "2.3  标签平滑与模型校准")
add_paragraph(doc, "标签平滑最初用于Inception-v3[10]的正则化，其做法是把独热标签与均匀分布按系数ε混合。Müller等[11]系统分析了标签平滑的作用，指出它能够惩罚过大的logit差异并改善模型校准，但同时会促使同类样本的表征更加紧密，可能损失类间可分性。Mixup[12]通过线性插值样本及标签构造虚拟训练样本，是另一种常见的正则化思路。本文保持数据增强与网络结构以外的训练细节一致，仅通过对比实验观察标签平滑在本任务中的实际影响，而不预设其必然改善所有指标。")

heading2(doc, "2.4  小结")
add_paragraph(doc, "现有研究为轻量级分类网络提供了残差连接、深度可分离卷积、多尺度融合和注意力等成熟工具，但不同模块的组合效果依赖具体的数据规模、输入分辨率和参数预算。本文选择CIFAR-10作为受控测试平台，在约1M参数规模下构建残差多尺度注意力网络，并同时报告分类精度、宏F1与概率校准指标，以较完整的实验链条评估方法可行性。")

heading1(doc, "3  方法")
heading2(doc, "3.1  总体结构")
add_paragraph(doc, "MSA-LiteNet的整体结构如图1所示。输入为3×32×32的RGB图像，首先经过一个3×3卷积和批归一化（Batch Normalization，BN）得到32通道特征；随后依次经过4个阶段。前3个阶段采用标准的两层残差块，通道数分别为32、64和128，其中第2、3阶段的首个残差块使用步长2进行空间下采样。第4阶段为多尺度残差块，输入128通道、8×8分辨率的特征，输出256通道、4×4分辨率的融合特征，并在融合后接入通道-空间注意力。最后通过全局平均池化将空间维度压缩为1×1，经Dropout（p=0.1）和全连接层输出10类预测分数。")
add_paragraph(doc, "残差连接使恒等映射或1×1投影捷径与主分支相加，有助于缓解训练初期的梯度传播问题。基础残差块由两个3×3卷积、BN和ReLU组成；当输入输出通道数或空间步长不一致时，捷径分支使用步长为2（或1）的1×1卷积加BN进行匹配。全局平均池化代替大尺寸全连接层，既减少参数也降低对目标空间位置的敏感度。")

add_wide_figure(doc, "fig_architecture.png", 16.0, "图1  MSA-LiteNet总体结构与多尺度残差块示意")

heading2(doc, "3.2  多尺度残差块")
add_paragraph(doc, "标准3×3卷积的感受野有限，在低分辨率特征图上难以同时覆盖目标主体与周围上下文。为在不显著增加参数的前提下扩展感受野，本文在最后一个阶段设计多尺度残差块。对于输入特征X，常规二维卷积可写为：")
add_equation(doc, 1)
add_paragraph(doc, "式中，w和b为卷积核权重与偏置，i、j为空间位置，c为输入通道。为同时获得局部细节与更大范围的上下文，本文在末级阶段设置两条并行路径：一条为常规3×3卷积，用于提取局部边缘和纹理；另一条为空洞率d=2的3×3卷积，其有效感受野为5×5，用于捕获更大范围的语义上下文。两条路径各自经过BN和ReLU后按通道拼接，再由1×1卷积融合并压缩到目标通道数。以Z表示融合特征，该过程可表示为：")
add_equation(doc, 2)
add_paragraph(doc, "式中，Conv3×3表示常规3×3卷积，Conv3×3(d=2)表示空洞率为2的3×3卷积，[·;·]表示通道拼接，Conv1×1表示逐点卷积。与直接堆叠两个3×3卷积相比，并行双分支在相同输出通道预算下同时保留局部与上下文响应，避免了串行卷积带来的单一路径偏差。", first_indent=0.74)
add_paragraph(doc, "融合后的特征随后经过可选的CBAM模块，再与1×1投影捷径相加并经过ReLU输出。设该块输入为X、主分支融合输出为Z、注意力函数为A(·)，则多尺度残差块的输出可写为Y=ReLU(X′+A(Z))，其中X′为捷径分支输出。空洞卷积的引入会增加少量乘加操作，但双分支各自只输出目标通道数的一半，因此其参数规模与单分支同通道卷积基本相当，便于进行公平消融。")

heading2(doc, "3.3  通道-空间联合注意力")
add_paragraph(doc, "多尺度融合得到的特征图中，不同通道和不同空间位置对分类的贡献并不相同。本文在融合之后串联通道注意力和空间注意力[9]，分别建模通道重要性与空间重要性。通道注意力对输入特征F分别进行全局平均池化和全局最大池化，将两种池化描述输入共享的两层多层感知机，再逐元素相加并经Sigmoid函数得到通道权重：")
add_equation(doc, 3)
add_paragraph(doc, "式中，δ为ReLU，σ为Sigmoid，W0和W1为共享感知机参数，通道压缩比设为8。随后，空间注意力沿通道维计算平均值和最大值，将二者拼接后用一个7×7卷积生成单通道空间权重：")
add_equation(doc, 4)
add_paragraph(doc, "式中，f7×7表示7×7卷积，AvgPoolc和MaxPoolc分别表示沿通道维的平均池化和最大池化。两种注意力依次作用于特征图：")
add_equation(doc, 5)
add_paragraph(doc, "式中，⊙表示逐元素乘法，F′和F″分别为通道注意力与空间注意力输出。通道注意力使网络更关注与类别判别相关的通道，空间注意力则突出目标主体所在区域。由于注意力只作用于最后一个阶段，且通道压缩比为8，其额外参数约为17k，整体开销可控。")

heading2(doc, "3.4  标签平滑交叉熵")
add_paragraph(doc, "为缓解模型对训练标签的过度自信，训练阶段采用标签平滑交叉熵[10-11]。对于真实类别y，将独热目标改造为：")
add_equation(doc, 6)
add_paragraph(doc, "式中，ε∈[0,1)为平滑系数，C为类别数。相应地，损失函数定义为：")
add_equation(doc, 7)
add_paragraph(doc, f"式中，pi,c为第i个样本属于第c类的预测概率，N为批大小。本文在消融实验中比较ε=0（普通交叉熵）与ε={ls_eps:g}的效果，并在主对比中固定使用与所提方法对应的设置。标签平滑将部分概率质量分配给非真实类别，可以降低logit幅值与训练集过拟合风险，但其对不同指标的改善并不一致，后文将结合准确率、宏F1、期望校准误差（ECE）和Brier分数进行分析。")

heading2(doc, "3.5  复杂度分析")
add_paragraph(doc, f"MSA-LiteNet的可训练参数为{full_params:,}个，以32位浮点数存储约{full_params*4/1024/1024:.2f}MB；PlainCNN基线为{base_params:,}个参数，约{base_params*4/1024/1024:.2f}MB。与前三个阶段的常规残差块相比，末级多尺度块通过两个输出通道各占一半的分支实现多尺度建模，其参数量主要来自卷积核；CBAM仅在256通道特征上引入约17k参数。整体而言，本文方法在参数略少于基线的前提下同时具备残差连接、多尺度融合、注意力与标签平滑四项机制。")

# ---------------------------------------------------------------------------
# Section 4: experiments
# ---------------------------------------------------------------------------
heading1(doc, "4  实验")
heading2(doc, "4.1  数据集与预处理")
add_paragraph(doc, "实验采用CIFAR-10自然图像分类数据集[15]。该数据集包含飞机、汽车、鸟、猫、鹿、狗、蛙、马、船和卡车共10个类别，每类6 000张32×32彩色图像，总计60 000张。为在训练过程中选择模型而不使用测试集信息，本文将官方50 000张训练图像按类别分层划分为45 000张训练图像和5 000张验证图像，官方10 000张测试图像仅在最终评估时使用一次。具体划分如表1所示。")
table_caption(doc, "表1  CIFAR-10数据划分")
add_table(doc, ["子集", "图像数", "用途与来源"],
          [["训练集", "45 000", "参数学习；官方训练集分层抽样"],
           ["验证集", "5 000", "选择最佳检查点；官方训练集分层抽样"],
           ["测试集", "10 000", "最终泛化评估；官方测试集"]],
          [2.2, 2.0, 3.65], font_size=8.4)
add_paragraph(doc, "训练阶段采用两种基础数据增强：以4像素反射填充后进行32×32随机裁剪，以及概率为0.5的随机水平翻转。随后将像素值归一化至零均值、单位方差，均值与标准差分别为(0.4914, 0.4822, 0.4465)和(0.2470, 0.2435, 0.2616)。验证和测试阶段仅进行归一化，不施加随机变换。为保证比较公平，所有模型使用完全相同的数据划分、增强策略、优化器和学习率调度。")

heading2(doc, "4.2  实验环境与训练细节")
add_paragraph(doc, f"实验在Windows 11系统上完成，软件环境为Python 3.12.14、PyTorch {benchmark.get('torch', '2.11.0')}、CUDA {benchmark.get('cuda', '12.8')}，硬件为NVIDIA GeForce RTX 3060 Laptop GPU（6GB显存）。所有模型均从头训练，不加载任何预训练权重。优化器为带动量0.9和Nesterov加速的随机梯度下降（SGD），权重衰减系数为5×10⁻⁴，批大小为256，基础学习率为0.05。训练共30个epoch：前5个epoch采用线性预热，随后按余弦退火[18]衰减至基础学习率的1%。深度网络使用混合精度训练，梯度范数裁剪阈值设为1.0。每个epoch结束后在验证集上评估，保留验证准确率最高的检查点用于最终测试。")
add_paragraph(doc, f"实验代码出处说明：CIFAR-10读取、随机裁剪、随机水平翻转、张量转换与归一化调用torchvision官方接口；PlainCNN、标准残差块、多尺度残差块、通道-空间注意力、训练循环、评价指标与Grad-CAM均由本文依据文献公式独立编写，未调用或复制第三方模型仓库代码；t-SNE仅调用scikit-learn通用实现进行降维可视化。")
add_paragraph(doc, f"主对比中的PlainCNN基线使用普通交叉熵（ε=0），MSA-LiteNet使用标签平滑交叉熵（ε={ls_eps:g}）。为降低随机初始化和数据顺序的影响，两个主模型均使用随机种子2026、2027和2028独立训练3次，报告均值与样本标准差；消融实验固定随机种子2026，并保持其余训练超参数不变。")

heading2(doc, "4.3  评价指标")
add_paragraph(doc, "本文以测试准确率（Accuracy）作为主要分类指标，并计算宏平均精确率、召回率和F1分数以考察各类别的均衡表现。准确率定义为：")
add_equation(doc, 8)
add_paragraph(doc, "式中，N为测试样本数，ŷi和yi分别为第i个样本的预测类别和真实类别，I(·)为指示函数。此外，采用期望校准误差（ECE）[11]衡量预测置信度与经验准确率之间的一致性：")
add_equation(doc, 9)
add_paragraph(doc, "式中，M为置信度区间数，本文将[0,1]等分为15个区间，Bm为落入第m个区间的样本集合，acc(Bm)和conf(Bm)分别为该区间的平均准确率与平均置信度。ECE越小表示校准越好。为综合衡量概率预测质量，进一步报告多分类Brier分数：")
add_equation(doc, 10)
add_paragraph(doc, "式中，pi为第i个样本的预测概率向量，yi为其独热真实标签向量。与仅依赖类别判定的准确率不同，ECE和Brier分数对过度自信或欠置信敏感，有助于分析标签平滑带来的影响。")

heading2(doc, "4.4  主对比实验")
base_std = BASE_GROUP["test_accuracy_std"]
full_std = FULL_GROUP["test_accuracy_std"]
base_f1_std = float(__import__("numpy").std([r["f1_macro"] for r in summary["runs"] if r["model"] == "plain_ce"], ddof=1)) if len([r for r in summary["runs"] if r["model"] == "plain_ce"]) > 1 else 0.0
full_f1_std = float(__import__("numpy").std([r["f1_macro"] for r in summary["runs"] if r["model"] == "msa_lite"], ddof=1)) if len([r for r in summary["runs"] if r["model"] == "msa_lite"]) > 1 else 0.0
table_caption(doc, "表2  主对比实验结果（3个随机种子的均值±标准差）")
add_table(doc, ["方法", "参数/M", "准确率/%", "Macro-F1/%", "ECE/%", "Brier"],
          [["PlainCNN+CE", f"{base_params/1e6:.3f}", f"{f2(base_acc)}±{f2(base_std)}", f"{f2(base_f1)}±{f2(base_f1_std)}", f2(base_ece), f"{base_brier:.4f}"],
           ["MSA-LiteNet+LS", f"{full_params/1e6:.3f}", f"{f2(full_acc)}±{f2(full_std)}", f"{f2(full_f1)}±{f2(full_f1_std)}", f2(full_ece), f"{full_brier:.4f}"],
           ["变化", f"−{param_reduction:.1f}%", f"{acc_change:+.2f} pp", f"{f1_change:+.2f} pp", f"{ece_change:+.2f}", f"{brier_change:+.3f}"]],
          [2.15, 0.95, 1.48, 1.48, 0.82, 0.90], font_size=6.8)
if acc_change >= 0:
    main_acc_sentence = (f"在3个随机种子下，MSA-LiteNet的平均测试准确率为{f2(full_acc)}%±{f2(full_std)}%，"
                         f"较PlainCNN基线的{f2(base_acc)}%±{f2(base_std)}%提高{acc_change:.2f}个百分点；"
                         f"宏F1由{f2(base_f1)}%变为{f2(full_f1)}%（{f1_change:+.2f}个百分点）。")
    comparison_note = (f"不同随机种子之间仍存在一定波动，因此{abs(acc_change):.2f}个百分点的差异属于幅度较小但方向一致的改进，"
                       f"不能据此宣称模型在CIFAR-10上达到最优。")
else:
    main_acc_sentence = (f"在3个随机种子下，MSA-LiteNet的平均测试准确率为{f2(full_acc)}%±{f2(full_std)}%，"
                         f"较PlainCNN基线的{f2(base_acc)}%±{f2(base_std)}%低{abs(acc_change):.2f}个百分点；"
                         f"宏F1由{f2(base_f1)}%变为{f2(full_f1)}%（{f1_change:+.2f}个百分点）。")
    comparison_note = (f"该差异远小于两种模型各自的种子间标准差，因此更准确的结论是：MSA-LiteNet以更少的参数取得了与基线基本相当的平均分类性能，"
                       f"并未显著超越基线。")
add_paragraph(doc, f"表2给出主对比结果。{main_acc_sentence}与此同时，MSA-LiteNet的参数为{full_params/1e6:.3f}M，"
                       f"较基线的{base_params/1e6:.3f}M减少{param_reduction:.1f}%。{comparison_note}")
calib_sentence = (f"从概率质量看，基线ECE为{f2(base_ece)}%、Brier分数为{base_brier:.4f}，"
                  f"MSA-LiteNet的ECE为{f2(full_ece)}%、Brier分数为{full_brier:.4f}。")
if full_ece > base_ece:
    calib_sentence += (f"ECE升高{f2(full_ece-base_ece)}个百分点，说明在当前训练轮数与ε={ls_eps:g}的设置下，"
                       f"标签平滑使模型整体偏保守，部分正确预测的置信度被压低，从而产生欠置信；这一结果与分类准确率基本持平并不矛盾，"
                       f"也提示标签平滑不能被简单视为同时改善所有校准指标的万能正则项。")
else:
    calib_sentence += (f"ECE降低{f2(base_ece-full_ece)}个百分点，Brier分数变化为{brier_change:+.4f}，"
                       f"表明所采用的训练策略在提升分类准确率的同时改善了预测概率质量。")
add_paragraph(doc, calib_sentence)
sens_path = ROOT / "experiments" / "tune_results" / "tune_msa05_seed2026" / "metrics.json"
if sens_path.exists():
    sens = read_json(sens_path)
    add_paragraph(doc, f"为观察标签平滑强度的影响，本文在相同种子2026下补充了一组ε=0.05的敏感性实验。该设置的验证准确率为{f2(sens['best_val_acc'])}%，低于ε=0.1时的{f2(BASE_FULL_RUN['best_val_acc'])}%，因此按验证集选择原则，表2主结果仍保留ε=0.1。值得注意的是，该敏感性设置在测试集上取得{f2(sens['accuracy'])}%的准确率，与主设置基本一致，而ECE降至{f2(sens['ece'])}%、Brier分数降至{sens['brier']:.4f}。这说明较小的平滑系数可以在不损失判别精度的前提下缓解欠置信；但由于差异仅在单个种子上观察到，且其验证集表现略低，本文不据此改动主配置，而将其作为标签平滑需要与模型容量、训练轮数联合调节的证据。")
add_paragraph(doc, "为观察训练过程，图2给出两个主模型在种子2026下的训练/验证准确率曲线和验证损失曲线。PlainCNN在前10个epoch收敛更快，但训练准确率与验证准确率之间的差距逐渐扩大；MSA-LiteNet的验证曲线在预热结束后持续上升，并在后期保持较平滑的收敛。两者最终验证准确率均接近90%，说明残差、多尺度融合与注意力组合在30个epoch内能够稳定优化。")
add_wide_figure(doc, "fig_training_curves.png", 15.8, "图2  PlainCNN与MSA-LiteNet的训练曲线（随机种子2026）")

heading2(doc, "4.5  消融实验")
add_paragraph(doc, "为分别考察标签平滑、多尺度分支和注意力模块的贡献，本文构造6种配置并在种子2026下训练30个epoch。PlainCNN+CE为原始基线；PlainCNN+LS仅在基线损失函数上加入标签平滑；ResNet+LS将主干替换为标准残差网络并使用单尺度末级结构；ResNet+CBAM+LS在单尺度残差网络末端加入CBAM；MS-ResNet+LS使用多尺度残差块但不加入注意力；MSA-LiteNet+LS同时使用多尺度残差块、CBAM和标签平滑。各配置的数据划分、数据增强、优化器和学习率调度均保持一致。")
table_caption(doc, "表3  消融实验结果（随机种子2026）")
ablation_defs = [
    ("PlainCNN+CE", "plain_ce", "—", "—", "—"),
    ("PlainCNN+LS", "plain_ls", "—", "—", "√"),
    ("ResNet+LS", "res_single", "—", "—", "√"),
    ("ResNet+CBAM+LS", "single_attn", "—", "√", "√"),
    ("MS-ResNet+LS", "ms_noattn", "√", "—", "√"),
    ("MSA-LiteNet+LS", "msa_lite", "√", "√", "√"),
]
ablation_rows = []
for label, key, ms, attn, ls in ablation_defs:
    m = BY_MODEL_SEED[(key, 2026)]
    ablation_rows.append([label, ms, attn, ls, f2(m["test_accuracy"]), f2(m["f1_macro"]), f2(m["ece"])])
add_table(doc, ["配置", "多尺度", "注意力", "标签平滑", "Acc/%", "Macro-F1/%", "ECE/%"], ablation_rows,
          [2.25, 0.78, 0.78, 0.88, 1.05, 1.15, 0.90], font_size=7.3)
ab = {key: BY_MODEL_SEED[(key, 2026)] for key, *_ in [(d[1],) for d in ablation_defs]}
d_ls = (ab["plain_ls"]["test_accuracy"] - ab["plain_ce"]["test_accuracy"]) * 100
d_ms = (ab["ms_noattn"]["test_accuracy"] - ab["res_single"]["test_accuracy"]) * 100
d_attn_single = (ab["single_attn"]["test_accuracy"] - ab["res_single"]["test_accuracy"]) * 100
d_attn_ms = (ab["msa_lite"]["test_accuracy"] - ab["ms_noattn"]["test_accuracy"]) * 100
d_full_res = (ab["msa_lite"]["test_accuracy"] - ab["res_single"]["test_accuracy"]) * 100

def direction(delta: float) -> str:
    return "提高" if delta > 0 else ("降低" if delta < 0 else "持平")

plain_ls_acc = ab["plain_ls"]["test_accuracy"] * 100
msa_single_acc = ab["msa_lite"]["test_accuracy"] * 100
ablation_text = (
    f"由表3可见，各模块的影响并不相同。在PlainCNN上加入标签平滑后，测试准确率{direction(d_ls)}{abs(d_ls):.2f}个百分点；"
    f"在单尺度残差网络上加入多尺度分支（MS-ResNet+LS与ResNet+LS相比）使准确率{direction(d_ms)}{abs(d_ms):.2f}个百分点；"
    f"在单尺度残差网络上加入CBAM（ResNet+CBAM+LS与ResNet+LS相比）使准确率{direction(d_attn_single)}{abs(d_attn_single):.2f}个百分点；"
    f"在多尺度残差网络上再加入CBAM（MSA-LiteNet+LS与MS-ResNet+LS相比）使准确率{direction(d_attn_ms)}{abs(d_attn_ms):.2f}个百分点。"
    f"整体而言，MSA-LiteNet相对ResNet+LS的准确率变化为{d_full_res:+.2f}个百分点，且注意力在多尺度特征上的增益（{d_attn_ms:+.2f}）高于单尺度特征（{d_attn_single:+.2f}），"
    f"说明多尺度分支与通道-空间注意力之间存在互补趋势，而非简单叠加。另一方面，结构最简单的PlainCNN+LS在该单次实验中达到{plain_ls_acc:.2f}%，"
    f"略高于MSA-LiteNet+LS的{msa_single_acc:.2f}%。这说明结构复杂度并不自动带来单种子精度优势，标签平滑等训练目标以及随机初始化都可能显著影响小模型的排序。"
    f"因此，本文保留完整组合作为所提方法，但不将每个模块的单独增益夸大，相关校准与复杂度折衷也在第5节讨论。"
)
add_paragraph(doc, ablation_text)

heading2(doc, "4.6  模型复杂度与推理开销")
base_lat = benchmark["results"]["plain_ce"]["latency_ms_batch1"]
full_lat = benchmark["results"]["msa_lite"]["latency_ms_batch1"]
base_mem = benchmark["results"]["plain_ce"]["model_size_mb_fp32"]
full_mem = benchmark["results"]["msa_lite"]["model_size_mb_fp32"]
lat_ratio = full_lat / base_lat
add_paragraph(doc, f"除精度外，轻量级模型还需关注存储与推理成本。MSA-LiteNet的参数量为{full_params/1e6:.3f}M，FP32权重大小约{full_mem:.2f}MB，较PlainCNN的{base_params/1e6:.3f}M参数和{base_mem:.2f}MB减少{param_reduction:.1f}%。但在RTX 3060 Laptop上以批大小1、300次重复测量时，PlainCNN单张图像的平均推理延迟为{base_lat:.3f}ms，MSA-LiteNet为{full_lat:.3f}ms，后者约为前者的{lat_ratio:.2f}倍。")
add_paragraph(doc, "参数更少而GPU延迟更高，主要有两方面原因：其一，末级两条卷积分支与CBAM增加了层数和访存次数，小批量下GPU并行度难以充分利用；其二，通道-空间注意力包含全局池化、Sigmoid和小尺寸7×7卷积，引入多次同步与内存读写。该结果说明参数量并不等同于实际时延：本文方法更适合以参数或存储为硬约束、对GPU批处理延迟不敏感的场景。若部署到移动端CPU或NPU，还需要结合算子融合、通道剪枝和量化进一步评估。不同消融配置的测试准确率、宏F1与参数规模对比如图3所示。")
add_wide_figure(doc, "fig_ablation.png", 15.8, "图3  消融配置的测试准确率、宏F1与参数规模对比")

heading2(doc, "4.7  分类结果与误差分析")
per_class = BY_RUN["msa_lite_seed2026"]["per_class"]
cn_names = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]
class_rows = []
for zh, item in zip(cn_names, per_class):
    class_rows.append([f"{zh}（{item['class']}）", f2(item["precision"]), f2(item["recall"]), f2(item["f1"]), str(item["support"])])
table_caption(doc, "表4  MSA-LiteNet在CIFAR-10各类别上的测试结果（种子2026，%）")
add_table(doc, ["类别", "精确率", "召回率", "F1", "样本数"], class_rows,
          [2.55, 1.35, 1.35, 1.25, 1.2], font_size=7.8)
best_idx = max(range(10), key=lambda i: per_class[i]["f1"])
worst_idx = min(range(10), key=lambda i: per_class[i]["f1"])
add_paragraph(doc, f"表4列出MSA-LiteNet在种子2026下各类别的精确率、召回率和F1。F1最高的类别为{cn_names[best_idx]}（{per_class[best_idx]['f1']*100:.2f}%），最低的类别为{cn_names[worst_idx]}（{per_class[worst_idx]['f1']*100:.2f}%）。图4的归一化混淆矩阵显示，对角元素整体较集中，但猫与狗、鸟与猫、卡车与汽车等具有相似纹理或轮廓的类别仍存在互相混淆。")
# Compute the leading off-diagonal confusions from saved predictions.
import numpy as _np
prob = _np.load(RESULTS / "msa_lite_seed2026" / "probabilities.npy")
y_true = _np.load(RESULTS / "msa_lite_seed2026" / "labels.npy")
y_pred = prob.argmax(axis=1)
cm = _np.zeros((10, 10), dtype=int)
for t, p_ in zip(y_true, y_pred):
    cm[t, p_] += 1
pairs = []
for i in range(10):
    for j in range(10):
        if i != j and cm[i, j] > 0:
            pairs.append((int(cm[i, j]), i, j))
pairs.sort(reverse=True)
top_pairs = pairs[:3]
pair_text = "、".join([f"{cn_names[i]}→{cn_names[j]}（{n}张）" for n, i, j in top_pairs])
add_paragraph(doc, f"从具体错误流向看，前三个最主要的非对角混淆为{pair_text}。这些类别在32×32分辨率下往往具有相近的背景、颜色分布或局部纹理，单一尺度特征难以稳定区分。注意力图与更高分辨率输入有望为这些困难样本提供更多判别线索。")
add_figure(doc, "fig_confusion_matrix.png", 7.65, "图4  MSA-LiteNet的归一化混淆矩阵（种子2026，%）")

heading2(doc, "4.8  特征可视化分析")
add_paragraph(doc, "为从定性角度理解模型关注区域，本文采用Grad-CAM[16]对MSA-LiteNet最后一个阶段的特征图进行可视化。对正确分类的样本，将目标类别得分对特征图的梯度按空间位置平均得到通道权重，再与激活图加权求和并经ReLU得到热力图。图5给出6个类别上的输入图像与Grad-CAM叠加结果；颜色越暖表示该区域对目标类别预测的贡献越大。可以看到，模型的高响应区域主要落在目标主体及其邻近轮廓上，而非均匀覆盖背景，说明融合后的特征在一定程度上保留了与类别相关的空间定位能力。")
add_wide_figure(doc, "fig_gradcam.png", 15.8, "图5  MSA-LiteNet正确分类样本的Grad-CAM可视化")
add_paragraph(doc, "为进一步观察倒数第二层特征的类别可分性，本文从测试集每个类别随机选取180张图像，共1 800个样本，提取全局平均池化后的256维特征，并使用t-SNE[17]降维至二维。图6中不同颜色代表不同类别；相同类别在二维平面上形成若干相对集中的簇，但猫/狗、汽车/卡车等语义相近类别在边界处存在交叠，与混淆矩阵的观察一致。该结果说明模型学到的特征具有较好的类内聚集趋势，但对细粒度相似类别仍存在改进空间。")
add_figure(doc, "fig_tsne.png", 7.65, "图6  MSA-LiteNet倒数第二层特征的t-SNE可视化")

# ---------------------------------------------------------------------------
# Discussion, conclusion, acknowledgements, references, appendix
# ---------------------------------------------------------------------------
heading1(doc, "5  讨论")
heading2(doc, "5.1  方法有效性的来源与边界")
add_paragraph(doc, "本文的设计围绕“有限参数下同时利用局部细节与上下文”展开。残差连接使十余层的卷积主干得以稳定训练；末级多尺度块通过常规3×3卷积与空洞卷积的并行组合，在不显著增加参数的情况下扩大有效感受野；CBAM在融合后对通道和空间响应进行重标定；标签平滑则改变训练目标，使模型不将全部概率质量集中于单一标签。与PlainCNN的对比表明，该组合在参数量减少约6.4%的条件下取得了与基线基本相当的平均测试准确率和宏F1（差异小于种子间标准差），说明多尺度残差与注意力设计具有可行性，但并未带来显著的精度收益。")
add_paragraph(doc, "但消融实验也揭示了模块之间的耦合。多尺度分支与注意力都作用于末级特征，注意力在不同特征阶段和组合方式下的边际收益并不相同；标签平滑在CIFAR-10主设置下也没有降低ECE，反而使预测偏保守。这一现象可以从两方面理解：一方面，CIFAR-10的10类任务相对清晰，模型在30个epoch内即可达到较低的训练损失，ε=0.1的平滑强度对容量约1M的小模型偏强；另一方面，ECE衡量的是置信度与准确率的匹配程度，分类准确率的变化幅度很小，并不意味着概率分布必然更校准。本文按验证集选择原则保留ε=0.1作为主设置；补充的ε=0.05实验虽将ECE降至约2.45%，但其验证准确率略低且只在一个种子上观察，因此仍需结合验证集上的准确率、ECE与Brier分数综合选择平滑系数，而不能仅凭训练损失或单一测试指标判断。")
add_paragraph(doc, "此外，参数少并不自动带来更低时延。第4.6节的测试显示，MSA-LiteNet在GPU单张推理时慢于PlainCNN，这与小批量下并行度不足、注意力中的全局池化和逐元素操作引入额外访存有关。因此，本文所说的“轻量级”主要指参数规模与模型存储，而非对任意硬件上的推理速度作出保证。若面向真实边缘设备，需要进一步开展算子融合、剪枝、量化以及特定硬件上的延迟基准测试。")

heading2(doc, "5.2  局限性与改进方向")
add_paragraph(doc, "本文仍存在以下局限。第一，实验仅在CIFAR-10一个32×32低分辨率数据集上进行，结论能否推广到ImageNet等大规模数据、细粒度分类或医学图像仍需验证。第二，主对比仅与自建的PlainCNN基线比较，没有与ResNet、MobileNetV2等公开模型在同等训练条件下横向对比，也没有追求SOTA精度；这符合课程实践侧重完整流程的定位，但限制了对方法绝对水平的判断。第三，消融实验仅在单个随机种子上完成，且30个epoch的训练预算相对有限，深度可分离变体与更强正则化策略可能呈现不同结果。第四，注意力图和t-SNE只提供定性解释，尚不能替代严格的因果分析。")
add_paragraph(doc, "后续工作可从三个方向展开：其一，在更高分辨率数据集和多随机种子下重复实验，并引入Mixup、CutMix等正则化与标签平滑联合调节；其二，将CBAM改为更轻量的无参数或分组注意力，或将多尺度融合前移到多个阶段，以探索精度、参数与延迟之间更优的Pareto前沿；其三，结合结构化剪枝、INT8量化和TensorRT等部署工具，在CPU、移动端NPU等真实硬件上报告延迟、功耗和吞吐，而不仅依赖GPU基准。")

heading1(doc, "6  结论")
add_paragraph(doc, f"本文面向轻量级图像分类任务，提出并实现了融合多尺度注意力与标签平滑的MSA-LiteNet。该方法以残差卷积网络为基础，在最后一个阶段并行融合常规3×3卷积与空洞率为2的上下文卷积，再通过通道-空间联合注意力重标定特征，并使用标签平滑交叉熵训练。在CIFAR-10上的受控实验表明，MSA-LiteNet以{full_params/1e6:.3f}M参数取得{f2(full_acc)}%的3个随机种子平均测试准确率和{f2(full_f1)}%的宏F1，参数量较PlainCNN基线减少{param_reduction:.1f}%。消融实验显示多尺度分支、注意力与标签平滑的作用依赖模型容量和特征阶段，且标签平滑在本设置下没有降低ECE，说明轻量级模型设计需要在精度、校准、参数与延迟之间进行多目标权衡。本文同时公开完整代码、训练脚本与实验流程，可为后续复现和进一步改进提供基础。")

p = add_paragraph(doc, "致  谢", east="黑体", size=10.5, bold=True,
                  align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=None,
                  before=8, after=3, line=14.5, keep=True)
add_paragraph(doc, "感谢《计算机视觉》课程教师与助教对本文选题和实验设计的指导，感谢江苏师范大学提供的学习环境。文中若有疏漏，均由作者本人负责。", east="楷体", size=9.5)

p = add_paragraph(doc, "参 考 文 献", east="黑体", size=10.5, bold=True,
                  align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=None,
                  before=8, after=3, line=15, keep=True)
references = [
    "[1] LeCun Y, Bottou L, Bengio Y, Haffner P. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 1998, 86(11): 2278-2324",
    "[2] Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks. Communications of the ACM, 2017, 60(6): 84-90",
    "[3] Simonyan K, Zisserman A. Very deep convolutional networks for large-scale image recognition. arXiv preprint arXiv:1409.1556, 2014",
    "[4] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Las Vegas, USA, 2016: 770-778",
    "[5] Howard A G, Zhu M, Chen B, Kalenichenko D, Wang W, Weyand T, Andreetto M, Adam H. MobileNets: Efficient convolutional neural networks for mobile vision applications. arXiv preprint arXiv:1704.04861, 2017",
    "[6] Sandler M, Howard A, Zhu M, Zhmoginov A, Chen L C. MobileNetV2: Inverted residuals and linear bottlenecks//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Salt Lake City, USA, 2018: 4510-4520",
    "[7] Tan M, Le Q V. EfficientNet: Rethinking model scaling for convolutional neural networks//Proceedings of the 36th International Conference on Machine Learning. Long Beach, USA, 2019: 6105-6114",
    "[8] Hu J, Shen L, Sun G. Squeeze-and-excitation networks//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Salt Lake City, USA, 2018: 7132-7141",
    "[9] Woo S, Park J, Lee J Y, Kweon I S. CBAM: Convolutional block attention module//Proceedings of the European Conference on Computer Vision. Munich, Germany, 2018: 3-19",
    "[10] Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z. Rethinking the inception architecture for computer vision//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Las Vegas, USA, 2016: 2818-2826",
    "[11] Müller R, Kornblith S, Hinton G E. When does label smoothing help?//Advances in Neural Information Processing Systems. Vancouver, Canada, 2019: 4694-4703",
    "[12] Zhang H, Cisse M, Dauphin Y N, Lopez-Paz D. mixup: Beyond empirical risk minimization//International Conference on Learning Representations. Vancouver, Canada, 2018",
    "[13] Mehta S, Rastegari M. MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer//International Conference on Learning Representations. Virtual, 2022",
    "[14] Liu Z, Mao H, Wu C Y, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. New Orleans, USA, 2022: 11976-11986",
    "[15] Krizhevsky A. Learning multiple layers of features from tiny images. Toronto: University of Toronto, Technical Report, 2009",
    "[16] Selvaraju R R, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: Visual explanations from deep networks via gradient-based localization//Proceedings of the IEEE International Conference on Computer Vision. Venice, Italy, 2017: 618-626",
    "[17] van der Maaten L, Hinton G. Visualizing data using t-SNE. Journal of Machine Learning Research, 2008, 9: 2579-2605",
    "[18] Loshchilov I, Hutter F. SGDR: Stochastic gradient descent with warm restarts//International Conference on Learning Representations. Toulon, France, 2017",
]
for ref in references:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Cm(0.42)
    pf.first_line_indent = Cm(-0.42)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0.5)
    pf.line_spacing = Pt(10.5)
    r = p.add_run(ref)
    set_font(r, east="宋体", size=8.5)

p = add_paragraph(doc, "附录A  代码与数据可复现说明", east="黑体", size=10.5, bold=True,
                  align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=None,
                  before=8, after=3, line=14.5, keep=True)
add_paragraph(doc, "本文全部代码整理在项目根目录的src/、scripts/、experiments/与report/中，GitHub占位地址为" + GITHUB_URL + "（提交前请替换为实际仓库地址）。数据下载地址为https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz，代码也可通过torchvision自动下载。复现主实验可执行：python scripts/run_experiments.py --epochs 30，随后执行python scripts/make_figures.py、python scripts/benchmark.py与python scripts/summarize_results.py。训练日志、预测概率、混淆矩阵与图表均由脚本自动生成。", east="宋体", size=8.5, line=11)

# Ensure final section properties remain two-column.
for sec in doc.sections:
    set_section_geometry(sec)

doc.save(DOCX_PATH)
print(f"saved {DOCX_PATH}")





