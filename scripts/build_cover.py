"""Build the editable course-design cover (transitional cover when official file is unavailable)."""
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "封面_课程设计.docx"


def set_font(run, name="宋体", size=10.5, bold=False, color=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), name)
    if color:
        run.font.color.rgb = color


def bottom_border(paragraph, size="12", color="1F4E79"):
    ppr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    ppr.append(borders)


def set_cell_border_bottom(cell, size="8", color="000000"):
    tcpr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    tcpr.append(borders)


doc = Document()
section = doc.sections[0]
section.page_width = Cm(21)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.6)
section.bottom_margin = Cm(2.5)
section.left_margin = Cm(2.8)
section.right_margin = Cm(2.8)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(24)
p.paragraph_format.space_after = Pt(8)
r = p.add_run("江苏师范大学")
set_font(r, "黑体", 30, True)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(4)
r = p.add_run("JIANGSU NORMAL UNIVERSITY")
set_font(r, "Times New Roman", 11, False)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(4)
p.paragraph_format.space_after = Pt(24)
bottom_border(p, "18")
r = p.add_run("计算机视觉课程-课程设计")
set_font(r, "黑体", 24, True)

for _ in range(2):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 1.35
p.paragraph_format.space_after = Pt(12)
r = p.add_run("融合多尺度注意力与标签平滑的\n轻量级图像分类方法")
set_font(r, "黑体", 22, True)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(34)
r = p.add_run("A Lightweight Image Classification Method Combining\nMulti-Scale Attention and Label Smoothing")
set_font(r, "Times New Roman", 13, False)

table = doc.add_table(rows=7, cols=2)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.autofit = False
widths = [Cm(3.6), Cm(8.6)]
labels = ["学    院", "专    业", "班    级", "学    号", "姓    名", "指导教师", "完成日期"]
values = ["计算机科学与技术学院", "人工智能", "2班", "1032012626129", "马伟驰", "赵礼", "2026 年 12 月"]
for i, (label, value) in enumerate(zip(labels, values)):
    row = table.rows[i]
    row.height = Cm(1.05)
    for j, text in enumerate([label + "：", value]):
        cell = row.cells[j]
        cell.width = widths[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        set_font(r, "宋体" if j == 0 else "宋体", 15 if j == 0 else 15, j == 0)
        if j == 1:
            set_cell_border_bottom(cell)

for _ in range(2):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("二〇二六年十二月")
set_font(r, "宋体", 14, False)

# Remove table borders except the manual bottom lines.
tbl_pr = table._tbl.tblPr
borders = OxmlElement("w:tblBorders")
for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
    elem = OxmlElement(f"w:{edge}")
    elem.set(qn("w:val"), "nil")
    borders.append(elem)
tbl_pr.append(borders)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(f"saved {OUT}")

