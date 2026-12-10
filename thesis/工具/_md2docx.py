# -*- coding: utf-8 -*-
"""把第 5 章的 Markdown 转成 Word 初稿（标题层级 + 表格 + 加粗 + 中文字体）"""
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Cm


SRC = sys.argv[1] if len(sys.argv) > 1 else r"D:\智能运维\tf轴承故障诊断\thesis\ch05_实验与分析.md"
DST = sys.argv[2] if len(sys.argv) > 2 else r"D:\智能运维\tf轴承故障诊断\thesis\第5章_实验与分析_初稿.docx"


def set_run_font(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)


def latex_to_text(s):
    """把行内 LaTeX 转成可读的 Unicode 文本"""
    reps = [
        (r"\varepsilon", "ε"), (r"\epsilon", "ε"), (r"\mu", "μ"), (r"\sigma", "σ"),
        (r"\gamma", "γ"), (r"\beta", "β"), (r"\nu", "ν"), (r"\Delta", "Δ"),
        (r"\cdot", "·"), (r"\odot", "⊙"), (r"\cdots", "…"), (r"\ldots", "…"),
        (r"\times", "×"), (r"\sum", "Σ"), (r"\sqrt", "√"), (r"\quad", " "),
        (r"\top", "T"), (r"\hat", ""), (r"\tilde", ""), (r"\overline", ""),
        (r"\left", ""), (r"\right", ""), (r"\lfloor", "⌊"), (r"\rfloor", "⌋"),
        (r"\mathbf", ""), (r"\mathcal", ""), (r"\mathrm", ""), (r"\boldsymbol", ""),
    ]
    for a, b in reps:
        s = s.replace(a, b)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("_", "_").replace("^", "^")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


_EQ_DIR = os.path.join(os.path.dirname(SRC), "figures", "_eq")
_EQ_COUNT = [0]


def render_formula(latex):
    """把显示公式渲染成 png，返回路径"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(_EQ_DIR, exist_ok=True)
    _EQ_COUNT[0] += 1
    path = os.path.join(_EQ_DIR, f"eq{_EQ_COUNT[0]:03d}.png")
    fig = plt.figure(figsize=(0.5, 0.5))
    fig.text(0, 0, f"${latex}$", fontsize=12, ha="left", va="bottom")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.02,
                transparent=False, facecolor="white")
    plt.close(fig)
    return path


UPRIGHT_WORDS = {"LN", "FFN", "MHA", "GELU", "softmax", "Attention", "MultiHead",
                 "Concat", "Adam", "patch", "Transformer", "LayerNorm"}


def add_inline_math(par, latex, size=12, base_bold=False):
    """行内公式：字母斜体（函数名等保持正体），数字与符号正体"""
    txt = latex_to_text(latex)
    for part in re.findall(r"[A-Za-z]+|[^A-Za-z]+", txt):
        if not part:
            continue
        r = par.add_run(part)
        set_run_font(r, size=size, bold=base_bold)
        if re.fullmatch(r"[A-Za-z]+", part) and part not in UPRIGHT_WORDS:
            r.font.italic = True


def add_runs(par, text, size=12, base_bold=False):
    """处理 **加粗**、$行内公式$ 与普通文本"""
    parts = re.split(r"(\*\*[^*]+\*\*|\$[^$]+\$)", text)
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            r = par.add_run(p[2:-2])
            set_run_font(r, size=size, bold=True)
        elif p.startswith("$") and p.endswith("$") and len(p) > 2:
            add_inline_math(par, p[1:-1], size=size, base_bold=base_bold)
        else:
            r = par.add_run(p)
            set_run_font(r, size=size, bold=base_bold)


def parse_table(lines):
    rows = []
    for ln in lines:
        s = ln.strip().strip("|")
        cells = [c.strip() for c in s.split("|")]
        rows.append(cells)
    # 去掉分隔行（---|---）
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c or "") for c in r)]
    return rows


def main():
    doc = Document()
    # 页边距
    for sec in doc.sections:
        sec.top_margin = Cm(2.54)
        sec.bottom_margin = Cm(2.54)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.6)

    text = open(SRC, encoding="utf-8").read()
    lines = text.splitlines()

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()

        if not s:
            i += 1
            continue

        # 显示公式块：$$ ... $$
        if s.startswith("$$"):
            if s == "$$":
                i += 1
                block = []
                while i < n and lines[i].strip() != "$$":
                    block.append(lines[i].strip())
                    i += 1
                i += 1
                latex = " ".join(x for x in block if x)
            else:
                latex = s.strip("$").strip()
                i += 1
            if latex:
                img = render_formula(latex)
                w_px, _ = png_size(img)
                width_cm = min(15.0, w_px / 200 * 2.54)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                p.add_run().add_picture(img, width=Cm(width_cm))
            continue

        # 表格块
        if s.startswith("|"):
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = parse_table(block)
            if rows:
                ncol = max(len(r) for r in rows)
                tab = doc.add_table(rows=len(rows), cols=ncol)
                tab.style = "Table Grid"
                tab.alignment = WD_TABLE_ALIGNMENT.CENTER
                for ri, row in enumerate(rows):
                    for ci in range(ncol):
                        cell = tab.cell(ri, ci)
                        cell.text = ""
                        p = cell.paragraphs[0]
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        val = row[ci] if ci < len(row) else ""
                        add_runs(p, val, size=10.5, base_bold=(ri == 0))
                # 表后空一行
                doc.add_paragraph()
            continue

        # 图片块：![图题](路径)；#eq|N-x 表示带编号的显示公式
        if s.startswith("!["):
            mimg = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            if mimg:
                alt, rel = mimg.group(1).strip(), mimg.group(2)
                base = os.path.dirname(SRC)
                img_path = rel if os.path.isabs(rel) else os.path.join(base, rel)
                if os.path.exists(img_path):
                    if alt.startswith("#eq|"):
                        num = alt[4:]
                        w_px, _ = png_size(img_path)
                        width_cm = min(13.4, w_px / 200 * 2.54)
                        tab = doc.add_table(rows=1, cols=2)
                        tab.alignment = WD_TABLE_ALIGNMENT.CENTER
                        c0, c1 = tab.rows[0].cells
                        c0.width = Cm(13.4)
                        c1.width = Cm(1.6)
                        p0 = c0.paragraphs[0]
                        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p0.paragraph_format.space_before = Pt(4)
                        p0.paragraph_format.space_after = Pt(4)
                        p0.add_run().add_picture(img_path, width=Cm(width_cm))
                        p1 = c1.paragraphs[0]
                        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                        r = p1.add_run(f"({num})")
                        set_run_font(r, size=11)
                    else:
                        p = doc.add_paragraph()
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p.add_run().add_picture(img_path, width=Cm(15.5))
                        cap = doc.add_paragraph()
                        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        add_runs(cap, alt, size=10.5, base_bold=True)
                        cap.paragraph_format.space_after = Pt(10)
                else:
                    print("图片不存在:", img_path)
            i += 1
            continue

        # 标题
        if s.startswith("### "):
            p = doc.add_paragraph()
            add_runs(p, s[4:], size=14, base_bold=True)
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
        elif s.startswith("## "):
            p = doc.add_paragraph()
            add_runs(p, s[3:], size=15, base_bold=True)
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(8)
        elif s.startswith("# "):
            p = doc.add_paragraph()
            add_runs(p, s[2:], size=18, base_bold=True)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(18)
        elif s.startswith("**表"):
            # 表题：居中，五号加粗
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, s, size=10.5, base_bold=True)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
        elif s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.0)
            add_runs(p, s[2:], size=10.5)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0.74)
            p.paragraph_format.line_spacing = 1.5
            add_runs(p, s, size=12)
        i += 1

    doc.save(DST)
    print("已生成:", DST)


if __name__ == "__main__":
    main()
