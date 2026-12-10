# -*- coding: utf-8 -*-
"""
从母本（含 30 个 MathType 公式）提取 3-1 ~ 3-30 的公式对象，
搬进新生成的三章合并文档，替换对应图片。
第4章（4-x）与第5章（5-x）的公式保持图片，待用户后续录入。
"""
import copy
import re

from docx import Document
from docx.oxml.ns import qn

OLD = r"D:\智能运维\tf轴承故障诊断\thesis\_母本_备份.docx"
NEW = r"D:\智能运维\tf轴承故障诊断\thesis\论文_全文.docx"

M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def main():
    old = Document(OLD)
    sdts = []
    for s in old.element.body.iter(qn("w:sdt")):
        if s.find(f".//{M_NS}oMath") is None:
            continue
        # 跳过被其他 sdt 包裹的（WPS 会嵌套两层）
        parent = s.getparent()
        nested = False
        while parent is not None:
            if parent.tag == qn("w:sdt"):
                nested = True
                break
            parent = parent.getparent()
        if not nested:
            sdts.append(s)
    print(f"母本中找到 {len(sdts)} 个公式对象（已去嵌套）")

    new = Document(NEW)
    replaced = 0
    todo = []
    for tab in new.tables:
        if len(tab.rows) != 1 or len(tab.rows[0].cells) != 2:
            continue
        right = tab.rows[0].cells[1].text.strip()
        m = re.fullmatch(r"\((\d)-(\d+)\)", right)
        if not m:
            continue
        chap, num = int(m.group(1)), int(m.group(2))
        offset = {3: 0, 4: 30}.get(chap)      # 第3章 30 个在前，第4章 7 个紧随其后
        if offset is None:
            todo.append(f"{chap}-{num}")
            continue
        idx = offset + num - 1
        if idx >= len(sdts):
            print("  缺少公式对象:", right)
            continue
        cell = tab.rows[0].cells[0]
        p = cell.paragraphs[0]
        for child in list(p._element):
            if child.tag != f"{W_NS}pPr":
                p._element.remove(child)
        p._element.append(copy.deepcopy(sdts[idx]))
        replaced += 1

    new.save(NEW)
    print(f"已替换 {replaced} 个公式")
    print(f"其余保持图片、待录入：{todo}")


if __name__ == "__main__":
    main()
