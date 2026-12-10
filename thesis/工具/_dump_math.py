# -*- coding: utf-8 -*-
"""提取学位论文里的所有 OMML 公式，打印其文本内容"""
import os
import re
import zipfile

from lxml import etree

DOC = r"D:\智能运维\tf轴承故障诊断\thesis\论文_全文.docx"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

z = zipfile.ZipFile(DOC)
root = etree.fromstring(z.read("word/document.xml"))

# 只取最外层 oMath（WPS 会嵌套两层 sdt，但 oMath 本身不嵌套）
maths = root.iter("{%s}oMath" % M)

out = []
for k, m in enumerate(maths, 1):
    txt = "".join(t.text or "" for t in m.iter("{%s}t" % M))
    out.append((k, txt.strip()))

print(f"共 {len(out)} 个 oMath\n")
for k, t in out:
    print(f"[{k:02d}] {t[:100]}")

# 保存索引
import json
json.dump([{"i": k, "text": t} for k, t in out],
          open(r"D:\智能运维\tf轴承故障诊断\thesis\_math_index.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n索引已保存: _math_index.json")
