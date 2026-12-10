# -*- coding: utf-8 -*-
"""最终审计：图表引用、章节引用、章号与小节连续性、关键表述"""
import re
from collections import Counter

from docx import Document

DOC = r"D:\智能运维\tf轴承故障诊断\thesis\论文_全文.docx"
doc = Document(DOC)
paras = [p.text.strip() for p in doc.paragraphs]
heads = [(p.style.name, p.text.strip()) for p in doc.paragraphs if p.style.name.startswith("Heading")]
alltext = "\n".join(paras + [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows])

print("=== 1. 图表题与正文引用 ===")
caps = [t for t in paras if re.match(r"^(表|图)\d+-\d+", t) and not re.match(r"^表\d+-\d+中", t)]
print(f"  题注 {len(caps)} 个")
noref = []
for c in caps:
    name = re.match(r"^((?:表|图)\d+-\d+)", c).group(1)
    if len(re.findall(name + r"(?!\d)", alltext)) < 2:
        noref.append(name)
print(f"  正文未引用: {noref if noref else '无'}")

print("\n=== 2. 章节引用 ===")
Hs = {t.split()[0] for st, t in heads if re.match(r"^\d+\.\d", t)}
refs = set(re.findall(r"见\s*(\d+\.\d+(?:\.\d+)?)\s*节", alltext))
refs |= set(re.findall(r"按\s*(\d+\.\d+(?:\.\d+)?)\s*节", alltext))
print(f"  引用 {len(refs)} 个，缺失: {sorted(r for r in refs if r not in Hs) or '无'}")

print("\n=== 3. 章与小节顺序 ===")
seq = [t for st, t in heads if re.match(r"^(第\d+章|\d+\.\d)", t)]
for i in range(len(seq) - 1):
    a = seq[i].split()[0].rstrip(".")
    b = seq[i + 1].split()[0].rstrip(".")
    def key(s):
        if s.startswith("第"):
            return (int(re.search(r"\d+", s).group()), -1, -1)
        parts = [int(x) for x in s.split(".")]
        return (parts + [-1, -1])[:3]
    if key(b) < key(a):
        print(f"  顺序异常: {seq[i]} -> {seq[i+1]}")

print("\n=== 4. 关键表述 ===")
for kw in ["七项", "四项为负", "1.75 个百分点", "划分 D", "LOBO", "留一轴承"]:
    print(f"  「{kw}」: {alltext.count(kw)} 次")

print("\n=== 5. 各章标题 ===")
for st, t in heads:
    if st == "Heading 1":
        print("  ", t)
