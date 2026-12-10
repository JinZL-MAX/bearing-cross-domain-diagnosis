# -*- coding: utf-8 -*-
"""生成三章统一的公式清单，标注每章的编号与状态"""
import os
import re

BASE = r"D:\智能运维\tf轴承故障诊断\thesis"
FILES = [
    (2, "ch02_相关理论基础.md", 9),
    (3, "ch03_方法设计.md", 30),
    (4, "ch04_数据划分与评估.md", 7),
    (5, "ch05_实验与分析.md", 0),
]
DST = os.path.join(BASE, "公式清单_全部.md")


def extract(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    rows = []
    cur = ""
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        if s.startswith("### "):
            cur = s[4:].strip()
        elif s.startswith("## "):
            cur = s[3:].strip()
        if s == "$$":
            i += 1
            block = []
            while i < n and lines[i].strip() != "$$":
                block.append(lines[i].strip())
                i += 1
            i += 1
            latex = " ".join(x for x in block if x)
            if latex:
                rows.append((cur, latex))
            continue
        i += 1
    return rows


out = ["# 论文公式清单（第3章 ~ 第5章）", "",
       "> LaTeX 源码可直接粘贴进 MathType。",
       "> 🟢 已录入 = 文档中已是真公式；🔴 待录入 = 文档中仍是图片。", ""]

total = 0
for chap, fname, done in FILES:
    rows = extract(os.path.join(BASE, fname))
    if not rows:
        continue
    out.append(f"---\n\n# 第{chap}章（共 {len(rows)} 个公式）\n")
    for k, (sec, latex) in enumerate(rows, 1):
        mark = "🟢 已录入" if k <= done else "🔴 待录入"
        out.append(f"## 公式 ({chap}-{k})　{sec}　{mark}")
        out.append("")
        out.append("```latex")
        out.append(latex)
        out.append("```")
        out.append("")
    total += len(rows)

open(DST, "w", encoding="utf-8").write("\n".join(out))
print(f"共 {total} 个公式 -> {DST}")
for chap, fname, done in FILES:
    rows = extract(os.path.join(BASE, fname))
    if rows:
        print(f"  第{chap}章: {len(rows)} 个（已录入 {min(done, len(rows))}）")
