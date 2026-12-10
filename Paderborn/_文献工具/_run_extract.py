# -*- coding: utf-8 -*-
"""在指定目录下按关键字找 PDF 并提取文本（避免中文路径经 argv 传递）"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pdf2txt import main as extract_main

BASE = r"D:\智能运维\tf轴承故障诊断"
PATTERN = "Siddique*.pdf"

matches = []
for root, dirs, files in os.walk(BASE):
    for fn in files:
        if fn.startswith("Siddique") and fn.endswith(".pdf"):
            matches.append(os.path.join(root, fn))

print("找到:", matches)
if not matches:
    print("未找到 PDF")
    sys.exit(1)

pdf = matches[0]
out = os.path.join(os.path.dirname(pdf), "Siddique_physics_guided.txt")
extract_main(pdf, out)
