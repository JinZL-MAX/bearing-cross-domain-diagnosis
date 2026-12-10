# -*- coding: utf-8 -*-
"""审计：哪些实验脚本使用了划分 B（12/16），哪些使用划分 D（15/14）"""
import os
import re

D = r"D:\智能运维\tf轴承故障诊断\Paderborn\_实验"

# 划分 B 的源域特征：含 KI14 但不含 KI16（旧版）
B_OLD = re.compile(r'KI01.*KI03.*KI04.*KI14(?!.*KI16)', re.S)
B_NEW = re.compile(r'KI01.*KI16', re.S)
D_MAP = re.compile(r'KI14.*KI05.*KI17', re.S)
ALL29 = re.compile(r'ALL ?=|ALL29', re.S)


def read(p):
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return open(p, encoding=enc).read()
        except Exception:
            continue
    return ""


rows = []
for f in sorted(os.listdir(D)):
    if not f.endswith(".py"):
        continue
    s = read(os.path.join(D, f))
    flags = []
    if B_OLD.search(s) and "KI16" not in s:
        flags.append("划分B(旧12)")
    if B_NEW.search(s):
        flags.append("划分B(新13)")
    if D_MAP.search(s):
        flags.append("划分D")
    if ALL29.search(s):
        flags.append("ALL29")
    if not flags:
        flags.append("(无硬编码划分)")
    rows.append((f, ", ".join(flags)))

print(f"{'脚本':<30}{'划分'}")
print("-" * 78)
for f, fl in rows:
    print(f"{f:<30}{fl}")
