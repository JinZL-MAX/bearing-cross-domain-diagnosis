# -*- coding: utf-8 -*-
"""解析 CNKI 导出的 RefWorks 题录"""
import os
import re
import sys

P = r"D:\智能运维\tf轴承故障诊断\thesis\参考文献\CNKI-20261205212435128.txt"

raw = open(P, encoding="utf-8", errors="ignore").read()
raw = raw.replace("\r\n", "\n").replace("\r", "\n")

records, cur = [], {}
for line in raw.split("\n"):
    if not line.strip():
        if cur:
            records.append(cur)
            cur = {}
        continue
    m = re.match(r"^([A-Za-z0-9]{2})\s(.*)$", line)
    if m:
        k, v = m.group(1).upper(), m.group(2).strip()
        cur[k] = v
if cur:
    records.append(cur)

recs = [r for r in records if r.get("T1")]
print(f"共解析 {len(recs)} 条题录\n")
for i, r in enumerate(recs, 1):
    au = r.get("A1", "").rstrip(";").split(";")
    first = au[0] if au else "?"
    n_au = len([a for a in au if a.strip()])
    print(f"{i:2d}. {first} 等（{n_au} 人）")
    print(f"    {r.get('T1','')}")
    print(f"    {r.get('JF','')} | {r.get('YR','')} | {r.get('VO','')}({r.get('IS','')}) : {r.get('OP','')}")
    if r.get("DO"):
        print(f"    DOI: {r.get('DO')}")
    print()
