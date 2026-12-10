# -*- coding: utf-8 -*-
"""修 2b 的两个小瑕疵"""
P = r"D:\智能运维\tf轴承故障诊断\thesis\工具\draw_visio_split.ps1"
s = open(P, encoding="utf-8").read()

FIX = [
    ("@{ x = 16;  t =", "@{ x = 18;  t ="),
    ("@{ x = 136; t =", "@{ x = 134; t ="),
    ("-w 54 -h 16 -lines $rr.t", "-w 52 -h 16 -lines $rr.t"),
    ("'n 为某类目标样本数，r 为该类平均召回'", "'n 为目标样本数，r 为该类平均召回'"),
]
n = 0
for a, b in FIX:
    if a in s:
        s = s.replace(a, b)
        n += 1
        print(f"  OK  {a}")
    else:
        print(f"  未匹配  {a}")
open(P, "w", encoding="utf-8").write(s)
print(f"\n{n}/{len(FIX)} 处已修")
