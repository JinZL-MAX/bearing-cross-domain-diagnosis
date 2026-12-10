# -*- coding: utf-8 -*-
"""2b 最终微调"""
P = r"D:\智能运维\tf轴承故障诊断\thesis\工具\draw_visio_split.ps1"
s = open(P, encoding="utf-8").read()

FIX = [
    # 准则框：缩窄并左移
    ("@{ x = 18;  t =", "@{ x = 18;  t ="),
    ("@{ x = 76;  t =", "@{ x = 75;  t ="),
    ("@{ x = 134; t =", "@{ x = 132; t ="),
    ("-w 52 -h 16 -lines $rr.t", "-w 50 -h 16 -lines $rr.t"),
    # 公式框：三行，去掉解释
    ("-lines @('加权预测', 'Â = Σ n·r / Σ n', 'n 为目标样本数，r 为该类平均召回')",
     "-lines @('加权预测', 'Â = Σ n·r / Σ n', '以 LOBO 加权召回预估')"),
]
n = 0
for a, b in FIX:
    if a in s:
        s = s.replace(a, b)
        n += 1
open(P, "w", encoding="utf-8").write(s)
print(f"{n}/{len(FIX)} 处已修")
