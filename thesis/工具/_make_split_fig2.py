# -*- coding: utf-8 -*-
"""小论文 图5：四种划分下的准确率对比（修正负号与标注）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\智能运维\tf轴承故障诊断\thesis\figures"
os.makedirs(OUT, exist_ok=True)

DATA = [
    ("A\n同轴承·跨工况", 83.45, 78.28, None),
    ("C\n不同轴承·同工况", 54.82, 80.06, 2.29),
    ("D\n不同轴承·跨工况", 57.21, 80.08, None),
    ("B\n不同轴承·跨工况\n(子型失衡)", 48.79, 68.69, None),
]
CLR_T = "#4C9F70"
CLR_E = "#E8743B"

fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=300)
x = np.arange(len(DATA))
w = 0.33

tv = [d[1] for d in DATA]
ev = [d[2] for d in DATA]
te = [d[3] if d[3] else 0 for d in DATA]

ax.bar(x - w / 2, tv, w, yerr=te, capsize=4, color=CLR_T, edgecolor="white",
       linewidth=0.8, label="时域波形（8192 点）",
       error_kw=dict(elinewidth=1.0, ecolor="#2E6B4A"))
ax.bar(x + w / 2, ev, w, color=CLR_E, edgecolor="white", linewidth=0.8,
       label="包络阶次谱（256 点）")

for i, (t, e) in enumerate(zip(tv, ev)):
    ax.text(i - w / 2, t + 2.0, f"{t:.2f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + w / 2, e + 2.0, f"{e:.2f}", ha="center", va="bottom", fontsize=9)

# 差值标注（放在柱顶上方的空白处，白底）
diffs = [("-28.63", 1), ("-26.23", 2), ("-34.66", 3)]
for txt, i in diffs:
    ax.annotate(txt, xy=(i - w / 2, tv[i] + 8.5), ha="center", fontsize=9.5,
                color="#1F6B42", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor="#1F6B42", linewidth=0.8))

ax.axhline(50, color="#CCCCCC", linestyle=":", linewidth=0.9, zorder=0)
ax.set_xticks(x)
ax.set_xticklabels([d[0] for d in DATA], fontsize=9.5)
ax.set_ylabel("目标域准确率 / %", fontsize=11)
ax.set_ylim(0, 104)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(fontsize=9.5, frameon=False, loc="upper right")

fig.text(0.5, -0.02, "注：仅划分 C 的时域为 3 个种子的均值 ± 标准差，其余为单次运行",
         ha="center", fontsize=8.2, color="#777777")

fig.tight_layout()
p = os.path.join(OUT, "图2_四种划分对比.png")
fig.savefig(p, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("已生成:", p, os.path.getsize(p), "bytes")
