# -*- coding: utf-8 -*-
"""生成第5章图5-2（LOBO 29 折柱状图）与图5-3（召回率 vs 幅值散点图）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, pearsonr

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\智能运维\tf轴承故障诊断\thesis\figures"
os.makedirs(OUT, exist_ok=True)

# 类别, LOBO 召回, RMS
DATA = [
    ("K001", 0, 100.00, 0.4021), ("K002", 0, 2.89, 0.2298), ("K003", 0, 100.00, 0.3618),
    ("K004", 0, 4.03, 0.1695), ("K005", 0, 18.39, 0.1974), ("K006", 0, 99.84, 0.3806),
    ("KI01", 1, 100.00, 0.6639), ("KI03", 1, 86.47, 0.2307), ("KI04", 1, 99.84, 0.3647),
    ("KI05", 1, 8.39, 0.2404), ("KI07", 1, 51.13, 0.2685), ("KI08", 1, 93.09, 0.3362),
    ("KI14", 1, 83.63, 0.2233), ("KI16", 1, 98.55, 0.3875), ("KI17", 1, 87.42, 0.2760),
    ("KI18", 1, 99.84, 0.3817), ("KI21", 1, 88.55, 0.2834),
    ("KA01", 2, 100.00, 0.5390), ("KA03", 2, 41.93, 0.3369), ("KA04", 2, 100.00, 0.4818),
    ("KA05", 2, 49.36, 0.2703), ("KA06", 2, 98.87, 0.2512), ("KA07", 2, 99.84, 0.2193),
    ("KA08", 2, 98.55, 0.2308), ("KA09", 2, 99.52, 0.2409), ("KA15", 2, 13.71, 0.2037),
    ("KA16", 2, 100.00, 0.6000), ("KA22", 2, 30.06, 0.1864), ("KA30", 2, 23.71, 0.3523),
]
CLS_NAME = {0: "健康", 1: "内圈", 2: "外圈"}
CLR = {0: "#E8743B", 1: "#4C9F70", 2: "#5B7DB1"}

# ---------- 图5-2：29 折柱状图 ----------
d = sorted(DATA, key=lambda x: -x[2])
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=300)
xs = np.arange(len(d))
ax.bar(xs, [r[2] for r in d], color=[CLR[r[1]] for r in d],
       edgecolor="white", linewidth=0.6, width=0.72)
mean_v = np.mean([r[2] for r in DATA])
ax.axhline(mean_v, color="#888888", linestyle="--", linewidth=1.2)
ax.text(len(d) - 0.4, mean_v + 3, f"均值 {mean_v:.2f}%", ha="right", va="bottom",
        fontsize=9, color="#555555")
ax.axhline(90, color="#CCCCCC", linestyle=":", linewidth=0.9)
ax.axhline(30, color="#CCCCCC", linestyle=":", linewidth=0.9)
ax.set_xticks(xs)
ax.set_xticklabels([r[0] for r in d], rotation=60, fontsize=8.5)
ax.set_ylabel("目标域召回率 / %", fontsize=10.5)
ax.set_xlabel("留出的轴承（按召回率降序）", fontsize=10.5)
ax.set_ylim(0, 108)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=CLR[c]) for c in (0, 1, 2)]
ax.legend(handles, [CLS_NAME[c] for c in (0, 1, 2)], fontsize=9, frameon=False,
          loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.12))
fig.tight_layout()
p2 = os.path.join(OUT, "图5-2_LOBO各折召回.png")
fig.savefig(p2, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("已生成:", p2)

# ---------- 图5-3：召回率 vs 均方根值 ----------
rms = np.array([r[3] for r in DATA])
rec = np.array([r[2] for r in DATA])
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=300)
for c in (0, 1, 2):
    m = np.array([r[1] == c for r in DATA])
    ax.scatter(rms[m], rec[m], s=52, c=CLR[c], edgecolor="white", linewidth=0.7,
               label=CLS_NAME[c], zorder=3)
ax.axhline(90, color="#CCCCCC", linestyle=":", linewidth=0.9, zorder=1)
ax.axhline(30, color="#CCCCCC", linestyle=":", linewidth=0.9, zorder=1)
ax.set_xlabel("轴承平均均方根值", fontsize=10.5)
ax.set_ylabel("目标域召回率 / %", fontsize=10.5)
ax.set_ylim(-4, 108)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
rho, _ = spearmanr(rms, rec)
r, p = pearsonr(rms, rec)
ax.text(0.03, 0.05, f"Spearman ρ = {rho:.3f}\nPearson r = {r:.3f}  (p = {p:.3f})",
        transform=ax.transAxes, fontsize=9, va="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#BBBBBB", linewidth=0.8))
ax.legend(fontsize=9, frameon=False, loc="upper left")
fig.tight_layout()
p3 = os.path.join(OUT, "图5-3_召回与幅值.png")
fig.savefig(p3, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("已生成:", p3)
