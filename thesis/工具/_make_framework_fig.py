# -*- coding: utf-8 -*-
"""小论文 图1：诊断框架示意图（表示 -> 网络 -> 评估 一条链）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\智能运维\tf轴承故障诊断\thesis\figures"
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(11.0, 6.4), dpi=300)
ax.set_xlim(0, 118)
ax.set_ylim(0, 68)
ax.axis("off")

C_SIG = "#dae8fc"; E_SIG = "#6c8ebf"
C_NET = "#ffe6cc"; E_NET = "#d79b00"
C_EVA = "#d5e8d4"; E_EVA = "#82b366"


def box(x, y, w, h, text, fc, ec, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                linewidth=1.2, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal")


def arr(x1, y1, x2, y2, color="#444444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.4, color=color))


# ===== 标题带 =====
ax.add_patch(Rectangle((2, 62.5), 114, 4.5, facecolor="#f2f2f2", edgecolor="none"))
ax.text(59, 64.7, "跨轴承故障诊断框架", ha="center", va="center",
        fontsize=13, fontweight="bold", color="#1F3A5F")

# ===== 第一行：表示 =====
ax.text(3, 56.5, "① 表示", fontsize=11, fontweight="bold", color=E_SIG, va="center")
box(14, 51.5, 20, 9, "原始振动信号\n64 kHz, 8192 点", C_SIG, E_SIG)
arr(34.5, 56, 38.5, 56)
box(39, 51.5, 20, 9, "Hilbert 包络\n去除共振载波", C_SIG, E_SIG)
arr(59.5, 56, 63.5, 56)
box(64, 51.5, 21, 9, "阶次重采样\n0~20 阶 → 256 点", C_SIG, E_SIG)
arr(85.5, 56, 89.5, 56)
box(90, 51.5, 22, 9, "L2 归一化\n包络阶次谱", C_SIG, E_SIG)
ax.text(59, 45.6, "式 (2)–(6)：消除转速平移与共振影响，保留故障谱形",
        ha="center", fontsize=8.8, color="#555555")

# 转折箭头
ax.plot([101, 101], [51.2, 48.5], color="#444444", linewidth=1.4)
ax.plot([101, 14.5], [48.5, 48.5], color="#444444", linewidth=1.4)
ax.add_patch(FancyArrowPatch((14.5, 48.5), (14.5, 43), arrowstyle="-|>",
                             mutation_scale=13, linewidth=1.4, color="#444444"))

# ===== 第二行：网络 =====
ax.text(3, 38.0, "② 网络", fontsize=11, fontweight="bold", color=E_NET, va="center")
box(14, 32.0, 23, 9, "一维卷积 patch 嵌入\nkernel=8, 32 patch, d=128", C_NET, E_NET, fs=8.8)
arr(37.5, 36.5, 41.5, 36.5)
box(42, 32.0, 20, 9, "+ 位置编码\n+ [CLS]", C_NET, E_NET, fs=9)
arr(62.5, 36.5, 66.5, 36.5)
box(67, 32.0, 23, 9, "Transformer 编码器 ×2\n4 头, 前馈 256, 后归一化", C_NET, E_NET, fs=8.8)
arr(90.5, 36.5, 94.5, 36.5)
box(95, 32.0, 17, 9, "全连接\n健康/内圈/外圈", C_NET, E_NET, fs=8.8)
ax.text(59, 24.2, "式 (7)–(8)：以自注意力建模跨阶次的谐波关系",
        ha="center", fontsize=8.8, color="#555555")

# 转折
ax.plot([103.5, 110], [31.8, 31.8], color="#444444", linewidth=1.4)
ax.plot([110, 110], [31.8, 26.5], color="#444444", linewidth=1.4)
ax.add_patch(FancyArrowPatch((110, 26.5), (14.5, 26.5), arrowstyle="-",
                             linewidth=1.4, color="#444444"))
ax.add_patch(FancyArrowPatch((14.5, 26.5), (14.5, 21), arrowstyle="-|>",
                             mutation_scale=13, linewidth=1.4, color="#444444"))

# ===== 第三行：评估 =====
ax.text(3, 16.0, "③ 评估", fontsize=11, fontweight="bold", color=E_EVA, va="center")
box(14, 10.0, 24, 9, "留一轴承交叉验证\n逐折留 1 套作目标域", C_EVA, E_EVA, fs=8.8)
arr(38.5, 14.5, 42.5, 14.5)
box(43, 10.0, 21, 9, "轴承认可性\n召回率 $r_b$", C_EVA, E_EVA, fs=9)
arr(64.5, 14.5, 68.5, 14.5)
box(69, 10.0, 22, 9, "划分性能预测\nLOBO 加权召回 $\\hat{A}$", C_EVA, E_EVA, fs=8.8)
arr(91.5, 14.5, 95.5, 14.5)
box(96, 10.0, 16, 9, "事前预估\n划分难易", C_EVA, E_EVA, fs=8.8)
ax.text(59, 6.8, "式 (9)–(10)：把划分设计从\"事后解释\"变为\"事前可算\"",
        ha="center", fontsize=8.8, color="#555555")

fig.tight_layout()
p = os.path.join(OUT, "图1_诊断框架.png")
fig.savefig(p, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("已生成:", p, os.path.getsize(p), "bytes")
