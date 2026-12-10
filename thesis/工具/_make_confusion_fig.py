# -*- coding: utf-8 -*-
"""生成混淆矩阵热力图：图5-1（包络阶次谱 / 时域波形，划分 B）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = r"D:\智能运维\tf轴承故障诊断\thesis\images"
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = ["健康", "内圈", "外圈"]

CM_ENV = np.array([[681, 309, 871],
                   [669, 2289, 766],
                   [260, 246, 3840]])
CM_TIME = np.array([[753, 4, 1104],
                    [1223, 583, 1918],
                    [40, 1800, 2506]])

ACC_ENV = 0.6857
ACC_TIME = 0.3869


def draw(ax, cm, title):
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = cm / row_sum
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_yticklabels(LABELS, fontsize=11)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            v = cm[i, j]
            p = norm[i, j]
            color = "white" if p > 0.55 else "black"
            ax.text(j, i, f"{v}\n({p*100:.0f}%)", ha="center", va="center",
                    fontsize=9.5, color=color)

    for s in ax.spines.values():
        s.set_visible(False)
    return im


fig = plt.figure(figsize=(10.4, 4.0), dpi=300)
gs = fig.add_gridspec(1, 2, wspace=0.28, left=0.07, right=0.87, bottom=0.16, top=0.86)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])

im = draw(ax1, CM_ENV, f"(a) 包络阶次谱（准确率 {ACC_ENV*100:.2f}%）")
draw(ax2, CM_TIME, f"(b) 时域波形（准确率 {ACC_TIME*100:.2f}%）")

# 色标放在整张图右侧的独立坐标轴上
cbar_ax = fig.add_axes([0.895, 0.16, 0.018, 0.70])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("行归一化比例", fontsize=10)
cbar.ax.tick_params(labelsize=9)

path = os.path.join(OUT_DIR, "fig5-1_confusion.png")
fig.savefig(path, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("已生成:", path)
print("文件大小:", os.path.getsize(path), "bytes")
