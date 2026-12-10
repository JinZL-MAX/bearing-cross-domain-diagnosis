# -*- coding: utf-8 -*-
"""图3-1 实验总体流程（更新版：主划分改为 D，评估层加入 LOBO）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\智能运维\tf轴承故障诊断\thesis\figures"
os.makedirs(OUT, exist_ok=True)


def layer(ax, y, h, title, lines, fc, ec):
    body = FancyBboxPatch((6, y), 88, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                          linewidth=1.3, edgecolor=ec, facecolor=fc)
    ax.add_patch(body)
    ax.text(10, y + h / 2, title, ha="left", va="center",
            fontsize=11.5, fontweight="bold", color="#1F3A5F")
    tx = 30
    n = len(lines)
    for i, ln in enumerate(lines):
        yy = y + h - (h / (n + 1)) * (i + 1)
        ax.text(tx, yy, ln, ha="left", va="center", fontsize=9.4)


def arrow(ax, y1, y2):
    ax.add_patch(FancyArrowPatch((50, y1), (50, y2), arrowstyle="-|>",
                                 mutation_scale=16, linewidth=1.6, color="#444444"))


fig, ax = plt.subplots(figsize=(9.6, 11.6), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 118)
ax.axis("off")

layer(ax, 100, 15, "① 数据与\n   划分",
      ["Paderborn：32 套 6203 轴承 × 4 工况 × 20 次测量，64 kHz",
       "CWRU：10 类（仅作补充验证）；划分 A：同轴承 × 跨工况　划分 C：不同轴承 × 同工况",
       "划分 D：不同轴承 × 跨工况（主实验，源 15 套 / 目标 14 套）",
       "划分 B：不同轴承 × 跨工况（对照，源 12 套 / 目标 16 套）",
       "测量序号：1~16 训练 / 17~20 验证 / 20 测试"],
      "#dae8fc", "#6c8ebf")

arrow(ax, 100, 97)

layer(ax, 82, 15, "② 数据\n   预处理",
      ["滑动窗口切分：8192 点（0.128 s），不重叠",
       "Hilbert 包络解调：去除高频共振载波",
       "阶次重采样：频率 / 转频 → 0~20 阶，256 点",
       "L2 归一化：消除传感器灵敏度与安装差异"],
      "#d5e8d4", "#82b366")

arrow(ax, 82, 79)

layer(ax, 64, 15, "③ 分类\n   网络",
      ["一维卷积 patch 嵌入（kernel = 8，32 个 patch，d = 128）",
       "+ 可学习位置编码 + 类别标记 [CLS]",
       "Transformer 编码器 × 2（4 头，后归一化，GELU 前馈）",
       "取 [CLS] → LayerNorm → 全连接 → 健康 / 内圈 / 外圈"],
      "#ffe6cc", "#d79b00")

arrow(ax, 64, 61)

layer(ax, 46, 15, "④ 训练\n   策略",
      ["零泄漏：目标域数据不参与训练，也不参与模型选择",
       "模型选择：仅用源域第 17~20 次测量做验证",
       "类别平衡采样：每批每类 2 套轴承 × 16 个窗口",
       "谱域增强：加性噪声 + 幅值缩放"],
      "#e1d5e7", "#9673a6")

arrow(ax, 46, 43)

layer(ax, 28, 15, "⑤ 评估与\n   诊断",
      ["主指标：目标域准确率、各类召回率、宏平均 F1",
       "因子分解：划分 A / C / D 的结果对比",
       "瓶颈诊断：轴承间 MMD、留一轴承交叉验证（29 折）",
       "划分性能预测：以 LOBO 加权召回预估任意划分"],
      "#fde2d0", "#c96a2b")

ax.text(50, 20, "全部实验运行 3 个随机种子，报告均值 ± 标准差",
        ha="center", va="center", fontsize=10.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5",
                  edgecolor="#999999", linewidth=1.0))

fig.tight_layout()
p = os.path.join(OUT, "图3-1_实验流程.png")
fig.savefig(p, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("已生成:", p, os.path.getsize(p), "bytes")
