# -*- coding: utf-8 -*-
"""图 A1：6203 深沟球轴承结构示意图（正面视图 + 径向剖面）v2"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Wedge, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源"
os.makedirs(OUT, exist_ok=True)

# ===== 6203 真实尺寸（mm）=====
R_BORE = 17.0 / 2
R_OUT = 40.0 / 2
D_PITCH = 28.5
R_PITCH = D_PITCH / 2
D_BALL = 6.75
R_BALL = D_BALL / 2
Z = 8
R_IN_OUT = R_PITCH - R_BALL
R_OU_IN = R_PITCH + R_BALL

C_IN, E_IN = "#F4B183", "#C55A11"
C_OU, E_OU = "#BDD7EE", "#2E75B6"
C_BA, E_BA = "#C6E0B4", "#548235"
C_CA, E_CA = "#D9D9D9", "#7F7F7F"

fig = plt.figure(figsize=(12.6, 5.9), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.02], wspace=0.06)

# ============================================================
# (a) 正面视图
# ============================================================
ax = fig.add_subplot(gs[0, 0])
ax.set_aspect("equal")
ax.set_xlim(-30, 30)
ax.set_ylim(-27, 29)
ax.axis("off")

ax.add_patch(Wedge((0, 0), R_OUT, 0, 360, width=R_OUT - R_OU_IN,
                   facecolor=C_OU, edgecolor=E_OU, linewidth=1.7))
ax.add_patch(Wedge((0, 0), R_IN_OUT, 0, 360, width=R_IN_OUT - R_BORE,
                   facecolor=C_IN, edgecolor=E_IN, linewidth=1.7))

# 保持架：球之间的连续弧段
for k in range(Z):
    a0 = 360 / Z * k + 13.0
    ax.add_patch(Wedge((0, 0), R_PITCH + R_BALL * 0.80, a0, a0 + 19.0,
                       width=R_BALL * 0.34, facecolor=C_CA, edgecolor=E_CA,
                       linewidth=0.9, zorder=1))

for k in range(Z):
    a = np.radians(360 / Z * k)
    cx, cy = R_PITCH * np.cos(a), R_PITCH * np.sin(a)
    ax.add_patch(Circle((cx, cy), R_BALL, facecolor=C_BA, edgecolor=E_BA,
                        linewidth=1.5, zorder=3))
    ax.plot(cx - 0.85, cy + 0.70, marker="o", markersize=3.0, color="#2F5D1A", zorder=4)

ax.plot([-27, 27], [0, 0], "--", color="#A6A6A6", linewidth=0.8, zorder=0)
ax.plot([0, 0], [-24, 26], "--", color="#A6A6A6", linewidth=0.8, zorder=0)

# 外径：⌀ 符号 + 短引线（指向外圈外缘正上方）
ax.annotate("外径 $\\varnothing$40",
            xy=(0, R_OUT), xytext=(0, 26.2),
            ha="center", va="bottom", fontsize=8.8, color="#404040",
            arrowprops=dict(arrowstyle="-|>", color="#404040", linewidth=0.9,
                            shrinkA=2, shrinkB=2))

# 内径：⌀ 符号 + 短引线（写在轴孔空白处，指向孔壁正下方）
ax.annotate("内径 $\\varnothing$17",
            xy=(0, -R_BORE), xytext=(0, -4.6),
            ha="center", va="center", fontsize=8.8, color="#C55A11",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor="none"),
            arrowprops=dict(arrowstyle="-|>", color="#C55A11", linewidth=0.9,
                            shrinkA=3, shrinkB=2))

# 部件标注
def label(txt, xy, xytext, fs=9.2):
    ax.annotate(txt, xy=xy, xytext=xytext, ha="center", va="center", fontsize=fs,
                bbox=dict(boxstyle="round,pad=0.32", facecolor="white",
                          edgecolor="#808080", linewidth=0.8),
                arrowprops=dict(arrowstyle="-", color="#595959", linewidth=1.0,
                                shrinkA=3, shrinkB=2))


a45 = np.radians(45)
label("外圈", (-18.7 * np.cos(a45), 18.7 * np.sin(a45)), (-25.5, 25.0))
label("滚动体（8个）", (R_PITCH * np.cos(np.radians(22.5)),
                   R_PITCH * np.sin(np.radians(22.5))), (19.5, 25.0))
label("内圈", (-9.7 * np.cos(a45), -9.7 * np.sin(a45)), (-25.5, -22.5))
label("保持架", (R_PITCH * np.cos(np.radians(-22.5)),
              R_PITCH * np.sin(np.radians(-22.5))), (22.0, -22.5))

ax.text(0, -27.6, "(a) 正面视图", ha="center", va="top", fontsize=10.5)

# ============================================================
# (b) 径向剖面（单侧）
# ============================================================
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_aspect("equal")
ax2.set_xlim(-4.0, 44)
ax2.set_ylim(-17.5, 20.5)
ax2.axis("off")

ax2.add_patch(Rectangle((R_BORE, -7.5), R_IN_OUT - R_BORE, 15,
                        facecolor=C_IN, edgecolor=E_IN, linewidth=1.7, zorder=2))
ax2.add_patch(Rectangle((R_OU_IN, -7.5), R_OUT - R_OU_IN, 15,
                        facecolor=C_OU, edgecolor=E_OU, linewidth=1.7, zorder=2))
ax2.add_patch(Circle((R_PITCH, 0), R_BALL, facecolor=C_BA, edgecolor=E_BA,
                     linewidth=1.7, zorder=3))
ax2.plot(R_PITCH - 0.95, 0.80, marker="o", markersize=2.8, color="#2F5D1A", zorder=4)

# 沟道（虚线弧示意）
for xc, col in [(R_IN_OUT, E_IN), (R_OU_IN, E_OU)]:
    th = np.linspace(-1.15, 1.15, 40)
    ax2.plot(xc + 0.5 * np.cos(th), 3.2 * np.sin(th), color=col, linewidth=1.1,
             linestyle="--", zorder=4)

ax2.plot([-2.5, 43], [0, 0], "-.", color="#A6A6A6", linewidth=1.0, zorder=0)
ax2.text(0.2, -1.9, "轴心线", fontsize=7.8, color="#777777")

# d
ax2.add_patch(FancyArrowPatch((R_PITCH - R_BALL, -10.4), (R_PITCH + R_BALL, -10.4),
                              arrowstyle="<|-|>", mutation_scale=9, linewidth=1.0,
                              color="#C00000"))
for x in (R_PITCH - R_BALL, R_PITCH + R_BALL):
    ax2.plot([x, x], [-10.4, -R_BALL * 0.95], ":", color="#C00000", linewidth=0.8)
ax2.text(R_PITCH, -11.9, "滚动体直径 d = 6.75", ha="center", va="top",
         fontsize=9.0, color="#C00000")

# D/2
ax2.add_patch(FancyArrowPatch((0, 12.4), (R_PITCH, 12.4), arrowstyle="<|-|>",
                              mutation_scale=9, linewidth=1.0, color="#2E75B6"))
ax2.plot([0, 0], [12.4, 0], ":", color="#2E75B6", linewidth=0.8)
ax2.plot([R_PITCH, R_PITCH], [12.4, R_BALL * 0.95], ":", color="#2E75B6", linewidth=0.8)
ax2.text(R_PITCH / 2, 13.5, "D/2", ha="center", va="bottom", fontsize=9.0,
         color="#2E75B6")
ax2.text(R_PITCH / 2, 16.3, "节圆直径 D = 28.5", ha="center", va="bottom",
         fontsize=9.0, color="#2E75B6")

# 环宽标注
ax2.add_patch(FancyArrowPatch((0, -4.6), (R_BORE, -4.6), arrowstyle="<|-|>",
                              mutation_scale=7, linewidth=0.9, color="#404040"))
ax2.text(R_BORE / 2, -6.1, "内径/2", ha="center", va="top", fontsize=7.8, color="#404040")

ax2.annotate("外圈", xy=((R_OU_IN + R_OUT) / 2, 7.5), xytext=(37.5, 11.5),
             ha="center", va="center", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                       edgecolor="#808080", linewidth=0.7),
             arrowprops=dict(arrowstyle="-", color="#595959", linewidth=0.9))
ax2.annotate("内圈", xy=((R_BORE + R_IN_OUT) / 2, 7.5), xytext=(4.0, 11.5),
             ha="center", va="center", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                       edgecolor="#808080", linewidth=0.7),
             arrowprops=dict(arrowstyle="-", color="#595959", linewidth=0.9))

ax2.text(20, -15.0, "(b) 径向剖面（单侧）", ha="center", va="top", fontsize=10.5)

fig.text(0.5, 0.012,
         "注：6203 深沟球轴承，滚动体数 Z = 8，接触角 α = 0°，尺寸单位 mm。"
         "外圈、内圈故障特征频率分别为 "
         "$f_{BPFO}=(Z/2)(1-d/D)f_r$、$f_{BPFI}=(Z/2)(1+d/D)f_r$。",
         ha="center", fontsize=8.6, color="#404040")

fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.09)
p_tmp = os.path.join(OUT, "A1_tmp.png")
fig.savefig(p_tmp, bbox_inches="tight", facecolor="white")
plt.close(fig)
import shutil
p = os.path.join(OUT, "A1_6203轴承结构.png")
if os.path.exists(p):
    os.remove(p)
shutil.move(p_tmp, p)
print("已生成:", p, os.path.getsize(p), "bytes")
