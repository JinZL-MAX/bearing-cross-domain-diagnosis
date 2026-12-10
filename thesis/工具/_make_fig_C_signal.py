# -*- coding: utf-8 -*-
"""小论文图 C：从原始振动信号到包络阶次谱（四面板，真实数据）"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import shutil

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\智能运维\tf轴承故障诊断"
sys.path.insert(0, os.path.join(ROOT, "Paderborn", "_实验"))
sys.path.insert(0, os.path.join(ROOT, "Paderborn"))
from paderborn_loader import DATA_DIR, load_vibration

OUT = os.path.join(ROOT, "thesis", "figures", "可编辑源")
os.makedirs(OUT, exist_ok=True)

FS = 64000.0
WIN = 8192
ORDER_MAX, ORDER_BINS = 20.0, 256

BEARING = "KA04"          # 外圈故障
COND = "N15_M07_F10"
RPM = 1500.0
FR = RPM / 60.0           # 25 Hz
BPFO, BPFI = 3.0498, 4.9502

# ---------- 读真实数据 ----------
bdir = os.path.join(DATA_DIR, BEARING)
files = sorted([f for f in os.listdir(bdir)
                if f.startswith(COND + "_" + BEARING) and f.endswith(".mat")],
               key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
print(f"{BEARING}: {len(files)} 个文件（单工况），取第 20 个")
sig = load_vibration(os.path.join(bdir, files[19]))
print("信号长度:", len(sig))

seg = sig[:WIN]
x = seg - seg.mean()
env = np.abs(signal.hilbert(x))       # 包络恒为正，不减去均值（显示用）

# 全段包络谱（高分辨率）
env_full = np.abs(signal.hilbert(sig - sig.mean()))
env_full = env_full - env_full.mean()
NFFT = 1 << 18
w = np.hanning(len(env_full))
mag = np.abs(np.fft.rfft(env_full * w, n=NFFT))
freq = np.fft.rfftfreq(NFFT, d=1.0 / FS)
mag = mag / mag.max()

# 阶次谱
grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
order_spec = np.interp(grid, freq / FR, mag, left=0.0, right=0.0)
order_spec = order_spec / (np.linalg.norm(order_spec) + 1e-12)

# ---------- 画图 ----------
t = np.arange(WIN) / FS * 1000.0   # ms
fig = plt.figure(figsize=(11.6, 7.6), dpi=300)
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.26)

C_T, C_E, C_F, C_O = "#2E75B6", "#C55A11", "#548235", "#7030A0"

# (a) 时域
ax = fig.add_subplot(gs[0, 0])
ax.plot(t, x, color=C_T, linewidth=0.55)
ax.set_xlabel("时间 / ms", fontsize=9.5)
ax.set_ylabel("幅值 / m·s$^{-2}$", fontsize=9.5)
ax.set_title("(a) 原始振动信号（8192 点，0.128 s）", fontsize=10, pad=6)
ax.grid(alpha=0.22, linestyle=":")
ax.tick_params(labelsize=8.5)

# (b) 包络
ax = fig.add_subplot(gs[0, 1])
ax.plot(t, env, color=C_E, linewidth=0.75)
ax.set_xlabel("时间 / ms", fontsize=9.5)
ax.set_ylabel("包络幅值", fontsize=9.5)
ax.set_title("(b) Hilbert 包络（去除高频共振）", fontsize=10, pad=6)
ax.grid(alpha=0.22, linestyle=":")
ax.tick_params(labelsize=8.5)

# (c) 包络频谱（Hz）
ax = fig.add_subplot(gs[1, 0])
mask = (freq >= 0) & (freq <= 400)
ax.plot(freq[mask], mag[mask], color=C_F, linewidth=0.8)
for k in range(1, 6):
    fk = BPFO * FR * k
    if fk <= 400:
        ax.axvline(fk, color="#C00000", linestyle="--", linewidth=0.8, alpha=0.75)
        ax.text(fk, ax.get_ylim()[1] * 0.93, f"{k}×BPFO", rotation=90,
                ha="right", va="top", fontsize=7.2, color="#C00000")
ax.set_xlabel("频率 / Hz", fontsize=9.5)
ax.set_ylabel("归一化幅值", fontsize=9.5)
ax.set_title("(c) 包络频谱：峰位于 3.05 × 25 = 76.3 Hz", fontsize=10, pad=6)
ax.set_xlim(0, 400)
ax.grid(alpha=0.22, linestyle=":")
ax.tick_params(labelsize=8.5)

# (d) 包络阶次谱
ax = fig.add_subplot(gs[1, 1])
ax.plot(grid, order_spec, color=C_O, linewidth=1.0, marker="o", markersize=1.6)
for nu, lab in [(BPFO, "BPFO\n3.05"), (BPFI, "BPFI\n4.95")]:
    ax.axvline(nu, color="#C00000", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.text(nu + 0.22, ax.get_ylim()[1] * 0.90, lab, ha="left", va="top",
            fontsize=7.8, color="#C00000")
ax.set_xlabel("阶次 / order", fontsize=9.5)
ax.set_ylabel("归一化幅值", fontsize=9.5)
ax.set_title("(d) 包络阶次谱：与转速无关，峰固定在 3.05 阶", fontsize=10, pad=6)
ax.set_xlim(0, ORDER_MAX)
ax.grid(alpha=0.22, linestyle=":")
ax.tick_params(labelsize=8.5)

fig.text(0.5, 0.015,
         f"数据：Paderborn 数据集，{BEARING}（外圈故障），{COND}，{int(RPM)} r/min，"
         f"采样 64 kHz。阶次 = 频率 / 转频（{FR:.0f} Hz）。"
         f"该样本为外圈故障，故 3.05 阶（BPFO）及其谐波显著，4.95 阶（BPFI）无明显峰。",
         ha="center", fontsize=8.4, color="#404040")

p_tmp = os.path.join(OUT, "C_tmp.png")
fig.savefig(p_tmp, bbox_inches="tight", facecolor="white")
plt.close(fig)
p = os.path.join(OUT, "C_信号到包络阶次谱.png")
if os.path.exists(p):
    os.remove(p)
shutil.move(p_tmp, p)
print("已生成:", p, os.path.getsize(p), "bytes")
