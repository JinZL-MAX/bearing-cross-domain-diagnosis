# -*- coding: utf-8 -*-
"""小论文图 D：转速平移与阶次归一化（真实数据，同一轴承两个转速）"""
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\智能运维\tf轴承故障诊断"
sys.path.insert(0, os.path.join(ROOT, "Paderborn", "_实验"))
sys.path.insert(0, os.path.join(ROOT, "Paderborn"))
from paderborn_loader import DATA_DIR, load_vibration

OUT = os.path.join(ROOT, "thesis", "figures", "可编辑源")
os.makedirs(OUT, exist_ok=True)

FS = 64000.0
ORDER_MAX, ORDER_BINS = 20.0, 256
BEARING = "KA04"
BPFO = 3.0498

CASES = [
    ("N09_M07_F10", 900.0, "#2E75B6", "900 r/min"),
    ("N15_M07_F10", 1500.0, "#C55A11", "1500 r/min"),
]

NFFT = 1 << 18


def load_env_spec(cond, rpm):
    bdir = os.path.join(DATA_DIR, BEARING)
    fs = sorted([f for f in os.listdir(bdir)
                 if f.startswith(cond + "_" + BEARING) and f.endswith(".mat")],
                key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
    sig = load_vibration(os.path.join(bdir, fs[19]))
    env = np.abs(signal.hilbert(sig - sig.mean()))
    env = env - env.mean()
    w = np.hanning(len(env))
    mag = np.abs(np.fft.rfft(env * w, n=NFFT))
    freq = np.fft.rfftfreq(NFFT, d=1.0 / FS)
    mag = mag / mag.max()
    fr = rpm / 60.0
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    order = np.interp(grid, freq / fr, mag, left=0.0, right=0.0)
    return freq, mag, grid, order, fr, fs[19]


fig = plt.figure(figsize=(11.4, 7.4), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.22)

res = {}
for cond, rpm, col, lab in CASES:
    res[cond] = load_env_spec(cond, rpm) + (col, lab)
    print(f"{cond} ({rpm:.0f} r/min): {res[cond][5]}")

# ---------- (a)(b) 包络频谱 ----------
for idx, (cond, rpm, col, lab) in enumerate(CASES):
    ax = fig.add_subplot(gs[0, idx])
    freq, mag, grid, order, fr, fn, c, lb = res[cond]
    m = (freq >= 0) & (freq <= 400)
    ax.plot(freq[m], mag[m], color=col, linewidth=0.8)

    for k in range(1, 4):
        fk = BPFO * fr * k
        if fk <= 400:
            ax.axvline(fk, color="#C00000", linestyle="--", linewidth=0.85, alpha=0.8)
            ax.text(fk + 2.5, 0.92, f"{fk:.1f} Hz", fontsize=7.6, color="#C00000",
                    rotation=90, ha="left", va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("频率 / Hz", fontsize=9.5)
    ax.set_ylabel("归一化幅值", fontsize=9.5)
    ax.set_title(f"({'ab'[idx]}) {lb}：首次谐波位于 {BPFO * fr:.1f} Hz",
                 fontsize=10, pad=6)
    ax.grid(alpha=0.22, linestyle=":")
    ax.tick_params(labelsize=8.5)

# 频率平移提示：放到两个面板下方、不压图
fig.text(0.5, 0.472,
         f"同一故障、同一套轴承，转速升高 1500/900 = 1.67 倍时谱峰整体右移 1.67 倍"
         f"（{BPFO * 15:.1f} Hz → {BPFO * 25:.1f} Hz）；"
         f"换算成阶次后两峰重合于 3.05 阶（下图）。",
         ha="center", fontsize=9.0, color="#C00000")

# ---------- (c) 阶次谱叠加 ----------
ax = fig.add_subplot(gs[1, :])
for cond, rpm, col, lab in CASES:
    freq, mag, grid, order, fr, fn, c, lb = res[cond]
    k = int(round(BPFO / (ORDER_MAX / (ORDER_BINS - 1))))
    ref = order[max(k - 1, 0): k + 2].max()      # 按 3.05 阶邻域归一
    order = order / (ref + 1e-12)
    ax.plot(grid, order, color=col, linewidth=1.3, label=f"{lb}（{cond}）")
    ax.plot(grid, order, color=col, marker="o", markersize=2.0, linestyle="none")

ax.axvline(BPFO, color="#C00000", linestyle="--", linewidth=1.0, alpha=0.85)
ax.text(BPFO + 0.22, 0.95, "两峰重合于 3.05 阶", fontsize=9.2, color="#C00000",
        va="top")
ax.axvline(2 * BPFO, color="#C00000", linestyle="--", linewidth=0.8, alpha=0.55)
ax.text(2 * BPFO + 0.22, 0.62, "6.10 阶", fontsize=8.4, color="#C00000", va="top")

ax.set_xlim(0, ORDER_MAX)
ax.set_ylim(0, 1.06)
ax.set_xlabel("阶次 / order", fontsize=9.5)
ax.set_ylabel("归一化幅值", fontsize=9.5)
ax.set_title("(c) 换算为阶次谱：峰位置与转速无关，两条曲线在 3.05 阶完全重合",
             fontsize=10, pad=6)
ax.legend(fontsize=8.8, frameon=False, loc="upper right", ncol=2)
ax.grid(alpha=0.22, linestyle=":")
ax.tick_params(labelsize=8.5)

fig.text(0.5, 0.012,
         f"数据：Paderborn 数据集，{BEARING}（外圈故障），第 20 次测量；"
         f"工况 N09_M07_F10（900 r/min）与 N15_M07_F10（1500 r/min），采样 64 kHz。"
         f"阶次 = 频率 / 转频（分别为 15 Hz 与 25 Hz）。",
         ha="center", fontsize=8.3, color="#404040")

p_tmp = os.path.join(OUT, "D_tmp.png")
fig.savefig(p_tmp, bbox_inches="tight", facecolor="white")
plt.close(fig)
p = os.path.join(OUT, "D_转速平移与阶次归一化.png")
if os.path.exists(p):
    os.remove(p)
shutil.move(p_tmp, p)
print("已生成:", p, os.path.getsize(p), "bytes")
