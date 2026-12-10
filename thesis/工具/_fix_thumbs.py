# -*- coding: utf-8 -*-
"""修正 LOBO 缩略图：日志是 UTF-16；顺便重修 th_vec"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\智能运维\tf轴承故障诊断"
OUT = os.path.join(ROOT, "thesis", "figures", "可编辑源", "_thumbs")
LOG = os.path.join(ROOT, "Paderborn", "u_lobo_full.log")

ALL29 = ["K001", "K002", "K003", "K004", "K005", "K006",
         "KI01", "KI03", "KI04", "KI05", "KI07", "KI08", "KI14", "KI16",
         "KI17", "KI18", "KI21",
         "KA01", "KA03", "KA04", "KA05", "KA06", "KA07", "KA08", "KA09",
         "KA15", "KA16", "KA22", "KA30"]


def save(fig, name, **kw):
    p = os.path.join(OUT, name)
    fig.savefig(p, transparent=True, bbox_inches="tight", pad_inches=0.01, **kw)
    plt.close(fig)
    print(f"  {name}  {os.path.getsize(p)//1024} KB")


raw = open(LOG, "rb").read()
txt = None
for enc in ("utf-16", "utf-8", "gbk"):
    try:
        txt = raw.decode(enc)
        print(f"用 {enc} 解码成功")
        break
    except Exception:
        continue
if txt is None:
    raise SystemExit("无法解码日志")

LOBO = {}
for m in re.finditer(r"fold\s+\d+/\d+\s+(\w+)\(([^)]*)\)\s+目标域召回=([0-9.]+)", txt):
    LOBO[m.group(1)] = float(m.group(3))
print(f"解析到 {len(LOBO)} 折")

recalls = [LOBO[b] for b in ALL29 if b in LOBO]
print(f"样本数 {len(recalls)}，均值 {np.mean(recalls):.4f}")
n = len(recalls)
cmap = plt.get_cmap("RdYlGn")

# ---------- 环形 ----------
fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=300)
for i, r in enumerate(recalls):
    a0 = 360 / n * i
    ax.add_patch(Wedge((0, 0), 1.0, a0, a0 + 360 / n * 0.90, width=0.36,
                       facecolor=cmap(r), edgecolor="white", linewidth=0.6))
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
ax.set_aspect("equal"); ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_ring.png")

# ---------- LOBO 柱状 ----------
fig, ax = plt.subplots(figsize=(2.9, 1.1), dpi=300)
ax.bar(range(n), recalls, color=[cmap(r) for r in recalls], width=0.82, linewidth=0)
ax.axhline(np.mean(recalls), color="#333333", linestyle=":", linewidth=0.9)
ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(0, 1.03)
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_lobo.png")

# ---------- 向量热条（重做：宽高比更合理）----------
v = np.load(os.path.join(OUT, "_v.npy")) if os.path.exists(os.path.join(OUT, "_v.npy")) else None
if v is None:
    # 重新算一次阶次谱
    import torch
    sys.path.insert(0, os.path.join(ROOT, "Paderborn", "_实验"))
    sys.path.insert(0, os.path.join(ROOT, "Paderborn"))
    from paderborn_loader import DATA_DIR, load_vibration
    from scipy import signal as sg
    FS = 64000.0
    bdir = os.path.join(DATA_DIR, "KA04")
    files = sorted([f for f in os.listdir(bdir)
                    if f.startswith("N15_M07_F10_KA04") and f.endswith(".mat")],
                   key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
    sig = load_vibration(os.path.join(bdir, files[19]))
    ef = np.abs(sg.hilbert(sig - sig.mean())); ef = ef - ef.mean()
    w = np.hanning(len(ef))
    NFFT = 1 << 18
    mag = np.abs(np.fft.rfft(ef * w, n=NFFT))
    freq = np.fft.rfftfreq(NFFT, d=1.0 / FS)
    mag = mag / mag.max()
    grid = np.linspace(0, 20.0, 256)
    osp = np.interp(grid, freq / 25.0, mag, left=0, right=0)
    v = osp / (np.linalg.norm(osp) + 1e-12)

fig, ax = plt.subplots(figsize=(2.9, 0.42), dpi=300)
ax.imshow(v.reshape(1, -1), aspect="auto", cmap="Purples",
          vmin=0, vmax=v.max(), interpolation="nearest")
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_vec.png")

print("DONE")
