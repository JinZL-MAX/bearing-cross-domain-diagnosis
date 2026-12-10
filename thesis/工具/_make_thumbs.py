# -*- coding: utf-8 -*-
"""生成小论文图2 用的 9 个真实数据缩略图（透明背景）"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\智能运维\tf轴承故障诊断"
EXP = os.path.join(ROOT, "Paderborn", "_实验")
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(ROOT, "Paderborn"))
from paderborn_loader import DATA_DIR, load_vibration

OUT = os.path.join(ROOT, "thesis", "figures", "可编辑源", "_thumbs")
os.makedirs(OUT, exist_ok=True)

FS = 64000.0
WIN = 8192
ORDER_MAX, ORDER_BINS = 20.0, 256
BEARING, COND, RPM = "KA04", "N15_M07_F10", 1500.0
FR = RPM / 60.0
BPFO = 3.0498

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


# ---------- 读信号 ----------
bdir = os.path.join(DATA_DIR, BEARING)
files = sorted([f for f in os.listdir(bdir)
                if f.startswith(COND + "_" + BEARING) and f.endswith(".mat")],
               key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
sig = load_vibration(os.path.join(bdir, files[19]))
seg = sig[:WIN]
x = seg - seg.mean()
env = np.abs(signal.hilbert(x))

# ---------- 1 原始波形 ----------
fig, ax = plt.subplots(figsize=(2.9, 1.05), dpi=300)
ax.plot(np.arange(WIN) / FS * 1000, x, color="#2E75B6", linewidth=0.5)
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_wave.png")

# ---------- 2 包络 ----------
fig, ax = plt.subplots(figsize=(2.9, 1.05), dpi=300)
ax.plot(np.arange(WIN) / FS * 1000, env, color="#C55A11", linewidth=0.7)
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_env.png")

# ---------- 3 包络阶次谱 ----------
env_full = np.abs(signal.hilbert(sig - sig.mean()))
env_full = env_full - env_full.mean()
w = np.hanning(len(env_full))
NFFT = 1 << 18
mag = np.abs(np.fft.rfft(env_full * w, n=NFFT))
freq = np.fft.rfftfreq(NFFT, d=1.0 / FS)
mag = mag / mag.max()
grid = np.linspace(0, ORDER_MAX, ORDER_BINS)
osp = np.interp(grid, freq / FR, mag, left=0, right=0)
osp = osp / osp.max()

fig, ax = plt.subplots(figsize=(2.9, 1.05), dpi=300)
ax.fill_between(grid, 0, osp, color="#7030A0", alpha=0.32)
ax.plot(grid, osp, color="#7030A0", linewidth=0.7)
ax.axvline(BPFO, color="#C00000", linestyle="--", linewidth=0.9)
ax.set_axis_off()
ax.set_xlim(0, ORDER_MAX)
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_order.png")

# ---------- 4 256 维向量热条 ----------
v = osp / (np.linalg.norm(osp) + 1e-12)
fig, ax = plt.subplots(figsize=(2.9, 0.55), dpi=300)
ax.imshow(v.reshape(1, -1), aspect="auto", cmap="Purples",
          extent=[0, 256, 0, 1], vmin=0, vmax=v.max())
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_vec.png")

# ---------- 5/6 patch 矩阵与 token 矩阵（真实模型前向） ----------
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, L=256, patch=8, d=128, nc=3):
        super().__init__()
        self.pe = nn.Conv1d(1, d, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, L // patch, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=256,
                                           dropout=0.3, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, nc)

    def forward(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.head(self.norm(h[:, 0]))


ckpt = os.path.join(EXP, "best_n9_env_bal_0.pt")
model = Net()
if os.path.exists(ckpt):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    print("  已载入模型:", os.path.basename(ckpt))
model.eval()

xin = torch.from_numpy(v).float().unsqueeze(0).unsqueeze(0)
with torch.no_grad():
    patch_emb = model.pe(xin)[0].numpy()          # (128, 32)
    h = model.pe(xin).transpose(1, 2) + model.pos
    cls = model.cls.expand(1, -1, -1)
    tok = torch.cat([cls, h], 1)
    out = model.enc(tok)[0].numpy()               # (33, 128)

# patch 矩阵
fig, ax = plt.subplots(figsize=(2.2, 1.5), dpi=300)
ax.imshow(patch_emb, aspect="auto", cmap="YlGnBu", origin="lower")
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_patch.png")

# token 矩阵
fig, ax = plt.subplots(figsize=(2.2, 1.5), dpi=300)
ax.imshow(out.T, aspect="auto", cmap="OrRd", origin="lower")
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_token.png")

# ---------- 7 29 折环形 ----------
LOBO = {}
txt = open(os.path.join(ROOT, "Paderborn", "u_lobo_full.log"), encoding="utf-8", errors="ignore").read()
for m in re.finditer(r"fold\s+\d+/\d+\s+(\w+)\(\S+?\)\s+目标域召回=([0-9.]+)", txt):
    LOBO[m.group(1)] = float(m.group(2))
print(f"  解析到 {len(LOBO)} 折")

recalls = [LOBO[b] for b in ALL29 if b in LOBO]
n = len(recalls)

fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=300)
cmap = plt.get_cmap("RdYlGn")
for i, r in enumerate(recalls):
    a0 = 360 / n * i
    ax.add_patch(matplotlib.patches.Wedge((0, 0), 1.0, a0, a0 + 360 / n * 0.92,
                                          width=0.34, facecolor=cmap(r),
                                          edgecolor="white", linewidth=0.5))
ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)
ax.set_aspect("equal")
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_ring.png")

# ---------- 8 LOBO 柱状 ----------
fig, ax = plt.subplots(figsize=(2.9, 1.15), dpi=300)
cols = [cmap(r) for r in recalls]
ax.bar(range(len(recalls)), recalls, color=cols, width=0.82, linewidth=0)
ax.axhline(np.mean(recalls), color="#444444", linestyle=":", linewidth=0.8)
ax.set_xlim(-0.6, len(recalls) - 0.4)
ax.set_ylim(0, 1.02)
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_lobo.png")

# ---------- 9 MMD 29x29 ----------
M = np.load(os.path.join(EXP, "_mmd29.npy"))
fig, ax = plt.subplots(figsize=(1.8, 1.8), dpi=300)
ax.imshow(M, cmap="YlGnBu")
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "th_mmd.png")

print("\n完成，输出目录:", OUT)
print("平均召回:", f"{np.mean(recalls):.4f}")
