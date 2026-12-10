# -*- coding: utf-8 -*-
"""
轴承间特征差异诊断实验
1. 载入跨工况划分 B 的包络阶次谱模型（68.57%）
2. 对 28 颗轴承（12 源 + 16 目标）提取 CLS 特征
3. 两两计算 MMD，画 28×28 热力图
目的：判断"换轴承掉点"是否源于轴承特征分布可分
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from scipy.spatial.distance import pdist, cdist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "Paderborn"))

from paderborn_loader import DATA_DIR, load_vibration

FS = 64000
WIN = 8192
COND = "N15_M07_F10"
RPM = 1500.0

SRC = ["K001", "K002", "K003", "KI01", "KI03", "KI04", "KI14", "KA01", "KA03", "KA05", "KA04", "KA15"]
TGT = ["K004", "K005", "K006", "KI05", "KI07", "KI08", "KI17", "KI18", "KI21",
       "KA06", "KA07", "KA08", "KA09", "KA16", "KA22", "KA30"]
ALL = SRC + TGT

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--model", default=os.path.join(os.path.dirname(ROOT), "Paderborn", "best_cross_cond_3cls_env.pt"))
_ap.add_argument("--tag", default="base")
_args, _unknown = _ap.parse_known_args()
MODEL = _args.model
TAG = _args.tag


class OrderTransformer(nn.Module):
    def __init__(self, seq_len, num_classes=3, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, patch_size=8, dropout=0.3):
        super().__init__()
        self.patch_embed = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = seq_len // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=dim_feedforward,
                                           dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.transpose(1, 2)
        x = x + self.pos_embed
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        feat = self.norm(x[:, 0])
        return self.head(feat)

    def features(self, x):
        x = self.patch_embed(x)
        x = x.transpose(1, 2)
        x = x + self.pos_embed
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        return self.norm(x[:, 0])


def env_order(sig):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = RPM / 60.0
    grid = np.linspace(0.0, 20.0, 256)
    spec = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8)


def bearing_spectra(bearing):
    d = os.path.join(DATA_DIR, bearing)
    out = []
    if not os.path.isdir(d):
        return np.empty((0, 256), dtype=np.float32)
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + bearing) and f.endswith(".mat")])
    for f in files:
        try:
            sig = load_vibration(os.path.join(d, f))
        except Exception:
            continue
        n = len(sig) // WIN
        for i in range(n):
            out.append(env_order(sig[i * WIN:(i + 1) * WIN]))
    return np.stack(out, 0) if out else np.empty((0, 256), dtype=np.float32)


def mmd_rbf(X, Y, max_n=200, seed=0):
    rng = np.random.RandomState(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n:
        Y = Y[rng.choice(len(Y), max_n, replace=False)]
    Z = np.vstack([X, Y])
    sq = pdist(Z, "sqeuclidean")
    med = np.median(sq)
    if med <= 0:
        med = 1.0
    bws = [med * s for s in (0.25, 0.5, 1.0)]
    Kxx = np.exp(-cdist(X, X, "sqeuclidean") / bws[0]).mean()
    Kyy = np.exp(-cdist(Y, Y, "sqeuclidean") / bws[0]).mean()
    Kxy = np.exp(-cdist(X, Y, "sqeuclidean") / bws[0]).mean()
    val = Kxx + Kyy - 2 * Kxy
    for bw in bws[1:]:
        val += (np.exp(-cdist(X, X, "sqeuclidean") / bw).mean()
                + np.exp(-cdist(Y, Y, "sqeuclidean") / bw).mean()
                - 2 * np.exp(-cdist(X, Y, "sqeuclidean") / bw).mean())
    return max(0.0, val / len(bws))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OrderTransformer(256).to(dev)
    sd = torch.load(MODEL, map_location=dev)
    # BLCA 脚本用简化命名（pe/pos/cls/enc），这里做一次键名映射
    mapped = {}
    for k, v in sd.items():
        nk = k
        if nk == "pos":
            nk = "pos_embed"
        elif nk == "cls":
            nk = "cls_token"
        elif nk.startswith("pe."):
            nk = "patch_embed." + nk[3:]
        elif nk.startswith("enc."):
            nk = "encoder." + nk[4:]
        mapped[nk] = v
    model.load_state_dict(mapped)
    model.eval()
    print("模型已载入:", MODEL)

    feats = {}
    for b in ALL:
        X = bearing_spectra(b)
        if len(X) == 0:
            print("  跳过", b)
            continue
        with torch.no_grad():
            t = torch.from_numpy(X).unsqueeze(1).to(dev)
            f = model.features(t).cpu().numpy()
        feats[b] = f
        print(f"  {b}: {len(X)} 个样本")

    names = [b for b in ALL if b in feats]
    n = len(names)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            v = 1.0 if i == j else mmd_rbf(feats[names[i]], feats[names[j]])
            M[i, j] = M[j, i] = v

    # 统计
    si = [names.index(b) for b in SRC if b in names]
    ti = [names.index(b) for b in TGT if b in names]
    src_within = M[np.ix_(si, si)][np.triu_indices(len(si), 1)]
    tgt_within = M[np.ix_(ti, ti)][np.triu_indices(len(ti), 1)]
    cross = M[np.ix_(si, ti)].ravel()
    print("\n===== MMD 统计 =====")
    print(f"  源域内部（12 颗轴承两两）: 均值 {src_within.mean():.4f}  最大 {src_within.max():.4f}")
    print(f"  目标域内部（16 颗轴承两两）: 均值 {tgt_within.mean():.4f}  最大 {tgt_within.max():.4f}")
    print(f"  源域 ↔ 目标域（12×16）:      均值 {cross.mean():.4f}  最大 {cross.max():.4f}")

    # 画图
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=200)
    im = ax.imshow(M, cmap="RdYlBu_r")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    # 分隔线
    ns = len(si)
    ax.axhline(ns - 0.5, color="black", lw=1.5)
    ax.axvline(ns - 0.5, color="black", lw=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("MMD（越大=特征分布差异越大）", fontsize=10)
    ax.set_title("28 颗轴承特征分布的两两 MMD（同工况 N15_M07_F10）\n"
                 "左上 12×12 为源域内部，右下 16×16 为目标域内部，其余为跨域",
                 fontsize=11.5, pad=14)
    fig.tight_layout()
    out = os.path.join(HERE, "figs", f"bearing_mmd_{TAG}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\n已生成:", out)


if __name__ == "__main__":
    main()
