# -*- coding: utf-8 -*-
"""MMD 矩阵 29x29：用新划分 B 的模型提取 29 套轴承特征并两两计算 MMD"""
import os
import sys
import hashlib
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
ORDER_MAX, ORDER_BINS = 20.0, 256
LR, EPOCHS = 1e-3, 20
N_PER_BEARING, N_BEARINGS, N_BATCHES = 16, 2, 180
COND, RPM = "N15_M07_F10", 1500.0

SRC_B = ["K001", "K002", "K003", "KI01", "KI03", "KI04", "KI14", "KI16",
         "KA01", "KA03", "KA04", "KA05", "KA15"]
TGT_B = ["K004", "K005", "K006", "KI05", "KI07", "KI08", "KI17", "KI18", "KI21",
         "KA06", "KA07", "KA08", "KA09", "KA16", "KA22", "KA30"]
ALL = SRC_B + TGT_B

SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
TRAIN_IDX, VAL_IDX = list(range(16)), list(range(16, 20))


def env_order(sig, rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    s = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    return s / (np.linalg.norm(s) + 1e-8)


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
    def features(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.norm(h[:, 0])
    def forward(self, x):
        return self.head(self.features(x))


def mmd_rbf(a, b, sigmas=(1.0, 2.0, 4.0)):
    def k(x, y, s):
        d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(2)
        return np.exp(-d2 / (2 * s ** 2))
    v = 0.0
    for s in sigmas:
        v += k(a, a, s).mean() + k(b, b, s).mean() - 2 * k(a, b, s).mean()
    return v / len(sigmas)


def main():
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")
    ckpt = os.path.join(HERE, "best_n9_env_bal_0.pt")

    # 构建训练集 / 验证集
    def build(conds, bears, idxs, tag):
        key = hashlib.md5((str(conds) + str(bears) + str(idxs) + "MM29").encode()).hexdigest()[:12]
        path = os.path.join(cache, f"mm_{key}.npz")
        if os.path.exists(path):
            d = np.load(path)
            return d["X"], d["y"], d["b"]
        lbl = {b: (0 if b[0] == "K" and not b.startswith("KI") and not b.startswith("KA")
                   else (1 if b.startswith("KI") else 2)) for b in bears}
        X, Y, B = [], [], []
        bid = 0
        for bear in bears:
            bdir = os.path.join(DATA_DIR, bear)
            if not os.path.isdir(bdir):
                continue
            found = False
            for cond in conds:
                files = sorted([f for f in os.listdir(bdir)
                                if f.startswith(cond + "_" + bear) and f.endswith(".mat")],
                               key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
                files = [files[i] for i in idxs if i < len(files)]
                for f in files:
                    try:
                        sig = load_vibration(os.path.join(bdir, f))
                    except Exception:
                        continue
                    for k in range(len(sig) // WIN):
                        X.append(env_order(sig[k * WIN:(k + 1) * WIN], COND_SPEED[cond]))
                        Y.append(lbl[bear]); B.append(bid)
                        found = True
            if found:
                bid += 1
        os.makedirs(cache, exist_ok=True)
        X = np.stack(X, 0).astype(np.float32)
        y = np.array(Y, dtype=np.int64); b = np.array(B, dtype=np.int64)
        np.savez(path, X=X, y=y, b=b)
        return X, y, b

    from torch.utils.data import Dataset as DS0
    class DS(DS0):
        def __init__(self, X, y, b):
            self.X = torch.from_numpy(X); self.y = torch.from_numpy(y); self.b = torch.from_numpy(b)
        def __len__(self): return len(self.y)
        def __getitem__(self, i): return self.X[i].unsqueeze(0), self.y[i], self.b[i]

    class BS:
        def __init__(self, y, b):
            self.g = defaultdict(list)
            for i, (yy, bb) in enumerate(zip(y, b)):
                self.g[(int(yy), int(bb))].append(i)
            self.cls = sorted({c for c, _ in self.g})
            self.brg = {c: sorted({bb for (cc, bb) in self.g if cc == c}) for c in self.cls}
        def __len__(self): return N_BATCHES
        def __iter__(self):
            for _ in range(N_BATCHES):
                idx = []
                for c in self.cls:
                    bs = random.sample(self.brg[c], min(N_BEARINGS, len(self.brg[c])))
                    for bb in bs:
                        pool = self.g[(c, bb)]
                        idx.extend(random.sample(pool, min(N_PER_BEARING, len(pool))))
                yield idx

    model = Net().to(dev)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        print("已载入现有检查点:", os.path.basename(ckpt))
    else:
        Xs, ys, bs = build(SRC_CONDS, SRC_B, TRAIN_IDX, "tr")
        Xv, yv, bv = build(SRC_CONDS, SRC_B, VAL_IDX, "va")
        tr = DataLoader(DS(Xs, ys, bs), batch_sampler=BS(ys, bs))
        va = DataLoader(DS(Xv, yv, bv), batch_size=192)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        best = 0.0
        for ep in range(EPOCHS):
            model.train()
            for x, y, _ in tr:
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(); ce(model(x), y).backward(); opt.step()
            model.eval(); ok = tot = 0
            with torch.no_grad():
                for x, y, _ in va:
                    ok += (model(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
            v = ok / tot
            if v > best:
                best = v; torch.save(model.state_dict(), ckpt)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        print(f"训练完成，源验证={best:.4f}")

    # 对 29 套轴承分别提取特征
    model.eval()
    feats = []
    for bear in ALL:
        Xb, yb, bb = build([COND], [bear], list(range(20)), "one")
        t = torch.from_numpy(Xb).unsqueeze(1).to(dev)
        with torch.no_grad():
            f = model.features(t).cpu().numpy()
        feats.append(f)
        print(f"  {bear}: {f.shape}", flush=True)

    n = len(ALL)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            v = mmd_rbf(feats[i], feats[j]) if i != j else 0.0
            M[i, j] = M[j, i] = v
    np.save(os.path.join(HERE, "_mmd29.npy"), M)
    print("\n对角外 MMD 统计: min=%.4f max=%.4f mean=%.4f" % (
        M[~np.eye(n, dtype=bool)].min(), M[~np.eye(n, dtype=bool)].max(), M[~np.eye(n, dtype=bool)].mean()))

    # 画图
    fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=300)
    im = ax.imshow(M, cmap="YlGnBu")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(ALL, rotation=90, fontsize=7)
    ax.set_yticklabels(ALL, fontsize=7)
    ax.axhline(len(SRC_B) - 0.5, color="red", lw=1.0)
    ax.axvline(len(SRC_B) - 0.5, color="red", lw=1.0)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("MMD", fontsize=10)
    fig.tight_layout()
    out = r"D:\智能运维\tf轴承故障诊断\thesis\figures\图5-1_轴承间MMD.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("已生成:", out)


if __name__ == "__main__":
    main()
