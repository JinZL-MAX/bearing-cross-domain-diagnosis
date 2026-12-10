# -*- coding: utf-8 -*-
"""
轴承级 MMD 对齐（划分 B 29 套版）
在类别平衡采样基础上，加入同类不同轴承间的 MMD 对齐损失
用法：python _blca2_new.py --lam 0.3 --seed 0
"""
import os
import sys
import argparse
import hashlib
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
ORDER_MAX, ORDER_BINS = 20.0, 256
LR, EPOCHS = 1e-3, 20
N_PER_BEARING, N_BEARINGS, N_BATCHES = 16, 2, 180

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TGT_COND = "N15_M07_F10"
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))

# 统一 29 套后的划分 B
SRC_B = {"K001": 0, "K002": 0, "K003": 0,
         "KI01": 1, "KI03": 1, "KI04": 1, "KI14": 1, "KI16": 1,
         "KA01": 2, "KA03": 2, "KA04": 2, "KA05": 2, "KA15": 2}
TGT_B = {"K004": 0, "K005": 0, "K006": 0,
         "KI05": 1, "KI07": 1, "KI08": 1, "KI17": 1, "KI18": 1, "KI21": 1,
         "KA06": 2, "KA07": 2, "KA08": 2, "KA09": 2, "KA16": 2, "KA22": 2, "KA30": 2}


def env_order(sig, rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    s = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    return s / (np.linalg.norm(s) + 1e-8)


def build(conds, cmap, idxs, cache):
    key = hashlib.md5((str(conds) + str(sorted(cmap.items())) + str(idxs) + "L2N").encode()).hexdigest()[:12]
    path = os.path.join(cache, f"mn_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"], d["b"]
    X, Y, B = [], [], []
    bid = 0
    for bearing, label in cmap.items():
        bdir = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(bdir):
            continue
        found = False
        for cond in conds:
            rpm = COND_SPEED[cond]
            files = sorted([f for f in os.listdir(bdir)
                            if f.startswith(cond + "_" + bearing) and f.endswith(".mat")],
                           key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
            files = [files[i] for i in idxs if i < len(files)]
            for f in files:
                try:
                    sig = load_vibration(os.path.join(bdir, f))
                except Exception:
                    continue
                for k in range(len(sig) // WIN):
                    X.append(env_order(sig[k * WIN:(k + 1) * WIN], rpm))
                    Y.append(label); B.append(bid)
                    found = True
        if found:
            bid += 1
    os.makedirs(cache, exist_ok=True)
    X = np.stack(X, 0).astype(np.float32)
    y = np.array(Y, dtype=np.int64)
    b = np.array(B, dtype=np.int64)
    np.savez(path, X=X, y=y, b=b)
    return X, y, b


class DS(Dataset):
    def __init__(self, X, y, b):
        self.X = torch.from_numpy(X); self.y = torch.from_numpy(y); self.b = torch.from_numpy(b)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i].unsqueeze(0), self.y[i], self.b[i]


class BalancedSampler:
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


def mmd_pair(a, b, sigmas=(1.0, 2.0, 4.0)):
    def k(x, y, s):
        return torch.exp(-((x[:, None, :] - y[None, :, :]) ** 2).sum(2) / (2 * s ** 2))
    v = 0.0
    for s in sigmas:
        v = v + k(a, a, s).mean() + k(b, b, s).mean() - 2 * k(a, b, s).mean()
    return v / len(sigmas)


def align_loss(feat, y, bid):
    total, n = 0.0, 0
    for c in y.unique():
        m = y == c
        bset = bid[m].unique()
        if len(bset) < 2:
            continue
        fc = feat[m]; bc = bid[m]
        for i in range(len(bset)):
            for j in range(i + 1, len(bset)):
                a = fc[bc == bset[i]]; b = fc[bc == bset[j]]
                if len(a) > 1 and len(b) > 1:
                    total = total + mmd_pair(a, b); n += 1
    return total / max(n, 1)


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, y, _ in ld:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")

    Xs, ys, bs = build(SRC_CONDS, SRC_B, TRAIN_IDX, cache)
    Xv, yv, bv = build(SRC_CONDS, SRC_B, VAL_IDX, cache)
    Xt, yt, bt = build([TGT_COND], TGT_B, TEST_IDX, cache)
    tr = DataLoader(DS(Xs, ys, bs), batch_sampler=BalancedSampler(ys, bs))
    va = DataLoader(DS(Xv, yv, bv), batch_size=192)
    te = DataLoader(DS(Xt, yt, bt), batch_size=192)

    model = Net().to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    wp = os.path.join(HERE, f"best_mn_{a.seed}.pt")
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        for x, y, b in tr:
            x, y, b = x.to(dev), y.to(dev), b.to(dev)
            f = model.features(x)
            loss = ce(model.head(f), y) + a.lam * align_loss(f, y, b)
            opt.zero_grad(); loss.backward(); opt.step()
        v = acc(model, va, dev)
        if v > best:
            best = v; torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"  [MMD对齐 lam={a.lam}] seed={a.seed}  源验证={best:.4f}  目标域={t:.4f}", flush=True)


if __name__ == "__main__":
    main()
