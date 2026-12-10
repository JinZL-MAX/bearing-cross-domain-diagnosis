# -*- coding: utf-8 -*-
"""
假设验证：L2 归一化抹掉了幅值信息，导致低幅值轴承无法识别
做法：保持包络阶次谱的 L2 归一化不变，额外把窗口的 log-RMS 接到分类头
      head: Linear(d+1 -> 3)
配置：与最优基线一致（类别平衡采样 + 谱增强 噪声+幅值）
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
from sklearn.metrics import classification_report, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
STEP = WIN
ORDER_MAX, ORDER_BINS = 20.0, 256
LR = 1e-3
N_PER_BEARING, N_BEARINGS, N_BATCHES = 16, 2, 180

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TGT_COND = "N15_M07_F10"
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))

SRC3 = {"K001": 0, "K002": 0, "K003": 0, "KI01": 1, "KI03": 1, "KI04": 1,
        "KI14": 1, "KI16": 1, "KA01": 2, "KA03": 2, "KA05": 2, "KA04": 2, "KA15": 2}
TGT3 = {"K004": 0, "K005": 0, "K006": 0, "KI05": 1, "KI07": 1, "KI08": 1,
        "KI17": 1, "KI18": 1, "KI21": 1, "KA06": 2, "KA07": 2, "KA08": 2,
        "KA09": 2, "KA16": 2, "KA22": 2, "KA30": 2}
CLASS_NAMES = ["健康", "内圈", "外圈"]


def feat(sig, rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    amp = float(np.log(np.sqrt(np.mean(sig ** 2)) + 1e-8))
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    s = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    s = s / (np.linalg.norm(s) + 1e-8)
    return s, amp


def build(conds, cmap, idxs, cache):
    key = hashlib.md5((str(sorted(conds)) + str(sorted(cmap.items())) + str(idxs) + "amp").encode()).hexdigest()[:12]
    path = os.path.join(cache, f"am_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["A"], d["y"], d["b"]
    X, A, Y, B = [], [], [], []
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
                n = (len(sig) - WIN) // STEP + 1
                for k in range(n):
                    s, a = feat(sig[k * STEP:k * STEP + WIN], rpm)
                    X.append(s); A.append(a); Y.append(label); B.append(bid)
                    found = True
        if found:
            bid += 1
    os.makedirs(cache, exist_ok=True)
    X = np.stack(X, 0).astype(np.float32)
    A = np.array(A, dtype=np.float32).reshape(-1, 1)
    y = np.array(Y, dtype=np.int64)
    b = np.array(B, dtype=np.int64)
    np.savez(path, X=X, A=A, y=y, b=b)
    return X, A, y, b


class DS(Dataset):
    def __init__(self, X, A, y, b):
        self.X = torch.from_numpy(X); self.A = torch.from_numpy(A)
        self.y = torch.from_numpy(y); self.b = torch.from_numpy(b)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.X[i].unsqueeze(0), self.A[i], self.y[i], self.b[i]


class BalancedSampler:
    def __init__(self, y, b, n_batches=N_BATCHES):
        self.g = defaultdict(list)
        for i, (yy, bb) in enumerate(zip(y, b)):
            self.g[(int(yy), int(bb))].append(i)
        self.cls = sorted({c for c, _ in self.g})
        self.brg = {c: sorted({bb for (cc, bb) in self.g if cc == c}) for c in self.cls}
        self.n = n_batches
    def __len__(self): return self.n
    def __iter__(self):
        for _ in range(self.n):
            idx = []
            for c in self.cls:
                bs = random.sample(self.brg[c], min(N_BEARINGS, len(self.brg[c])))
                for bb in bs:
                    pool = self.g[(c, bb)]
                    idx.extend(random.sample(pool, min(N_PER_BEARING, len(pool))))
            yield idx


class Net(nn.Module):
    def __init__(self, seq=256, patch=8, d=128, nc=3):
        super().__init__()
        self.pe = nn.Conv1d(1, d, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, seq // patch, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=256,
                                           dropout=0.3, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(d)
        self.amp = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        self.head = nn.Linear(d + 16, nc)

    def forward(self, x, a):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        f = self.norm(h[:, 0])
        g = self.amp(a)
        return self.head(torch.cat([f, g], 1))


def augment(x):
    B, _, L = x.shape
    dev = x.device
    eps = torch.rand(B, 1, 1, device=dev) * 0.05
    out = x + torch.randn_like(x) * eps
    d = (torch.rand(B, 1, 1, device=dev) * 2 - 1) * 0.2
    out = out * (1 + d)
    return F.normalize(out, dim=2)


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, a, y, _ in ld:
            ok += (m(x.to(dev), a.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")

    print(f"[幅值特征] seed={a.seed}")
    Xs, As, ys, bs = build(SRC_CONDS, SRC3, TRAIN_IDX, cache)
    Xv, Av, yv, bv = build(SRC_CONDS, SRC3, VAL_IDX, cache)
    Xt, At, yt, bt = build([TGT_COND], TGT3, TEST_IDX, cache)
    print("  源训练 %s | 目标 %s" % (Xs.shape, Xt.shape))

    mu, sd = As.mean(0, keepdims=True), As.std(0, keepdims=True) + 1e-8
    As = (As - mu) / sd; Av = (Av - mu) / sd; At = (At - mu) / sd

    tr = DataLoader(DS(Xs, As, ys, bs), batch_sampler=BalancedSampler(ys, bs))
    va = DataLoader(DS(Xv, Av, yv, bv), batch_size=256)
    te = DataLoader(DS(Xt, At, yt, bt), batch_size=256)

    model = Net().to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    wp = os.path.join(HERE, f"best_amp_{a.seed}.pt")
    best = 0.0
    for ep in range(1, a.epochs + 1):
        model.train()
        for x, amp, y, _ in tr:
            x, amp, y = x.to(dev), amp.to(dev), y.to(dev)
            x = augment(x)
            opt.zero_grad()
            ce(model(x, amp), y).backward()
            opt.step()
        v = acc(model, va, dev)
        if v > best:
            best = v
            torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"  最佳源验证={best:.4f}  目标域准确率={t:.4f}")
    model.eval(); ps = []
    with torch.no_grad():
        for x, amp, y, _ in te:
            ps.append(model(x.to(dev), amp.to(dev)).argmax(1).cpu().numpy())
    yp = np.concatenate(ps)
    print(classification_report(yt, yp, target_names=CLASS_NAMES, digits=4))
    print(confusion_matrix(yt, yp))


if __name__ == "__main__":
    main()
