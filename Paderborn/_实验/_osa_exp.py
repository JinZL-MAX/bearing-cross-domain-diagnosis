# -*- coding: utf-8 -*-
"""
谱域数据增强实验（Order-Spectrum Augmentation, OSA）
在包络阶次谱上做物理变换，扩充"损伤形态"的多样性，针对类内异质性

五种变换（可单独开关）：
  noise   加性高斯噪声        S' = S + ε·N(0,1),  ε~U(0,0.05)
  amp     幅值缩放            S' = S·(1+δ),      δ~U(-0.2,0.2)
  jitter  阶次轴微小滚动      S' = roll(S, k),   k~{-2..2}
  mask    随机频带掩蔽        S'[b:b+w] = 0,     w~U(2,6) 阶次
  floor   底噪抬升            S' = S + c,        c~U(0,0.1)

基线：类别平衡采样（BLCA-v2 的采样器），训练集在线增强
"""
import os
import sys
import argparse
import hashlib
import random
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from paderborn_loader import DATA_DIR, load_vibration

FS = 64000
WIN = 8192
ORDER_MAX = 20.0
ORDER_BINS = 256
LR = 1e-3
N_PER_BEARING = 16
N_BEARINGS = 2
N_BATCHES = 180

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TGT_COND = "N15_M07_F10"

SRC3 = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI14": 1,
    "KA01": 2, "KA03": 2, "KA05": 2, "KA04": 2, "KA15": 2,
}
TGT3 = {
    "K004": 0, "K005": 0, "K006": 0,
    "KI05": 1, "KI07": 1, "KI08": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA06": 2, "KA07": 2, "KA08": 2, "KA09": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))
CLASS_NAMES = ["健康", "内圈", "外圈"]


def env_order(sig, rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    spec = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8)


def build(conds, cmap, idxs, cache_dir):
    key = hashlib.md5((str(sorted(conds)) + str(sorted(cmap.items())) + str(idxs)).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"cache_{key}.npz")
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
        for c in conds:
            rpm = COND_SPEED[c]
            files = sorted([f for f in os.listdir(bdir)
                            if f.startswith(c + "_" + bearing) and f.endswith(".mat")],
                           key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
            files = [files[i] for i in idxs if i < len(files)]
            for f in files:
                try:
                    sig = load_vibration(os.path.join(bdir, f))
                except Exception:
                    continue
                n = len(sig) // WIN
                for k in range(n):
                    X.append(env_order(sig[k * WIN:(k + 1) * WIN], rpm))
                    Y.append(label)
                    B.append(bid)
                    found = True
        if found:
            bid += 1
    os.makedirs(cache_dir, exist_ok=True)
    X = np.stack(X, 0).astype(np.float32)
    y = np.array(Y, dtype=np.int64)
    b = np.array(B, dtype=np.int64)
    np.savez(path, X=X, y=y, b=b)
    return X, y, b


class DS(Dataset):
    def __init__(self, X, y, b):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.b = torch.from_numpy(b)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i].unsqueeze(0), self.y[i], self.b[i]


class BalancedSampler:
    def __init__(self, y, b, n_batches=N_BATCHES):
        self.groups = defaultdict(list)
        for i, (yy, bb) in enumerate(zip(y, b)):
            self.groups[(int(yy), int(bb))].append(i)
        self.classes = sorted({c for (c, _) in self.groups})
        self.bearings = {c: sorted({bb for (cc, bb) in self.groups if cc == c}) for c in self.classes}
        self.n_batches = n_batches

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            idx = []
            for c in self.classes:
                bs = random.sample(self.bearings[c], min(N_BEARINGS, len(self.bearings[c])))
                for bb in bs:
                    pool = self.groups[(c, bb)]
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
        self.head = nn.Linear(d, nc)

    def forward(self, x):
        return self.head(self.features(x))

    def features(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.norm(h[:, 0])


def augment(x, ops):
    """x: [B,1,L] 已 L2 归一化"""
    B, _, L = x.shape
    dev = x.device
    out = x.clone()
    if "noise" in ops:
        eps = (torch.rand(B, 1, 1, device=dev) * 0.05)
        out = out + torch.randn_like(out) * eps
    if "amp" in ops:
        d = (torch.rand(B, 1, 1, device=dev) * 2 - 1) * 0.2
        out = out * (1 + d)
    if "floor" in ops:
        c = (torch.rand(B, 1, 1, device=dev) * 0.1)
        out = out + c
    if "jitter" in ops:
        k = torch.randint(-2, 3, (B,), device=dev)
        out = torch.stack([torch.roll(out[i], int(k[i]), dims=-1) for i in range(B)], 0)
    if "mask" in ops:
        for i in range(B):
            w = int(torch.randint(2, 7, (1,)).item())
            s = int(torch.randint(0, L - w, (1,)).item())
            out[i, :, s:s + w] = 0.0
    return F.normalize(out, dim=2)


def acc(model, loader, dev):
    model.eval()
    ok = tot = 0
    with torch.no_grad():
        for x, y, _ in loader:
            ok += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
            tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", default="noise,amp,jitter,mask,floor")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ops = [s for s in a.ops.split(",") if s]

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")

    print(f"[OSA] ops={ops} seed={a.seed}")
    Xs, ys, bs = build(SRC_CONDS, SRC3, TRAIN_IDX, cache)
    Xv, yv, _ = build(SRC_CONDS, SRC3, VAL_IDX, cache)
    Xt, yt, _ = build([TGT_COND], TGT3, TEST_IDX, cache)
    print("  源训练 %s  源验证 %s  目标 %s" % (Xs.shape, Xv.shape, Xt.shape))

    tr = DataLoader(DS(Xs, ys, bs), batch_sampler=BalancedSampler(ys, bs))
    va = DataLoader(DS(Xv, yv, np.zeros(len(yv), dtype=np.int64)), batch_size=256)
    te = DataLoader(DS(Xt, yt, np.zeros(len(yt), dtype=np.int64)), batch_size=256)

    model = Net().to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    tag = a.ops.replace(",", "-")
    wp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"best_osa_{tag}_{a.seed}.pt")
    best = 0.0
    for ep in range(1, a.epochs + 1):
        model.train()
        tot_ce = nb = 0
        for x, y, _ in tr:
            x, y = x.to(dev), y.to(dev)
            x = augment(x, ops)
            opt.zero_grad()
            l = ce(model(x), y)
            l.backward()
            opt.step()
            tot_ce += l.item(); nb += 1
        v = acc(model, va, dev)
        if v > best:
            best = v
            torch.save(model.state_dict(), wp)
        if ep % 5 == 0 or ep == 1:
            print(f"  ep{ep:02d} ce={tot_ce/nb:.4f} val={v:.4f}")
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"\n最佳源验证={best:.4f}  目标域准确率={t:.4f}")

    model.eval()
    ps, ts = [], []
    with torch.no_grad():
        for x, y, _ in te:
            ps.append(model(x.to(dev)).argmax(1).cpu().numpy()); ts.append(y.numpy())
    yp = np.concatenate(ps); yg = np.concatenate(ts)
    print(classification_report(yg, yp, target_names=CLASS_NAMES, digits=4))
    print(confusion_matrix(yg, yp))


if __name__ == "__main__":
    main()
