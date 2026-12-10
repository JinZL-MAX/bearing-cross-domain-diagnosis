# -*- coding: utf-8 -*-
"""
P0 基线对比（划分 D，统一以类别平衡采样为基础）
  base  : 类别平衡采样（本文基线）
  dann  : + 域对抗（3 个源域工况之间对抗，GRL）
  coral : + Deep CORAL（对齐各源域二阶统计量）
  mixup : + 谱域 Mixup
用法：python _baselines.py --mode dann --seed 0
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
ORDER_MAX, ORDER_BINS = 20.0, 256
LR, EPOCHS = 1e-3, 20
N_PER_BEARING, N_BEARINGS, N_BATCHES = 16, 2, 180
LAMBDA_DANN, LAMBDA_CORAL = 0.1, 0.5

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TGT_COND = "N15_M07_F10"
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))

SRC3 = {
    "K004": 0, "K002": 0, "K006": 0,
    "KI14": 1, "KI05": 1, "KI17": 1, "KI08": 1, "KI18": 1, "KI01": 1,
    "KA22": 2, "KA07": 2, "KA09": 2, "KA05": 2, "KA30": 2, "KA04": 2,
}
TGT3 = {
    "K005": 0, "K003": 0, "K001": 0,
    "KI03": 1, "KI07": 1, "KI21": 1, "KI04": 1, "KI16": 1,
    "KA15": 2, "KA08": 2, "KA06": 2, "KA03": 2, "KA01": 2, "KA16": 2,
}
CLASS_NAMES = ["健康", "内圈", "外圈"]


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
    key = hashlib.md5((str(conds) + str(sorted(cmap.items())) + str(idxs) + "BL").encode()).hexdigest()[:12]
    path = os.path.join(cache, f"bl_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"], d["b"], d["d"]
    X, Y, B, Dm = [], [], [], []
    bid = 0
    for bearing, label in cmap.items():
        bdir = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(bdir):
            continue
        found = False
        for di, cond in enumerate(conds):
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
                    Y.append(label); B.append(bid); Dm.append(di)
                    found = True
        if found:
            bid += 1
    os.makedirs(cache, exist_ok=True)
    X = np.stack(X, 0).astype(np.float32)
    y = np.array(Y, dtype=np.int64)
    b = np.array(B, dtype=np.int64)
    d = np.array(Dm, dtype=np.int64)
    np.savez(path, X=X, y=y, b=b, d=d)
    return X, y, b, d


class DS(Dataset):
    def __init__(self, X, y, b, d):
        self.X = torch.from_numpy(X); self.y = torch.from_numpy(y)
        self.b = torch.from_numpy(b); self.d = torch.from_numpy(d)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i].unsqueeze(0), self.y[i], self.b[i], self.d[i]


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


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Net(nn.Module):
    def __init__(self, seq=256, patch=8, dd=128, nc=3, ndom=3):
        super().__init__()
        self.pe = nn.Conv1d(1, dd, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, seq // patch, dd))
        self.cls = nn.Parameter(torch.zeros(1, 1, dd))
        layer = nn.TransformerEncoderLayer(d_model=dd, nhead=4, dim_feedforward=256,
                                           dropout=0.3, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(dd)
        self.head = nn.Linear(dd, nc)
        self.dom = nn.Linear(dd, ndom)

    def features(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.norm(h[:, 0])

    def forward(self, x):
        return self.head(self.features(x))


def coral_loss(feats, doms):
    """各源域特征协方差两两对齐"""
    loss, n = 0.0, 0
    uniq = [d for d in doms.unique().tolist() if (doms == d).sum() > 4]
    mats = {}
    for d in uniq:
        f = feats[doms == d]
        f = f - f.mean(0, keepdim=True)
        c = f.t() @ f / (f.size(0) - 1)
        mats[d] = c
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            ci, cj = mats[uniq[i]], mats[uniq[j]]
            loss = loss + ((ci - cj) ** 2).sum() / (4 * ci.size(0) ** 2)
            n += 1
    return loss / max(n, 1)


def mixup(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    xm = lam * x + (1 - lam) * x[idx]
    ym = lam * y + (1 - lam) * y[idx]
    return xm, ym


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, y, _, _ in ld:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="base", choices=["base", "dann", "coral", "mixup"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")

    Xs, ys, bs, ds = build(SRC_CONDS, SRC3, TRAIN_IDX, cache)
    Xv, yv, bv, dv = build(SRC_CONDS, SRC3, VAL_IDX, cache)
    Xt, yt, bt, dt = build([TGT_COND], TGT3, TEST_IDX, cache)

    tr = DataLoader(DS(Xs, ys, bs, ds), batch_sampler=BalancedSampler(ys, bs))
    va = DataLoader(DS(Xv, yv, bv, dv), batch_size=192)
    te = DataLoader(DS(Xt, yt, bt, dt), batch_size=192)

    model = Net(ndom=len(SRC_CONDS)).to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    wp = os.path.join(HERE, f"best_bl_{a.mode}_{a.seed}.pt")
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        for x, y, _, dom in tr:
            x, y, dom = x.to(dev), y.to(dev), dom.to(dev)
            opt.zero_grad()
            if a.mode == "mixup":
                xm, ym = mixup(x, F.one_hot(y, 3).float())
                loss = -(ym * F.log_softmax(model(xm), 1)).sum(1).mean()
            else:
                f = model.features(x)
                loss = ce(model.head(f), y)
                if a.mode == "dann":
                    loss = loss + LAMBDA_DANN * ce(model.dom(GRL.apply(f, LAMBDA_DANN)), dom)
                elif a.mode == "coral":
                    loss = loss + LAMBDA_CORAL * coral_loss(f, dom)
            loss.backward(); opt.step()
        v = acc(model, va, dev)
        if v > best:
            best = v; torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"[{a.mode:6s}] seed={a.seed}  源验证={best:.4f}  目标域={t:.4f}", flush=True)
    if a.seed == 0:
        model.eval(); ps = []
        with torch.no_grad():
            for x, y, _, _ in te:
                ps.append(model(x.to(dev)).argmax(1).cpu().numpy())
        yp = np.concatenate(ps)
        print(classification_report(yt, yp, target_names=CLASS_NAMES, digits=3))


if __name__ == "__main__":
    main()
