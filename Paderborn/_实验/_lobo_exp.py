# -*- coding: utf-8 -*-
"""
留一轴承交叉验证（LOBO）
28 折：每折 1 套轴承做目标域（N15_M07_F10），其余 27 套做源域（前三个工况）
配置沿用最优基线：类别平衡采样 + 谱域增强（噪声+幅值）
"""
import os
import sys
import argparse
import hashlib
import random
import time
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
LR = 1e-3
N_PER_BEARING, N_BEARINGS, N_BATCHES = 16, 2, 180

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TGT_COND = "N15_M07_F10"
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))

ALL28 = {
    "K001": 0, "K002": 0, "K003": 0, "K004": 0, "K005": 0, "K006": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA01": 2, "KA03": 2, "KA04": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2,
    "KA09": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
NAMES = list(ALL28.keys())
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


def build_all(conds, idxs, cache, tag):
    key = hashlib.md5((str(sorted(conds)) + str(idxs) + tag).encode()).hexdigest()[:12]
    path = os.path.join(cache, f"lobo_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"], d["b"]
    X, Y, B = [], [], []
    for bid, (bearing, label) in enumerate(ALL28.items()):
        bdir = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(bdir):
            continue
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
                n = len(sig) // WIN
                for k in range(n):
                    X.append(env_order(sig[k * WIN:(k + 1) * WIN], rpm))
                    Y.append(label)
                    B.append(bid)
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
        self.head = nn.Linear(d, nc)
    def forward(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.head(self.norm(h[:, 0]))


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
        for x, y, _ in ld:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--folds", default="all")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")

    print("=== 构建全量数据（28 套 × 4 工况）===")
    t0 = time.time()
    Str, ytr, btr = build_all(SRC_CONDS, TRAIN_IDX, cache, "train")
    Sva, yva, bva = build_all(SRC_CONDS, VAL_IDX, cache, "val")
    Ste, yte, bte = build_all([TGT_COND], TEST_IDX, cache, "test")
    print("  train %s | val %s | test %s  （%.1f 分钟）"
          % (Str.shape, Sva.shape, Ste.shape, (time.time() - t0) / 60))

    folds = list(range(len(NAMES))) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
    results = []
    all_true, all_pred = [], []

    for fi in folds:
        bearing = NAMES[fi]
        cls = ALL28[bearing]
        mtr = btr != fi
        mva = bva != fi
        mte = bte == fi
        Xs, ys, bs = Str[mtr], ytr[mtr], btr[mtr]
        Xv, yv, bv = Sva[mva], yva[mva], bva[mva]
        Xt, yt, bt = Ste[mte], yte[mte], bte[mte]
        if len(Xt) == 0:
            continue
        best_of_seeds = []
        for seed in seeds:
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            tr = DataLoader(DS(Xs, ys, bs), batch_sampler=BalancedSampler(ys, bs))
            va = DataLoader(DS(Xv, yv, bv), batch_size=256)
            te = DataLoader(DS(Xt, yt, bt), batch_size=256)
            model = Net().to(dev)
            ce = nn.CrossEntropyLoss()
            opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
            wp = os.path.join(HERE, f"_lobo_{fi}_{seed}.pt")
            best = 0.0
            for ep in range(a.epochs):
                model.train()
                for x, y, _ in tr:
                    x, y = x.to(dev), y.to(dev)
                    x = augment(x)
                    opt.zero_grad()
                    ce(model(x), y).backward()
                    opt.step()
                v = acc(model, va, dev)
                if v > best:
                    best = v
                    torch.save(model.state_dict(), wp)
            model.load_state_dict(torch.load(wp, map_location=dev))
            model.eval()
            preds = []
            with torch.no_grad():
                for x, y, _ in te:
                    preds.append(model(x.to(dev)).argmax(1).cpu().numpy())
            pred = np.concatenate(preds)
            best_of_seeds.append(float((pred == yt).mean()))
            all_true.append(yt)
            all_pred.append(pred)
        acc_f = float(np.mean(best_of_seeds))
        results.append((bearing, cls, acc_f))
        cnt = np.bincount(pred, minlength=3)
        print(f"  fold {fi+1:2d}/28  {bearing}({CLASS_NAMES[cls]})  目标域召回={acc_f:.4f}  "
              f"[{len(Xt)} 样本]  预测分布: 健康{cnt[0]} 内圈{cnt[1]} 外圈{cnt[2]}")

    arr = np.array([r[2] for r in results])
    print("\n===== LOBO 汇总 =====")
    print(f"  折数: {len(results)}   种子: {seeds}   epochs: {a.epochs}")
    print(f"  平均准确率: {arr.mean():.4f} ± {arr.std(ddof=1):.4f}")
    print(f"  最低: {arr.min():.4f}   最高: {arr.max():.4f}")
    for c in (0, 1, 2):
        v = [r[2] for r in results if r[1] == c]
        if v:
            print(f"  {CLASS_NAMES[c]}: {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}  (n={len(v)})")
    yt_all = np.concatenate(all_true); yp_all = np.concatenate(all_pred)
    print(f"\n  汇总混淆矩阵（全部 {len(yt_all)} 个样本）:")
    print(confusion_matrix(yt_all, yp_all))
    print(classification_report(yt_all, yp_all, target_names=CLASS_NAMES, digits=4))


if __name__ == "__main__":
    main()
