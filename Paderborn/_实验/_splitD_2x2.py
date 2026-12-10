# -*- coding: utf-8 -*-
"""
划分 D 下的 2x2：划分 A（同轴承跨工况） vs 划分 D（不同轴承跨工况）
输入：时域原始波形 8192 点 / 包络阶次谱 256 点
配置与 _unified_exp.py 一致（batch 64，20 epochs，源域验证选模型）
"""
import os
import sys
import argparse
import hashlib
import random

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
ORDER_MAX, ORDER_BINS = 20.0, 256
LR, BATCH, EPOCHS = 1e-3, 64, 20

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
ALL29 = dict(SRC3); ALL29.update(TGT3)
CLASS_NAMES = ["健康", "内圈", "外圈"]


def feat(sig, rpm, kind):
    if kind == "env":
        env = np.abs(signal.hilbert(sig))
        env = env - env.mean()
        mag = np.abs(np.fft.rfft(env))
        f = np.fft.rfftfreq(len(env), d=1.0 / FS)
        fr = max(rpm / 60.0, 1e-6)
        grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
        s = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
        return s / (np.linalg.norm(s) + 1e-8)
    x = sig.astype(np.float32)
    x = x - x.mean()
    return x / (np.std(x) + 1e-8)


def build(conds, cmap, idxs, kind, cache):
    key = hashlib.md5((str(sorted(conds)) + str(sorted(cmap.items())) + str(idxs) + kind + "D2").encode()).hexdigest()[:12]
    path = os.path.join(cache, f"x2_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"]
    X, Y = [], []
    for bearing, label in cmap.items():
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
                    X.append(feat(sig[k * WIN:(k + 1) * WIN], rpm, kind))
                    Y.append(label)
    os.makedirs(cache, exist_ok=True)
    X = np.stack(X, 0).astype(np.float32)
    y = np.array(Y, dtype=np.int64)
    np.savez(path, X=X, y=y)
    return X, y


class DS(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X); self.y = torch.from_numpy(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i].unsqueeze(0), self.y[i]


class Net(nn.Module):
    def __init__(self, L, patch=8, d=128, nc=3):
        super().__init__()
        self.pe = nn.Conv1d(1, d, patch, patch)
        n = L // patch
        self.pos = nn.Parameter(torch.zeros(1, n, d))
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


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, y in ld:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def run(split, kind, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")
    tgt_map = ALL29 if split == "A" else TGT3
    src_map = ALL29 if split == "A" else SRC3          # ← 修正：划分 D 的源域只能用 SRC3
    Xs, ys = build(SRC_CONDS, src_map, TRAIN_IDX, kind, cache)
    Xv, yv = build(SRC_CONDS, src_map, VAL_IDX, kind, cache)
    Xt, yt = build([TGT_COND], tgt_map, TEST_IDX, kind, cache)
    tr = DataLoader(DS(Xs, ys), batch_size=BATCH, shuffle=True)
    va = DataLoader(DS(Xv, yv), batch_size=256)
    te = DataLoader(DS(Xt, yt), batch_size=256)
    model = Net(Xs.shape[1]).to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    wp = os.path.join(HERE, f"best_2x2_{split}_{kind}_{seed}.pt")
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); ce(model(x), y).backward(); opt.step()
        v = acc(model, va, dev)
        if v > best:
            best = v; torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"  split={split} input={kind:8s} seed={seed}  源验证={best:.4f}  目标域={t:.4f}")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(f"[划分 D 下的 2x2] seed={a.seed}")
    res = {}
    for split in ("A", "D"):
        for kind in ("time", "env"):
            res[(split, kind)] = run(split, kind, a.seed)
    print()
    print("=== 2x2 汇总 ===")
    print(f"{'输入':<12}{'划分A':>10}{'划分D':>10}{'下降':>10}")
    for kind, nm in (("time", "时域波形"), ("env", "包络阶次谱")):
        A, D = res[("A", kind)], res[("D", kind)]
        print(f"{nm:<12}{A*100:>9.2f}%{D*100:>9.2f}%{(D-A)*100:>+10.2f}")


if __name__ == "__main__":
    main()
