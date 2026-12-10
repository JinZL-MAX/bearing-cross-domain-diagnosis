# -*- coding: utf-8 -*-
"""
轴承级类内对齐（Bearing-Level Class Alignment, BLCA）
动机：MMD 矩阵显示模型学到的特征按"轴承"聚类，而非按"类别"
做法：在交叉熵之外，最小化"同类故障、不同轴承"之间的特征分布差异
      L = CE + λ · L_align
      L_align = Σ_c Σ_b (n_cb/N_c) · ||μ_cb − μ_c||²
      其中 μ_cb = 类 c 中轴承 b 的特征均值，μ_c = 类 c 的总体均值

数据与划分完全沿用划分 B（跨工况、不同轴承，3 分类）
"""
import os
import sys
import argparse
import hashlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from paderborn_loader import DATA_DIR, load_vibration

FS = 64000
WIN = 8192
ORDER_MAX = 20.0
ORDER_BINS = 256
BATCH = 96
LR = 1e-3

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
        f = self.features(x)
        return self.head(f)

    def features(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.norm(h[:, 0])


def align_loss(feat, y, b):
    """类内轴承均值与类均值之间的加权方差"""
    total = feat.new_zeros(())
    cnt_cls = 0
    for c in y.unique():
        m = y == c
        f_c = feat[m]
        b_c = b[m]
        if len(f_c) < 2:
            continue
        mu_c = f_c.mean(0)
        var = feat.new_zeros(())
        n_tot = 0
        for bb in b_c.unique():
            mb = b_c == bb
            if mb.sum() < 2:
                continue
            mu_b = f_c[mb].mean(0)
            var = var + mb.sum().float() * ((mu_b - mu_c) ** 2).sum()
            n_tot += int(mb.sum())
        if n_tot > 0:
            total = total + var / n_tot
            cnt_cls += 1
    return total / max(cnt_cls, 1)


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
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")

    print(f"[BLCA] λ={a.lam}  seed={a.seed}")
    Xs, ys, bs = build(SRC_CONDS, SRC3, TRAIN_IDX, cache)
    Xv, yv, _ = build(SRC_CONDS, SRC3, VAL_IDX, cache)
    Xt, yt, _ = build([TGT_COND], TGT3, TEST_IDX, cache)
    print("  源训练 %s  源验证 %s  目标 %s" % (Xs.shape, Xv.shape, Xt.shape))

    tr = DataLoader(DS(Xs, ys, bs), batch_size=BATCH, shuffle=True, drop_last=True)
    va = DataLoader(DS(Xv, yv, np.zeros(len(yv), dtype=np.int64)), batch_size=256)
    te = DataLoader(DS(Xt, yt, np.zeros(len(yt), dtype=np.int64)), batch_size=256)

    model = Net().to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    wp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"best_blca_{a.lam}.pt")
    best = 0.0
    for ep in range(1, a.epochs + 1):
        model.train()
        tot_l = tot_ce = tot_al = 0.0
        nb = 0
        for x, y, b in tr:
            x, y, b = x.to(dev), y.to(dev), b.to(dev)
            opt.zero_grad()
            f = model.features(x)
            logits = model.head(f)
            l_ce = ce(logits, y)
            l_al = align_loss(f, y, b) if a.lam > 0 else torch.zeros((), device=dev)
            loss = l_ce + a.lam * l_al
            loss.backward()
            opt.step()
            tot_l += loss.item(); tot_ce += l_ce.item(); tot_al += float(l_al); nb += 1
        v = acc(model, va, dev)
        if v > best:
            best = v
            torch.save(model.state_dict(), wp)
        if ep % 5 == 0 or ep == 1:
            print(f"  ep{ep:02d} loss={tot_l/nb:.4f} ce={tot_ce/nb:.4f} align={tot_al/nb:.4f} val={v:.4f}")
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
