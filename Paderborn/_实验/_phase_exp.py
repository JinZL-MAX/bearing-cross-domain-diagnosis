# -*- coding: utf-8 -*-
"""
相位特征单独实验（不结合包络谱）
特征：每个窗口对 BPFO / BPFI 两个候选阶次算相对谐波相位 ψ2、ψ3
     用 [cosψ2, sinψ2, cosψ3, sinψ3] 编码 → 每个候选 4 维，共 8 维
分类器：MLP(8→64→64→3)
数据：划分 B（12 套源轴承 × 3 工况训练，16 套目标轴承测试）
"""
import os
import sys
import argparse
import hashlib

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS = 64000
WIN = 8192
BPFO, BPFI = 3.0498, 4.9502
CAND = [BPFO, BPFI]
HARM = [2, 3]

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
SRC_CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TGT_COND = "N15_M07_F10"

SRC3 = {"K001": 0, "K002": 0, "K003": 0, "KI01": 1, "KI03": 1, "KI04": 1,
        "KI14": 1, "KI16": 1, "KA01": 2, "KA03": 2, "KA05": 2, "KA04": 2, "KA15": 2}
TGT3 = {"K004": 0, "K005": 0, "K006": 0, "KI05": 1, "KI07": 1, "KI08": 1,
        "KI17": 1, "KI18": 1, "KI21": 1, "KA06": 2, "KA07": 2, "KA08": 2,
        "KA09": 2, "KA16": 2, "KA22": 2, "KA30": 2}
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))
CLASS_NAMES = ["健康", "内圈", "外圈"]

_BASIS = {}


def basis(rpm):
    """预计算单频 DFT 的指数基，按转频缓存"""
    key = round(rpm, 3)
    if key not in _BASIS:
        fr = rpm / 60.0
        n = np.arange(WIN)
        b = {}
        for c in CAND:
            f0 = c * fr
            b[("c1", c)] = np.exp(-1j * 2 * np.pi * f0 * n / FS)
            for h in HARM:
                b[(h, c)] = np.exp(-1j * 2 * np.pi * h * f0 * n / FS)
        _BASIS[key] = b
    return _BASIS[key]


def phase_feat(env, rpm):
    b = basis(rpm)
    feats = []
    for c in CAND:
        c1 = np.sum(env * b[("c1", c)])
        phi1 = np.angle(c1)
        row = []
        for h in HARM:
            ch = np.sum(env * b[(h, c)])
            psi = np.angle(ch) - h * phi1
            row.extend([np.cos(psi), np.sin(psi)])
        feats.extend(row)
    return np.asarray(feats, dtype=np.float32)


def build(conds, cmap, idxs, cache):
    key = hashlib.md5((str(sorted(conds)) + str(sorted(cmap.items())) + str(idxs)).encode()).hexdigest()[:12]
    path = os.path.join(cache, f"ph_{key}.npz")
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
                for i in range(n):
                    w = sig[i * WIN:(i + 1) * WIN]
                    env = np.abs(signal.hilbert(w))
                    env = env - env.mean()
                    X.append(phase_feat(env, rpm))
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
    def __getitem__(self, i): return self.X[i], self.y[i]


class MLP(nn.Module):
    def __init__(self, d, nc=3, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(h, nc))
    def forward(self, x): return self.net(x)


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, y in ld:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def run(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")

    Xs, ys = build(SRC_CONDS, SRC3, TRAIN_IDX, cache)
    Xv, yv = build(SRC_CONDS, SRC3, VAL_IDX, cache)
    Xt, yt = build([TGT_COND], TGT3, TEST_IDX, cache)
    print("  特征维度 %d | 源训练 %s 源验证 %s 目标 %s" % (Xs.shape[1], Xs.shape, Xv.shape, Xt.shape))

    mu = Xs.mean(0, keepdims=True); sd = Xs.std(0, keepdims=True) + 1e-8
    Xs = (Xs - mu) / sd; Xv = (Xv - mu) / sd; Xt = (Xt - mu) / sd

    tr = DataLoader(DS(Xs, ys), batch_size=128, shuffle=True)
    va = DataLoader(DS(Xv, yv), batch_size=256)
    te = DataLoader(DS(Xt, yt), batch_size=256)

    model = MLP(Xs.shape[1]).to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = 0.0; wp = os.path.join(HERE, f"best_phase_{seed}.pt")
    for ep in range(1, 41):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            loss = ce(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        v = acc(model, va, dev)
        if v > best:
            best = v
            torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"  seed={seed} 最佳源验证={best:.4f} 目标域准确率={t:.4f}")
    return best, t, model, te, dev, yt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("[相位特征单独实验] 8 维（BPFO/BPFI × ψ2/ψ3 的 cos/sin）")
    best, t, model, te, dev, yt = run(a.seed)
    model.eval()
    ps = []
    with torch.no_grad():
        for x, y in te:
            ps.append(model(x.to(dev)).argmax(1).cpu().numpy())
    yp = np.concatenate(ps)
    print(classification_report(yt, yp, target_names=CLASS_NAMES, digits=4))
    print(confusion_matrix(yt, yp))


if __name__ == "__main__":
    main()
