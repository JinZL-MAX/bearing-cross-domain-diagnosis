# -*- coding: utf-8 -*-
"""
完整版峰底比（Siddique 四件套）—— 3 分类（健康/内圈/外圈）
相对之前简化版的补齐：
  1. 保护区：算局部底时排除轴频谐波(1~6x)、候选阶次及其谐波
  2. 谐波加权：Σ (1/h)·log(P_h/F_h)，h=1,2
  3. 候选载波带 max：8 个频带各算一遍取最大
  4. 匹配零假设：49 个非物理阶次重跑同样搜索，z 标准化
任务：跨工况 划分 B（不同轴承），3 分类
用法：python _peak2floor_full.py
"""
import os
import sys
import argparse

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
BAND_CENTERS = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000]
BANDS = [(c - 1000, c + 1000) for c in BAND_CENTERS]
SOS = [signal.butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos") for lo, hi in BANDS]

BPFO, BPFI = 3.0498, 4.9502
CANDIDATES = [BPFO, BPFI, 2 * BPFO, 2 * BPFI]     # 4 个候选物理阶次
HARMONICS = [1, 2]                                 # 每个候选用 1、2 次谐波
SHAFT_HARM = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]       # 轴频谐波（保护区）
N_NULL = 49
TAU = 0.05                                         # 阶次容差
FLOOR_HALF = 0.5                                   # 局部底邻域半宽（阶次）
EPS = 1e-8

TASKS = {"cross_cond": {"source": ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"], "target": "N15_M07_F10"}}
COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}
CLASS3_SRC = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI14": 1,
    "KA01": 2, "KA03": 2, "KA05": 2, "KA04": 2, "KA15": 2,
}
CLASS3_TGT = {
    "K004": 0, "K005": 0, "K006": 0,
    "KI05": 1, "KI07": 1, "KI08": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA06": 2, "KA07": 2, "KA08": 2, "KA09": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
TRAIN_IDX, VAL_IDX, TEST_IDX = list(range(16)), list(range(16, 20)), list(range(20))


def slices(sig, win, step):
    n = (len(sig) - win) // step + 1
    if n <= 0:
        return np.empty((0, win), dtype=np.float32)
    idx = np.arange(n)[:, None] * step + np.arange(win)[None, :]
    return sig[idx].astype(np.float32)


def band_spectra(sig, rpm):
    """返回 (频带数, ORDER_BINS) 的包络阶次谱"""
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    out = np.empty((len(SOS), ORDER_BINS), dtype=np.float32)
    for i, sos in enumerate(SOS):
        filt = signal.sosfiltfilt(sos, sig)
        env = np.abs(signal.hilbert(filt))
        env = env - env.mean()
        mag = np.abs(np.fft.rfft(env))
        f = np.fft.rfftfreq(len(env), d=1.0 / FS)
        out[i] = np.interp(grid, f / fr, mag, left=0.0, right=0.0)
    return out


def protect_mask(order_per_bin):
    """物理阶次保护区的 bin 集合"""
    prot = set()
    phys = list(SHAFT_HARM) + [c * h for c in CANDIDATES for h in HARMONICS]
    for p in phys:
        c = int(round(p / order_per_bin))
        r = int(np.ceil(TAU / order_per_bin))
        for j in range(c - r, c + r + 1):
            if 0 <= j < ORDER_BINS:
                prot.add(j)
    return prot


ORDER_PER_BIN = ORDER_MAX / ORDER_BINS
PROTECT = protect_mask(ORDER_PER_BIN)


def pf_score(specs, order):
    """一个阶次的（谐波加权 × 载波带 max）峰底比"""
    best = -1e9
    for s in specs:
        tot = 0.0
        ok = True
        for h in HARMONICS:
            c = int(round(order * h / ORDER_PER_BIN))
            r = max(1, int(round(TAU / ORDER_PER_BIN)))
            lo, hi = max(0, c - r), min(ORDER_BINS, c + r + 1)
            if hi <= lo:
                ok = False
                break
            P = float(s[lo:hi].max())
            # 局部底：邻域内、排除保护区
            half = max(r + 1, int(round(FLOOR_HALF / ORDER_PER_BIN)))
            idx = [j for j in range(max(0, c - half), min(ORDER_BINS, c + half + 1))
                   if j not in PROTECT and abs(j - c) > r]
            if not idx:
                ok = False
                break
            F = float(np.median(s[idx]))
            tot += (1.0 / h) * np.log((P + EPS) / (F + EPS))
        if ok and tot > best:
            best = tot
    return best


def make_nulls(seed=0):
    rng = np.random.RandomState(seed)
    nulls = []
    while len(nulls) < N_NULL:
        o = rng.uniform(0.6, ORDER_MAX - 1)
        if all(abs(o - p) > 0.3 for p in SHAFT_HARM) and \
           all(abs(o - c * h) > 0.3 for c in CANDIDATES for h in HARMONICS):
            nulls.append(o)
    return nulls


NULLS = make_nulls(0)


def features(sig, rpm):
    specs = band_spectra(sig, rpm)
    phys = np.array([pf_score(specs, o) for o in CANDIDATES], dtype=np.float32)
    nulls = np.array([pf_score(specs, o) for o in NULLS], dtype=np.float32)
    med = float(np.median(nulls))
    mad = float(np.median(np.abs(nulls - med))) + 1e-8
    z = (phys - med) / (1.4826 * mad)
    return np.concatenate([phys, z.astype(np.float32)])


def build(cond, cmap, idxs):
    xs, ys = [], []
    rpm = COND_SPEED[cond]
    for bearing, label in cmap.items():
        d = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(d):
            continue
        files = sorted([f for f in os.listdir(d)
                        if f.startswith(cond + "_" + bearing) and f.endswith(".mat")],
                       key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
        files = [files[i] for i in idxs if i < len(files)]
        for f in files:
            try:
                sig = load_vibration(os.path.join(d, f))
            except Exception:
                continue
            w = slices(sig, WIN, WIN)
            if len(w) == 0:
                continue
            feats = np.stack([features(x, rpm) for x in w], axis=0)
            xs.append(feats)
            ys.append(np.full(len(feats), label, dtype=np.int64))
    return np.concatenate(xs, 0).astype(np.float32), np.concatenate(ys, 0)


def build_multi(conds, cmap, idxs):
    X, Y = [], []
    for c in conds:
        x, y = build(c, cmap, idxs)
        X.append(x); Y.append(y)
    return np.concatenate(X, 0), np.concatenate(Y, 0)


class DS(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X); self.y = torch.from_numpy(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class MLP(nn.Module):
    def __init__(self, d, nc=3, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, nc))
    def forward(self, x): return self.net(x)


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, y in ld:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("完整版峰底比（保护区 + 谐波加权 + 载波带 max + 匹配零假设）")
    print("候选阶次:", [round(c, 4) for c in CANDIDATES], " 零假设数:", N_NULL,
          " 保护 bin 数:", len(PROTECT))

    task = TASKS["cross_cond"]
    Xs, ys = build_multi(task["source"], CLASS3_SRC, TRAIN_IDX)
    Xv, yv = build_multi(task["source"], CLASS3_SRC, VAL_IDX)
    Xt, yt = build_multi([task["target"]], CLASS3_TGT, TEST_IDX)
    print("  源训练 %s  源验证 %s  目标 %s" % (Xs.shape, Xv.shape, Xt.shape))

    mu = Xs.mean(0, keepdims=True); sd = Xs.std(0, keepdims=True) + 1e-8
    Xs = (Xs - mu) / sd; Xv = (Xv - mu) / sd; Xt = (Xt - mu) / sd

    tr = DataLoader(DS(Xs, ys), batch_size=256, shuffle=True)
    va = DataLoader(DS(Xv, yv), batch_size=256)
    te = DataLoader(DS(Xt, yt), batch_size=256)

    model = MLP(Xs.shape[1]).to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, bep, wp = 0.0, 0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_p2f_full.pt")
    for ep in range(1, a.epochs + 1):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            loss = ce(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        v = acc(model, va, dev)
        if v > best:
            best, bep = v, ep
            torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"\n最佳源验证={best:.4f}  目标域准确率={t:.4f}")

    model.eval(); ps, ts = [], []
    with torch.no_grad():
        for x, y in te:
            ps.append(model(x.to(dev)).argmax(1).cpu().numpy()); ts.append(y.numpy())
    yp = np.concatenate(ps); yg = np.concatenate(ts)
    print(classification_report(yg, yp, target_names=["健康", "内圈", "外圈"], digits=4))
    print(confusion_matrix(yg, yp))


if __name__ == "__main__":
    main()
