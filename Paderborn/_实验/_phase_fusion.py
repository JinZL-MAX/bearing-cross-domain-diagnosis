# -*- coding: utf-8 -*-
"""
相位融合实验（不改动原有脚本，独立新增）
基线：包络阶次谱 + Transformer + 类别平衡采样 + 谱域增强（噪声+幅值）
新增：相对谐波相位特征（BPFO/BPFI × ψ2/ψ3 的 cos/sin，共 8 维）
      经小 MLP 映射后与 [CLS] 特征拼接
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

FS = 64000
WIN = 8192
ORDER_MAX, ORDER_BINS = 20.0, 256
BPFO, BPFI = 3.0498, 4.9502
CAND = [BPFO, BPFI]
HARM = [2, 3]
N_PHASE = 8

LR = 1e-3
N_PER_BEARING, N_BEARINGS, N_BATCHES = 16, 2, 180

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
    key = round(rpm, 3)
    if key not in _BASIS:
        fr = rpm / 60.0
        n = np.arange(WIN)
        b = {}
        for c in CAND:
            b[("c1", c)] = np.exp(-1j * 2 * np.pi * c * fr * n / FS)
            for h in HARM:
                b[(h, c)] = np.exp(-1j * 2 * np.pi * h * c * fr * n / FS)
        _BASIS[key] = b
    return _BASIS[key]


def env_of(w):
    env = np.abs(signal.hilbert(w))
    return env - env.mean()


def order_spec(env, rpm):
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    s = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    return s / (np.linalg.norm(s) + 1e-8)


def phase_vec(env, rpm):
    b = basis(rpm)
    out = []
    for c in CAND:
        phi1 = np.angle(np.sum(env * b[("c1", c)]))
        for h in HARM:
            psi = np.angle(np.sum(env * b[(h, c)])) - h * phi1
            out.extend([np.cos(psi), np.sin(psi)])
    return np.asarray(out, dtype=np.float32)


def build(conds, cmap, idxs, cache):
    key = hashlib.md5((str(sorted(conds)) + str(sorted(cmap.items())) + str(idxs)).encode()).hexdigest()[:12]
    path = os.path.join(cache, f"pf_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["S"], d["P"], d["y"], d["b"]
    S, P, Y, B = [], [], [], []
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
                n = len(sig) // WIN
                for i in range(n):
                    env = env_of(sig[i * WIN:(i + 1) * WIN])
                    S.append(order_spec(env, rpm))
                    P.append(phase_vec(env, rpm))
                    Y.append(label)
                    B.append(bid)
                    found = True
        if found:
            bid += 1
    os.makedirs(cache, exist_ok=True)
    S = np.stack(S, 0).astype(np.float32)
    P = np.stack(P, 0).astype(np.float32)
    y = np.array(Y, dtype=np.int64)
    b = np.array(B, dtype=np.int64)
    np.savez(path, S=S, P=P, y=y, b=b)
    return S, P, y, b


class DS(Dataset):
    def __init__(self, S, P, y, b):
        self.S = torch.from_numpy(S); self.P = torch.from_numpy(P)
        self.y = torch.from_numpy(y); self.b = torch.from_numpy(b)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.S[i].unsqueeze(0), self.P[i], self.y[i], self.b[i]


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
    def __init__(self, seq=256, patch=8, d=128, nphase=N_PHASE, nc=3):
        super().__init__()
        self.pe = nn.Conv1d(1, d, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, seq // patch, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=256,
                                           dropout=0.3, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(d)
        self.pmlp = nn.Sequential(nn.Linear(nphase, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Linear(d + 32, nc)

    def features(self, x):
        h = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([c, h], 1)
        h = self.enc(h)
        return self.norm(h[:, 0])

    def forward(self, x, p):
        f = self.features(x)
        g = self.pmlp(p)
        return self.head(torch.cat([f, g], 1))


def augment(x):
    B, _, L = x.shape
    dev = x.device
    out = x.clone()
    eps = torch.rand(B, 1, 1, device=dev) * 0.05
    out = out + torch.randn_like(out) * eps
    d = (torch.rand(B, 1, 1, device=dev) * 2 - 1) * 0.2
    out = out * (1 + d)
    return F.normalize(out, dim=2)


def acc(m, ld, dev):
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for x, p, y, _ in ld:
            ok += (m(x.to(dev), p.to(dev)).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(HERE, "_cache")

    print(f"[相位融合] seed={a.seed}")
    Ss, Ps, ys, bs = build(SRC_CONDS, SRC3, TRAIN_IDX, cache)
    Sv, Pv, yv, _ = build(SRC_CONDS, SRC3, VAL_IDX, cache)
    St, Pt, yt, _ = build([TGT_COND], TGT3, TEST_IDX, cache)
    print("  源训练 %s 相位 %s | 目标 %s" % (Ss.shape, Ps.shape, St.shape))

    mu = Ps[ys == ys].mean(0, keepdims=True)
    sd = Ps.std(0, keepdims=True) + 1e-8
    Ps = (Ps - mu) / sd; Pv = (Pv - mu) / sd; Pt = (Pt - mu) / sd

    tr = DataLoader(DS(Ss, Ps, ys, bs), batch_sampler=BalancedSampler(ys, bs))
    va = DataLoader(DS(Sv, Pv, yv, np.zeros(len(yv), dtype=np.int64)), batch_size=256)
    te = DataLoader(DS(St, Pt, yt, np.zeros(len(yt), dtype=np.int64)), batch_size=256)

    model = Net().to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    wp = os.path.join(HERE, f"best_pfuse_{a.seed}.pt")
    best = 0.0
    for ep in range(1, a.epochs + 1):
        model.train()
        for x, p, y, _ in tr:
            x, p, y = x.to(dev), p.to(dev), y.to(dev)
            x = augment(x)
            opt.zero_grad()
            loss = ce(model(x, p), y)
            loss.backward(); opt.step()
        v = acc(model, va, dev)
        if v > best:
            best = v
            torch.save(model.state_dict(), wp)
    model.load_state_dict(torch.load(wp, map_location=dev))
    t = acc(model, te, dev)
    print(f"  最佳源验证={best:.4f}  目标域准确率={t:.4f}")
    model.eval(); ps = []
    with torch.no_grad():
        for x, p, y, _ in te:
            ps.append(model(x.to(dev), p.to(dev)).argmax(1).cpu().numpy())
    yp = np.concatenate(ps)
    print(classification_report(yt, yp, target_names=CLASS_NAMES, digits=4))
    print(confusion_matrix(yt, yp))


if __name__ == "__main__":
    main()
