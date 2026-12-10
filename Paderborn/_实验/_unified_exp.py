# -*- coding: utf-8 -*-
"""
Paderborn 统一实验脚本：任务 × 划分 × 输入 自由组合

--task  cross_cond（跨工况：3工况 -> N15_M07_F10）
        cross_speed（跨转速：1500 -> 900）
--split A（同轴承） / B（不同轴承）
--classes 5 / 3
--input time2048 / time8192 / env

输出：目标域准确率 + 分类报告 + 混淆矩阵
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
TRAIN_IDX = list(range(16))
VAL_IDX = list(range(16, 20))
TEST_IDX = list(range(20))
BATCH = 64
LR = 1e-3

COND_SPEED = {"N09_M07_F10": 900.0, "N15_M01_F10": 1500.0,
              "N15_M07_F04": 1500.0, "N15_M07_F10": 1500.0}

TASKS = {
    "cross_cond": {"source": ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"],
                   "target": "N15_M07_F10"},
    "cross_speed": {"source": ["N15_M01_F10", "N15_M07_F04", "N15_M07_F10"],
                    "target": "N09_M07_F10"},
}

# 5 分类：0健康 1内圈人工 2内圈真实 3外圈人工 4外圈真实
CLASS5_ALL = {
    "K001": 0, "K002": 0, "K003": 0, "K004": 0, "K005": 0, "K006": 0,
    "KI01": 1, "KI03": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KI04": 2, "KI14": 2, "KI16": 2, "KI17": 2, "KI18": 2, "KI21": 2,
    "KA01": 3, "KA03": 3, "KA05": 3, "KA06": 3, "KA07": 3, "KA08": 3, "KA09": 3,
    "KA04": 4, "KA15": 4, "KA16": 4, "KA22": 4, "KA30": 4,
}
SPLIT_B_SRC5 = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1, "KI04": 2, "KI14": 2,
    "KA01": 3, "KA03": 3, "KA05": 3, "KA04": 4, "KA15": 4,
}
SPLIT_B_TGT5 = {
    "K004": 0, "K005": 0, "K006": 0,
    "KI05": 1, "KI07": 1, "KI08": 1, "KI17": 2, "KI18": 2, "KI21": 2,
    "KA06": 3, "KA07": 3, "KA08": 3, "KA09": 3, "KA16": 4, "KA22": 4, "KA30": 4,
}

CLASS5_NAMES = ["健康", "内圈人工", "内圈真实", "外圈人工", "外圈真实"]
CLASS3_NAMES = ["健康", "内圈", "外圈"]


def merge3(m):
    """5 分类映射 -> 3 分类"""
    out = {}
    for k, v in m.items():
        out[k] = 0 if v == 0 else (1 if v in (1, 2) else 2)
    return out


def slices(sig, win, step):
    n = (len(sig) - win) // step + 1
    if n <= 0:
        return np.empty((0, win), dtype=np.float32)
    idx = np.arange(n)[:, None] * step + np.arange(win)[None, :]
    return sig[idx].astype(np.float32)


def env_order(sig, rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(rpm / 60.0, 1e-6)
    grid = np.linspace(0.0, 20.0, 256)
    spec = np.interp(grid, f / fr, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8)


def build(cond, cmap, idxs, mode):
    xs, ys = [], []
    rpm = COND_SPEED[cond]
    for bearing, label in cmap.items():
        d = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(d):
            continue
        files = sorted([f for f in os.listdir(d)
                        if f.startswith(cond + "_" + bearing) and f.endswith(".mat")],
                       key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
        if idxs is not None:
            files = [files[i] for i in idxs if i < len(files)]
        for f in files:
            try:
                sig = load_vibration(os.path.join(d, f))
            except Exception:
                continue
            if mode == "env":
                w = slices(sig, 8192, 8192)
                arr = np.stack([env_order(x, rpm) for x in w], axis=0) if len(w) else None
            elif mode == "time8192":
                arr = slices(sig, 8192, 8192)
            else:
                arr = slices(sig, 2048, 1024)
            if arr is None or len(arr) == 0:
                continue
            xs.append(arr)
            ys.append(np.full(len(arr), label, dtype=np.int64))
    return np.concatenate(xs, 0).astype(np.float32), np.concatenate(ys, 0)


def build_multi(conds, cmap, idxs, mode):
    X, Y = [], []
    for c in conds:
        x, y = build(c, cmap, idxs, mode)
        X.append(x); Y.append(y)
    return np.concatenate(X, 0), np.concatenate(Y, 0)


class DS(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X); self.y = torch.from_numpy(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i].unsqueeze(0), self.y[i]


class Net(nn.Module):
    def __init__(self, seq, patch, nc):
        super().__init__()
        self.pe = nn.Conv1d(1, 128, patch, patch)
        npatch = seq // patch
        self.pos = nn.Parameter(torch.zeros(1, npatch, 128))
        self.cls = nn.Parameter(torch.zeros(1, 1, 128))
        layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                           dropout=0.3, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, nc)
    def forward(self, x):
        x = self.pe(x).transpose(1, 2) + self.pos
        c = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([c, x], 1)
        x = self.enc(x)
        return self.head(self.norm(x[:, 0]))


def acc(model, loader, dev):
    model.eval(); ok = tot = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dev)
            ok += (model(x).argmax(1).cpu() == y).sum().item(); tot += y.size(0)
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="cross_cond", choices=list(TASKS))
    ap.add_argument("--split", default="B", choices=["A", "B", "C"])
    ap.add_argument("--classes", type=int, default=3, choices=[3, 5])
    ap.add_argument("--input", default="env", choices=["time2048", "time8192", "env"])
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.split == "C":
        # 划分 C：同工况、不同轴承（隔离"轴承个体差异"）
        task = {"source": ["N15_M07_F10"], "target": "N15_M07_F10"}
    else:
        task = TASKS[a.task]

    if a.split == "A":
        src_map = CLASS5_ALL; tgt_map = CLASS5_ALL
    else:
        src_map = SPLIT_B_SRC5; tgt_map = SPLIT_B_TGT5
    if a.classes == 3:
        src_map = merge3(src_map); tgt_map = merge3(tgt_map)
        names = CLASS3_NAMES
    else:
        names = CLASS5_NAMES

    print(f"task={a.task} split={a.split} classes={a.classes} input={a.input}")
    Xs, ys = build_multi(task["source"], src_map, TRAIN_IDX, a.input)
    Xv, yv = build_multi(task["source"], src_map, VAL_IDX, a.input)
    Xt, yt = build_multi([task["target"]], tgt_map, TEST_IDX, a.input)
    print("  源训练 %s  源验证 %s  目标 %s" % (Xs.shape, Xv.shape, Xt.shape))

    seq = 2048 if a.input == "time2048" else (256 if a.input == "env" else 8192)
    patch = 64 if a.input == "time2048" else (8 if a.input == "env" else 256)
    nc = len(names)

    tr = DataLoader(DS(Xs, ys), batch_size=BATCH, shuffle=True)
    va = DataLoader(DS(Xv, yv), batch_size=BATCH)
    te = DataLoader(DS(Xt, yt), batch_size=BATCH)

    model = Net(seq, patch, nc).to(dev)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    best, bep, wp = 0.0, 0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         f"best_{a.task}_{a.split}_{a.classes}_{a.input}.pt")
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
    print(classification_report(yg, yp, target_names=names, digits=4))
    print(confusion_matrix(yg, yp))


if __name__ == "__main__":
    main()
