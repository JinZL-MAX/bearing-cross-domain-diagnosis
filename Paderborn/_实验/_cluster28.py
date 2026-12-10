# -*- coding: utf-8 -*-
"""全部 28 套轴承的平均包络阶次谱聚类，检验各类内部是否存在子结构"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
COND = "N15_M07_F10"
FR = 25.0
ORDER_MAX, BINS = 20.0, 256
GRID = np.linspace(0, ORDER_MAX, BINS)

ALL28 = {
    "K001": 0, "K002": 0, "K003": 0, "K004": 0, "K005": 0, "K006": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA01": 2, "KA03": 2, "KA04": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2,
    "KA09": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
CNAME = {0: "健康", 1: "内圈", 2: "外圈"}


def mean_spec(b, n_meas=6):
    d = os.path.join(DATA_DIR, b)
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + b) and f.endswith(".mat")])[:n_meas]
    acc = []
    for f in files:
        try:
            sig = load_vibration(os.path.join(d, f))
        except Exception:
            continue
        for k in range(len(sig) // WIN):
            w = sig[k * WIN:(k + 1) * WIN]
            env = np.abs(signal.hilbert(w))
            env = env - env.mean()
            mag = np.abs(np.fft.rfft(env))
            fa = np.fft.rfftfreq(len(env), d=1.0 / FS)
            acc.append(np.interp(GRID, fa / FR, mag, left=0, right=0))
    s = np.mean(acc, 0)
    return s / (np.linalg.norm(s) + 1e-12)


names = list(ALL28.keys())
S = {b: mean_spec(b) for b in names}
M = np.array([[S[a] @ S[b] for b in names] for a in names])
D = np.clip(1 - M, 0, None)
np.fill_diagonal(D, 0)

Z = linkage(squareform(D, checks=False), method="average")
for k in (2, 3, 4, 5, 6):
    lab = fcluster(Z, k, criterion="maxclust")
    print(f"\n=== 聚成 {k} 类 ===")
    for c in sorted(set(lab)):
        members = [f"{names[i]}({CNAME[ALL28[names[i]]]})" for i in range(len(names)) if lab[i] == c]
        print(f"  簇{c}: " + " ".join(members))
