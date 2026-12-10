# -*- coding: utf-8 -*-
"""比较 6 套健康轴承的包络阶次谱形状，看是否分成两簇"""
import os
import sys

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
COND = "N15_M07_F10"
FR = 25.0
ORDER_MAX, BINS = 20.0, 256
GRID = np.linspace(0, ORDER_MAX, BINS)
BEARINGS = ["K001", "K002", "K003", "K004", "K005", "K006"]


def mean_spec(b):
    d = os.path.join(DATA_DIR, b)
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + b) and f.endswith(".mat")])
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


S = {b: mean_spec(b) for b in BEARINGS}
print("=== 平均包络阶次谱的余弦相似度 ===")
print("      " + "".join(f"{b:>9}" for b in BEARINGS))
for a in BEARINGS:
    row = "".join(f"{float(S[a] @ S[b]):>9.3f}" for b in BEARINGS)
    print(f"{a:<6}{row}")

print()
print("=== 各轴承在 BPFO(3.05)/BPFI(4.95) 处的相对幅值 ===")
for b in BEARINGS:
    s = S[b]
    i1 = np.argmin(np.abs(GRID - 3.0498))
    i2 = np.argmin(np.abs(GRID - 4.9502))
    print(f"  {b}: BPFO={s[i1]:.4f}  BPFI={s[i2]:.4f}  谱均值={s.mean():.4f}")
