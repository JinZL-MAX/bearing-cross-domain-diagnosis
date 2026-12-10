# -*- coding: utf-8 -*-
"""检查 K001-K006 在 4 个工况下的 RMS 与峭度，判断 K004/K005 偏低是否为轴承固有差异"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.stats import kurtosis

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
CONDS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"]
BEARINGS = ["K001", "K002", "K003", "K004", "K005", "K006"]

print("每格 = RMS / 峭度（20 次测量 × 31 窗的均值）")
print(f"{'轴承':<8}" + "".join(f"{c[:9]:>20}" for c in CONDS))
print("-" * 90)
for b in BEARINGS:
    d = os.path.join(DATA_DIR, b)
    cells = []
    for c in CONDS:
        files = sorted([f for f in os.listdir(d)
                        if f.startswith(c + "_" + b) and f.endswith(".mat")])
        r, k = [], []
        for f in files:
            try:
                sig = load_vibration(os.path.join(d, f))
            except Exception:
                continue
            for i in range(len(sig) // WIN):
                w = sig[i * WIN:(i + 1) * WIN]
                w = w - w.mean()
                r.append(float(np.sqrt(np.mean(w ** 2))))
                k.append(float(kurtosis(w)))
        cells.append(f"{np.mean(r):.3f}/{np.mean(k):.1f}" if r else "-")
    print(f"{b:<8}" + "".join(f"{c:>20}" for c in cells))
