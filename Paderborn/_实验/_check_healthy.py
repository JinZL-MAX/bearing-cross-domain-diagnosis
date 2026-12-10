# -*- coding: utf-8 -*-
"""检查 6 套健康轴承的原始统计量，看 K002/K004 是否异常"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.stats import kurtosis

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
COND = "N15_M07_F10"
HEALTHY = ["K001", "K002", "K003", "K004", "K005", "K006"]
INNER = ["KI01", "KI05"]
OUTER = ["KA01", "KA06"]

print(f"{'轴承':<8}{'文件数':>7}{'RMS均值':>11}{'峭度均值':>11}{'包络峭度':>11}{'谱峰/中位':>11}")
print("-" * 60)
for b in HEALTHY + INNER + OUTER:
    d = os.path.join(DATA_DIR, b)
    if not os.path.isdir(d):
        continue
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + b) and f.endswith(".mat")])
    rmss, kurts, ekurts, p2f = [], [], [], []
    for f in files:
        try:
            sig = load_vibration(os.path.join(d, f))
        except Exception:
            continue
        n = len(sig) // WIN
        for k in range(n):
            w = sig[k * WIN:(k + 1) * WIN]
            w = w - w.mean()
            rmss.append(float(np.sqrt(np.mean(w ** 2))))
            kurts.append(float(kurtosis(w)))
            env = np.abs(signal.hilbert(w))
            env = env - env.mean()
            ekurts.append(float(kurtosis(env)))
            sp = np.abs(np.fft.rfft(env))
            f_axis = np.fft.rfftfreq(len(env), d=1.0 / FS)
            band = (f_axis > 5) & (f_axis < 2000)
            if band.sum() > 10:
                p2f.append(float(np.max(sp[band]) / (np.median(sp[band]) + 1e-12)))
    if not rmss:
        continue
    print(f"{b:<8}{len(files):>7}{np.mean(rmss):>11.4f}{np.mean(kurts):>11.3f}"
          f"{np.mean(ekurts):>11.2f}{np.mean(p2f):>11.2f}")
