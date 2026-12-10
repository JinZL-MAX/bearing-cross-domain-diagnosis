# -*- coding: utf-8 -*-
"""把 LOBO 每折召回率与轴承的幅值统计关联，找"难折"的共性"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.stats import kurtosis, pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS, WIN = 64000, 8192
COND = "N15_M07_F10"

# 从 LOBO 日志抄录
LOBO = {
    "K001": (0, 1.0000), "K002": (0, 0.0289), "K003": (0, 1.0000),
    "K004": (0, 0.0403), "K005": (0, 0.1839), "K006": (0, 0.9984),
    "KI01": (1, 1.0000), "KI03": (1, 0.8647), "KI04": (1, 0.9984),
    "KI05": (1, 0.0839), "KI07": (1, 0.5113), "KI08": (1, 0.9309),
    "KI14": (1, 0.8363), "KI16": (1, 0.9855), "KI17": (1, 0.8742),
    "KI18": (1, 0.9984), "KI21": (1, 0.8855),
    "KA01": (2, 1.0000), "KA03": (2, 0.4193), "KA04": (2, 1.0000),
    "KA05": (2, 0.4936), "KA06": (2, 0.9887), "KA07": (2, 0.9984),
    "KA08": (2, 0.9855), "KA09": (2, 0.9952), "KA15": (2, 0.1371),
    "KA16": (2, 1.0000), "KA22": (2, 0.3006), "KA30": (2, 0.2371),
}
CNAME = {0: "健康", 1: "内圈", 2: "外圈"}

rows = []
for b, (cls, rec) in LOBO.items():
    d = os.path.join(DATA_DIR, b)
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + b) and f.endswith(".mat")])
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
    rows.append((b, cls, rec, np.mean(r), np.mean(k)))

rows.sort(key=lambda x: -x[2])
print(f"{'轴承':<7}{'类别':<6}{'LOBO召回':>10}{'RMS':>9}{'峭度':>8}")
print("-" * 42)
for b, c, rec, rms, kur in rows:
    flag = "  ← 易" if rec > 0.9 else ("  ← 难" if rec < 0.3 else "")
    print(f"{b:<7}{CNAME[c]:<6}{rec:>10.4f}{rms:>9.4f}{kur:>8.2f}{flag}")

rec = np.array([x[2] for x in rows])
rms = np.array([x[3] for x in rows])
kur = np.array([x[4] for x in rows])
print()
print(f"相关性 LOBO召回 vs RMS : r={pearsonr(rec, rms)[0]:.3f} (p={pearsonr(rec, rms)[1]:.4f})  rho={spearmanr(rec, rms)[0]:.3f}")
print(f"相关性 LOBO召回 vs 峭度: r={pearsonr(rec, kur)[0]:.3f} (p={pearsonr(rec, kur)[1]:.4f})  rho={spearmanr(rec, kur)[0]:.3f}")

easy = rec > 0.9
print()
print(f"易折(n={easy.sum()}) RMS={rms[easy].mean():.4f}  峭度={kur[easy].mean():.2f}")
print(f"难折(n={(rec<0.3).sum()}) RMS={rms[rec<0.3].mean():.4f}  峭度={kur[rec<0.3].mean():.2f}")
