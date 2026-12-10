# -*- coding: utf-8 -*-
"""
补算：相对谐波相位 ψ 的跨轴承一致性
对每套轴承先算 ψ 的圆均值，再看这些均值在轴承之间的一致程度
"""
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
BPFO, BPFI = 3.0498, 4.9502
CAND = {"BPFO": BPFO, "BPFI": BPFI}
HARM = [2, 3]

BEARINGS = {
    "K001": 0, "K002": 0, "K003": 0, "K004": 0, "K005": 0, "K006": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA01": 2, "KA03": 2, "KA04": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2,
    "KA09": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
CNAME = {0: "健康", 1: "内圈", 2: "外圈"}
n = np.arange(WIN)
BASIS = {}
for tag, o in CAND.items():
    f0 = o * FR
    BASIS[(tag, 1)] = np.exp(-1j * 2 * np.pi * f0 * n / FS)
    for h in HARM:
        BASIS[(tag, h)] = np.exp(-1j * 2 * np.pi * h * f0 * n / FS)


def psi_of_bearing(b):
    d = os.path.join(DATA_DIR, b)
    if not os.path.isdir(d):
        return None
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + b) and f.endswith(".mat")])
    out = {tag: {h: [] for h in HARM} for tag in CAND}
    for f in files:
        try:
            sig = load_vibration(os.path.join(d, f))
        except Exception:
            continue
        for i in range(len(sig) // WIN):
            env = np.abs(signal.hilbert(sig[i * WIN:(i + 1) * WIN]))
            env = env - env.mean()
            for tag in CAND:
                phi1 = np.angle(np.sum(env * BASIS[(tag, 1)]))
                for h in HARM:
                    out[tag][h].append(np.angle(np.sum(env * BASIS[(tag, h)])) - h * phi1)
    return out


def R(angles):
    a = np.asarray(angles)
    if len(a) < 2:
        return 0.0
    return float(np.abs(np.mean(np.exp(1j * a))))


def circ_mean(angles):
    return float(np.angle(np.mean(np.exp(1j * np.asarray(angles)))))


def main():
    means = {tag: {h: {} for h in HARM} for tag in CAND}
    for b, cls in BEARINGS.items():
        r = psi_of_bearing(b)
        if r is None:
            continue
        for tag in CAND:
            for h in HARM:
                means[tag][h][b] = (cls, circ_mean(r[tag][h]))

    print("=== ψ 的跨轴承一致性（每套轴承先取圆均值，再算轴承间 R）===")
    print(f"{'':<14}{'健康':>12}{'内圈':>12}{'外圈':>12}")
    for tag in CAND:
        for h in HARM:
            row = []
            for cls in (0, 1, 2):
                arr = [m for b, (c, m) in means[tag][h].items() if c == cls]
                row.append(f"{R(arr):.3f} (n={len(arr)})" if len(arr) > 1 else "  -  ")
            print(f"{tag+' ψ'+str(h):<14}{row[0]:>12}{row[1]:>12}{row[2]:>12}")


if __name__ == "__main__":
    main()
