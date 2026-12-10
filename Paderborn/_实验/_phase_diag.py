# -*- coding: utf-8 -*-
"""
相位诊断实验：判断包络谱的相位在跨轴承条件下有没有信息
① 绝对相位 φ(hf0) 的集中度 R（R≈0 表示随机）
② 相对谐波相位 ψ_h = φ(h·f0) − h·φ(f0) 的集中度
③ 同轴承内 vs 跨轴承的相位差异
判据：均匀分布下，620 个样本的 R ≈ 1/sqrt(620) ≈ 0.04
"""
import os
import sys

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paderborn_loader import DATA_DIR, load_vibration

FS = 64000
WIN = 8192
COND = "N15_M07_F10"
FR = 25.0            # 1500 r/min 转频
BPFO, BPFI = 3.0498, 4.9502

BEARINGS = {
    "K001": 0, "K002": 0, "K003": 0, "K004": 0, "K005": 0, "K006": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA01": 2, "KA03": 2, "KA04": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2,
    "KA09": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
CNAME = {0: "健康", 1: "内圈", 2: "外圈"}


def single_bin_dft(x, f):
    n = np.arange(len(x))
    return np.sum(x * np.exp(-1j * 2 * np.pi * f * n / FS))


def bearing_phases(bearing):
    d = os.path.join(DATA_DIR, bearing)
    if not os.path.isdir(d):
        return None
    files = sorted([f for f in os.listdir(d)
                    if f.startswith(COND + "_" + bearing) and f.endswith(".mat")])
    phis = {"BPFO": [], "BPFI": []}
    psis = {"BPFO": {2: [], 3: []}, "BPFI": {2: [], 3: []}}
    for f in files:
        try:
            sig = load_vibration(os.path.join(d, f))
        except Exception:
            continue
        n = len(sig) // WIN
        for i in range(n):
            w = sig[i * WIN:(i + 1) * WIN]
            env = np.abs(signal.hilbert(w))
            env = env - env.mean()
            for tag, order in (("BPFO", BPFO), ("BPFI", BPFI)):
                f0 = order * FR
                c1 = single_bin_dft(env, f0)
                phis[tag].append(np.angle(c1))
                for h in (2, 3):
                    ch = single_bin_dft(env, h * f0)
                    psis[tag][h].append(np.angle(ch) - h * np.angle(c1))
    return phis, psis


def concentration(angles):
    """平均合成长度 R：0=均匀随机，1=完全一致"""
    a = np.asarray(angles)
    if len(a) == 0:
        return 0.0, 0.0
    R = float(np.abs(np.mean(np.exp(1j * a))))
    var = float(np.var(a))
    return R, var


def circ_mean(angles):
    a = np.asarray(angles)
    return float(np.angle(np.mean(np.exp(1j * a))))


def main():
    print(f"相位诊断 | 工况 {COND} | 转频 {FR} Hz | 窗长 {WIN}")
    print(f"BPFO = {BPFO*FR:.2f} Hz, BPFI = {BPFI*FR:.2f} Hz")
    print()

    all_R = {("phi", "BPFO"): [], ("phi", "BPFI"): [],
             ("psi2", "BPFO"): [], ("psi2", "BPFI"): [],
             ("psi3", "BPFO"): [], ("psi3", "BPFI"): []}
    per_bearing_mean = {"BPFO": {}, "BPFI": {}}

    for b, cls in BEARINGS.items():
        r = bearing_phases(b)
        if r is None:
            continue
        phis, psis = r
        for tag in ("BPFO", "BPFI"):
            Rw, varw = concentration(phis[tag])
            all_R[("phi", tag)].append((b, cls, Rw, varw))
            for h in (2, 3):
                Rw2, varw2 = concentration(psis[tag][h])
                all_R[(f"psi{h}", tag)].append((b, cls, Rw2, varw2))
            per_bearing_mean[tag][b] = (cls, circ_mean(phis[tag]))

    n_win = 620
    ref = 1.0 / np.sqrt(n_win)
    print(f"参考值：{n_win} 个窗口在均匀相位下 R ≈ {ref:.3f}")
    print()

    for tag in ("BPFO", "BPFI"):
        print(f"===== {tag} 阶次（{BPFO if tag=='BPFO' else BPFI:.4f} 阶）=====")
        print(f"{'量':<10}{'健康':>10}{'内圈':>10}{'外圈':>10}{'平均':>10}")
        for key, name in (("phi", "绝对 φ"), ("psi2", "相对 ψ2"), ("psi3", "相对 ψ3")):
            row = all_R[(key, tag)]
            vals = {0: [], 1: [], 2: []}
            for b, cls, R, _ in row:
                vals[cls].append(R)
            s = [f"{np.mean(vals[c]):.3f}" if vals[c] else "  -  " for c in (0, 1, 2)]
            allv = [R for _, _, R, _ in row]
            print(f"{name:<10}{s[0]:>10}{s[1]:>10}{s[2]:>10}{np.mean(allv):>10.3f}")
        print()

    # 跨轴承：各轴承的平均相位再算集中度
    print("===== 跨轴承：各轴承平均相位的一致程度 =====")
    for tag in ("BPFO", "BPFI"):
        means = per_bearing_mean[tag]
        for cls in (0, 1, 2):
            arr = [circ_mean([m]) for b, (c, m) in means.items() if c == cls]
            if len(arr) < 2:
                continue
            R, _ = concentration(arr)
            print(f"  {tag} {CNAME[cls]:<4}: {len(arr)} 套轴承，跨轴承 R = {R:.3f}")


if __name__ == "__main__":
    main()
