# -*- coding: utf-8 -*-
import scipy.io as sio
import numpy as np

p = r"D:\智能运维\tf轴承故障诊断\Paderborn\Paderborn_DATASET\K001\N15_M07_F10_K001_1.mat"
m = sio.loadmat(p)
key = [k for k in m if not k.startswith("__")][0]
d = m[key][0, 0]


def getstr(x):
    """把 matlab 字符串/数组安全转成 python 字符串"""
    try:
        a = np.asarray(x).ravel()
        if a.size == 0:
            return "?"
        if a.dtype.kind in ("U", "S", "O"):
            return "".join(str(v) for v in a)
        return str(a[0])
    except Exception:
        return "?"


print("===== X 通道 =====")
for i in range(d["X"].shape[1]):
    ch = d["X"][0, i]
    data = ch["Data"]
    print("  X[%d]: name=%s, unit=%s, shape=%s" % (
        i, getstr(ch["Name"]), getstr(ch["Unit"]), getattr(data, "shape", None)))

print("===== Y 通道 =====")
for i in range(d["Y"].shape[1]):
    ch = d["Y"][0, i]
    data = ch["Data"]
    print("  Y[%d]: name=%s, unit=%s, shape=%s" % (
        i, getstr(ch["Name"]), getstr(ch["Unit"]), getattr(data, "shape", None)))

print("\n===== 各通道数值统计 =====")
for i in range(d["Y"].shape[1]):
    ch = d["Y"][0, i]
    data = np.asarray(ch["Data"]).ravel()
    print("  Y[%d] %s: len=%d, min=%.4f, max=%.4f" % (
        i, getstr(ch["Name"]), len(data), data.min(), data.max()))
