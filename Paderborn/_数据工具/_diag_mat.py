# -*- coding: utf-8 -*-
"""诊断 N15_M01_F10 工况下哪些 .mat 文件读不了，以及文件头格式"""
import os
import scipy.io as sio

base = r"D:\智能运维\tf轴承故障诊断\Paderborn\Paderborn_DATASET"
cond = "N15_M01_F10"

bad = []
good = 0
for bearing in sorted(os.listdir(base)):
    bdir = os.path.join(base, bearing)
    if not os.path.isdir(bdir):
        continue
    files = [f for f in os.listdir(bdir) if f.startswith(cond) and f.endswith(".mat")]
    for f in files:
        p = os.path.join(bdir, f)
        try:
            sio.loadmat(p)
            good += 1
        except Exception as e:
            # 读文件头判断格式
            with open(p, "rb") as fh:
                head = fh.read(116)
            is_v73 = b"MATLAB 7.3" in head or head[:8] == b"\x89HDF\r\n\x1a\n"
            bad.append((bearing, f, type(e).__name__, str(e)[:60], is_v73))
            print("BAD: %s/%s | %s | %s | v7.3=%s" % (bearing, f, type(e).__name__, str(e)[:60], is_v73))

print("\n总数 good=%d, bad=%d" % (good, len(bad)))
