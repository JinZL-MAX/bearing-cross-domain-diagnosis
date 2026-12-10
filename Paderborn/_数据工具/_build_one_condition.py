# -*- coding: utf-8 -*-
import time
import numpy as np
from paderborn_loader import build_dataset, CLASS_NAMES

t0 = time.time()
X, y = build_dataset("N15_M07_F10", window_size=2048, overlap=1024)
dt = time.time() - t0
print("构建耗时: %.1f 秒" % dt)
print("X.shape =", X.shape)
print("内存占用: %.2f GB" % (X.nbytes / 1e9))
uniq, cnt = np.unique(y, return_counts=True)
for u, c in zip(uniq, cnt):
    print("  %s: %d 个窗口" % (CLASS_NAMES[int(u)], c))
