# -*- coding: utf-8 -*-
import numpy as np
from paderborn_loader import build_dataset, CLASS_NAMES

# 三类各取一个代表，各用 2 次测量
small_map = {"K001": 0, "KI01": 1, "KA01": 2}
X, y = build_dataset("N15_M07_F10", class_map=small_map,
                     window_size=2048, overlap=1024,
                     max_files_per_bearing=2)
print("X.shape =", X.shape, ", y.shape =", y.shape)
uniq, cnt = np.unique(y, return_counts=True)
print("各类样本数:")
for u, c in zip(uniq, cnt):
    print("  %s: %d" % (CLASS_NAMES[int(u)], c))
print("X 的数值范围: min=%.4f, max=%.4f" % (X.min(), X.max()))
