# -*- coding: utf-8 -*-
"""
Paderborn 轴承数据集加载模块
- 数据路径: D:\\智能运维\\tf轴承故障诊断\\Paderborn_DATASET
- 每个轴承文件夹下有 4 种工况 x 20 次测量的 .mat 文件
- 振动信号在 Y 通道里名为 "vibration_1", 长度 256001 点 @ 64kHz (4秒)
"""
import os
import numpy as np
import scipy.io as sio

DATA_DIR = r"D:\智能运维\tf轴承故障诊断\Paderborn\Paderborn_DATASET"

# 4 种工况（= 4 个域）
CONDITIONS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"]

# 轴承 -> 类别（5 类：健康 / 内圈人工 / 内圈真实 / 外圈人工 / 外圈真实）
# 注意：KB23/KB24/KB27 是塑性变形，暂不纳入
CLASS_MAP = {
    # 健康 (0)
    "K001": 0, "K002": 0, "K003": 0, "K004": 0, "K005": 0, "K006": 0,
    # 内圈人工 (1)：电火花等人工损伤
    "KI01": 1, "KI03": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    # 内圈真实 (2)：疲劳点蚀
    "KI04": 2, "KI14": 2, "KI16": 2, "KI17": 2, "KI18": 2, "KI21": 2,
    # 外圈人工 (3)：电火花等人工损伤
    "KA01": 3, "KA03": 3, "KA05": 3, "KA06": 3, "KA07": 3, "KA08": 3, "KA09": 3,
    # 外圈真实 (4)：疲劳点蚀
    "KA04": 4, "KA15": 4, "KA16": 4, "KA22": 4, "KA30": 4,
}
CLASS_NAMES = ["健康", "内圈人工", "内圈真实", "外圈人工", "外圈真实"]


def _getstr(x):
    """matlab 字符串安全转 python str"""
    a = np.asarray(x).ravel()
    if a.size == 0:
        return ""
    return "".join(str(v) for v in a)


def load_vibration(mat_path):
    """从单个 .mat 里取出振动信号（1D, 256001 点）"""
    m = sio.loadmat(mat_path)
    key = [k for k in m if not k.startswith("__")][0]
    d = m[key][0, 0]
    for i in range(d["Y"].shape[1]):
        ch = d["Y"][0, i]
        name = _getstr(ch["Name"])
        if "vibration" in name.lower():
            return np.asarray(ch["Data"]).ravel().astype(np.float32)
    raise ValueError("没找到振动通道: " + mat_path)


def slice_windows(sig, window_size=2048, overlap=1024):
    """滑窗切分 -> (N, window_size)"""
    step = window_size - overlap
    n = (len(sig) - window_size) // step + 1
    if n <= 0:
        return np.empty((0, window_size), dtype=np.float32)
    idx = np.arange(n)[:, None] * step + np.arange(window_size)[None, :]
    return sig[idx].astype(np.float32)


def build_dataset(condition, class_map=None, window_size=2048, overlap=1024,
                  max_files_per_bearing=None, bearing_limit=None, file_indices=None):
    """
    按某个工况构建数据集
    condition: 工况名，如 "N15_M07_F10"
    class_map: 轴承->类别，默认 CLASS_MAP
    max_files_per_bearing: 每个轴承最多用几次测量（None=全部20次）
    bearing_limit: 最多用几个轴承（None=全部，调试用）
    file_indices: 指定用哪几次测量（0-based 索引，按测量号排序后），None=用
                  max_files_per_bearing 规则；用于划 train/val
    """
    if class_map is None:
        class_map = CLASS_MAP
    all_x, all_y = [], []
    bearings = list(class_map.keys())
    if bearing_limit is not None:
        bearings = bearings[:bearing_limit]
    for bearing in bearings:
        bdir = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(bdir):
            continue
        files = sorted(
            [f for f in os.listdir(bdir)
             if f.startswith(condition + "_" + bearing) and f.endswith(".mat")],
            key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0])
        )
        if file_indices is not None:
            files = [files[i] for i in file_indices if i < len(files)]
        elif max_files_per_bearing is not None:
            files = files[:max_files_per_bearing]
        for f in files:
            try:
                sig = load_vibration(os.path.join(bdir, f))
            except Exception as e:
                print("  跳过坏文件: %s (%s)" % (os.path.join(bdir, f), e))
                continue
            wins = slice_windows(sig, window_size, overlap)
            all_x.append(wins)
            all_y.append(np.full(len(wins), class_map[bearing], dtype=np.int64))
    X = np.concatenate(all_x, axis=0).astype(np.float32)
    y = np.concatenate(all_y, axis=0).astype(np.int64)
    return X, y


if __name__ == "__main__":
    # 自测1：读一个文件，看振动信号
    p = os.path.join(DATA_DIR, "K001", "N15_M07_F10_K001_1.mat")
    sig = load_vibration(p)
    print("单个文件振动信号: shape=%s, min=%.4f, max=%.4f" % (sig.shape, sig.min(), sig.max()))

    # 自测2：小规模构建（2个轴承 x 1次测量，看流程通不通）
    X, y = build_dataset("N15_M07_F10", window_size=2048, overlap=1024,
                         max_files_per_bearing=1, bearing_limit=2)
    print("小规模数据集: X.shape=%s, y.shape=%s" % (X.shape, y.shape))
    print("  各类样本数:", dict(zip(*np.unique(y, return_counts=True))))
