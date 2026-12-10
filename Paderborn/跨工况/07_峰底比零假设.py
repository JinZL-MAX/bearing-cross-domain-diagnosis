# -*- coding: utf-8 -*-
# ============================================================================
# 【跨工况】07 峰底比 + 匹配零假设（正确版，按论文 §2.3-2.4）
# 用途：跨工况 5 类（健康/内圈人工/内圈真实/外圈人工/外圈真实），严格无泄漏
# 数据划分：源域 12 颗轴承，目标域 16 颗轴承，完全不重叠
# ============================================================================
# 相对 02（包络阶次谱，L2，48.18%）改了什么：
#   1. 不再把整条 256 点谱喂给 Transformer，而是提取"物理引导的少数特征"：
#      - 候选阶次：BPFO=3.0498, BPFI=4.9502 及其 2x/3x 谐波 + 轴频 1~6 阶（共 12 个）
#      - 对每个候选阶次 o：
#          P = max(spec[|v-o| <= tau])                    峰值
#          F = median(spec[邻域], 排除保护区)              局部底（保护区=候选阶次与轴谐波附近）
#          S = log((P+eps)/(F+eps))                        峰底比（log）
#      - 匹配零假设：49 个"非物理阶次"重算同样的 S，得到 null 分布
#          z = (S_phys - median(S_null)) / (1.4826*MAD(S_null)+eps)
#   2. 最终特征 = 12 个 log 峰底比 + 12 个 z 分数 = 24 维
#   3. 分类器从 Transformer 换成小 MLP
# 依据：论文指出"只抄峰底比不抄匹配零假设，假阳性会更差"——本脚本把两者都实现。
# 结果：
#   目标域 41.96%（对比：逐 bin 简化版 25.01%、L2 包络谱 48.91%）
#   1) 匹配零假设确实有效：25.01% -> 41.96%（验证了论文"零假设必须抄"的论断）
#   2) 但仍低于 02 的 L2 包络谱（48.91%）：
#      24 维物理特征的信息量 < 256 点完整包络谱，5 类任务里"人工/真实"的区分
#      需要更细的谱形，物理引导的少数特征抓不到。
# 结论：C 失败（未超过基线），但"零假设有效"这一点得到了验证。
# ============================================================================
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from paderborn_loader import DATA_DIR, load_vibration

CLASS_NAMES = ["健康", "内圈人工", "内圈真实", "外圈人工", "外圈真实"]
SOURCE_CLASS_MAP = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1,
    "KI04": 2, "KI14": 2,
    "KA01": 3, "KA03": 3, "KA05": 3,
    "KA04": 4, "KA15": 4,
}
TARGET_CLASS_MAP = {
    "K004": 0, "K005": 0, "K006": 0,
    "KI05": 1, "KI07": 1, "KI08": 1,
    "KI17": 2, "KI18": 2, "KI21": 2,
    "KA06": 3, "KA07": 3, "KA08": 3, "KA09": 3,
    "KA16": 4, "KA22": 4, "KA30": 4,
}
SOURCE_CONDITIONS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TARGET_CONDITION = "N15_M07_F10"
CONDITION_SPEED = {
    "N09_M07_F10": 900.0,
    "N15_M01_F10": 1500.0,
    "N15_M07_F04": 1500.0,
    "N15_M07_F10": 1500.0,
}
FS = 64000
WINDOW = 8192
OVERLAP = 0
ORDER_MAX = 20.0
ORDER_BINS = 256
# 6203 轴承几何特征阶次
BPFO, BPFI = 3.0498, 4.9502
CANDIDATES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
              BPFO, BPFI, 2 * BPFO, 2 * BPFI, 3 * BPFO, 3 * BPFI]
N_NULL = 49
TRAIN_INDICES = list(range(16))
VAL_INDICES = list(range(16, 20))
TEST_INDICES = list(range(20))
BATCH_SIZE = 64
LR = 1e-3


def slice_windows_fixed(sig, window, overlap):
    step = window - overlap
    n = (len(sig) - window) // step + 1
    if n <= 0:
        return np.empty((0, window), dtype=np.float32)
    idx = np.arange(n)[:, None] * step + np.arange(window)[None, :]
    return sig[idx].astype(np.float32)


def envelope_order_spectrum_raw(sig, speed_rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    return np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)


def pf_ratio(spec, order, tau_bins, floor_half, order_per_bin):
    """单个阶次的峰/局部底比（log）"""
    n = len(spec)
    c = int(round(order / order_per_bin))
    c = min(max(c, 0), n - 1)
    lo = max(0, c - tau_bins)
    hi = min(n, c + tau_bins + 1)
    P = float(spec[lo:hi].max())
    idx = [j for j in range(max(0, c - floor_half), min(n, c + floor_half + 1))
           if abs(j - c) > tau_bins]
    if not idx:
        return 0.0
    F = float(np.median(spec[idx]))
    return float(np.log((P + 1e-8) / (F + 1e-8)))


def make_null_orders(seed=0):
    """生成 49 个非物理阶次（避开候选阶次和轴谐波附近）"""
    rng = np.random.RandomState(seed)
    protect = []
    for o in CANDIDATES:
        protect.append(o)
    null = []
    while len(null) < N_NULL:
        o = rng.uniform(0.5, ORDER_MAX)
        if all(abs(o - p) > 0.25 for p in protect):
            null.append(o)
    return np.array(null, dtype=np.float32)


NULL_ORDERS = make_null_orders(0)


def pf_features(spec, speed_rpm):
    """返回 24 维特征：12 个 log 峰底比 + 12 个 z 分数"""
    R = speed_rpm / 60.0 * (WINDOW / FS)      # 窗内转数
    res = 1.0 / max(R, 0.1)                    # 天然阶次分辨率
    order_per_bin = ORDER_MAX / ORDER_BINS
    tau_bins = max(1, int(round(res / order_per_bin)))   # 峰搜索容差（按分辨率）
    floor_half = max(4, 3 * tau_bins)                    # 局部底窗口半宽

    s_phys = np.array([pf_ratio(spec, o, tau_bins, floor_half, order_per_bin) for o in CANDIDATES],
                      dtype=np.float32)
    s_null = np.array([pf_ratio(spec, o, tau_bins, floor_half, order_per_bin) for o in NULL_ORDERS],
                      dtype=np.float32)
    med = float(np.median(s_null))
    mad = float(np.median(np.abs(s_null - med))) + 1e-8
    z = (s_phys - med) / (1.4826 * mad)
    return np.concatenate([s_phys, z.astype(np.float32)], axis=0).astype(np.float32)


def build_condition(cond, class_map, file_indices):
    all_x, all_y = [], []
    speed = CONDITION_SPEED[cond]
    for bearing, label in class_map.items():
        bdir = os.path.join(DATA_DIR, bearing)
        if not os.path.isdir(bdir):
            continue
        files = sorted(
            [f for f in os.listdir(bdir)
             if f.startswith(cond + "_" + bearing) and f.endswith(".mat")],
            key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0])
        )
        if file_indices is not None:
            files = [files[i] for i in file_indices if i < len(files)]
        for f in files:
            try:
                sig = load_vibration(os.path.join(bdir, f))
            except Exception:
                continue
            wins = slice_windows_fixed(sig, WINDOW, OVERLAP)
            if len(wins) == 0:
                continue
            feats = []
            for w in wins:
                raw = envelope_order_spectrum_raw(w, speed)
                feats.append(pf_features(raw, speed))
            feats = np.stack(feats, axis=0)
            all_x.append(feats)
            all_y.append(np.full(len(feats), label, dtype=np.int64))
    return np.concatenate(all_x, axis=0).astype(np.float32), np.concatenate(all_y, axis=0).astype(np.int64)


def build_multi(conditions, class_map, file_indices):
    Xs, ys = [], []
    for cond in conditions:
        X, y = build_condition(cond, class_map, file_indices)
        Xs.append(X)
        ys.append(y)
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


class FeatDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLP(nn.Module):
    def __init__(self, in_dim=24, num_classes=5, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            correct += (logits.argmax(1).cpu() == y).sum().item()
            total += y.size(0)
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("跨工况 5 类（严格无泄漏）峰底比 + 匹配零假设")
    print("候选阶次:", [round(c, 4) for c in CANDIDATES])

    X_src, y_src = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES)
    X_val, y_val = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES)
    X_tgt, y_tgt = build_multi([TARGET_CONDITION], TARGET_CLASS_MAP, TEST_INDICES)
    print("  源训练: %s  源验证: %s  目标: %s" % (X_src.shape, X_val.shape, X_tgt.shape))

    # 特征标准化（用源域训练集统计，不碰目标域）
    mu = X_src.mean(axis=0, keepdims=True)
    sd = X_src.std(axis=0, keepdims=True) + 1e-8
    X_src = (X_src - mu) / sd
    X_val = (X_val - mu) / sd
    X_tgt = (X_tgt - mu) / sd

    src_loader = DataLoader(FeatDataset(X_src, y_src), batch_size=256, shuffle=True)
    val_loader = DataLoader(FeatDataset(X_val, y_val), batch_size=256, shuffle=False)
    tgt_loader = DataLoader(FeatDataset(X_tgt, y_tgt), batch_size=256, shuffle=False)

    model = MLP(in_dim=X_src.shape[1], num_classes=len(CLASS_NAMES)).to(device)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val, best_ep = 0.0, 0
    wp = r"D:\智能运维\tf轴承故障诊断\Paderborn\best_cross_cond_pfnull.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = correct = 0
        for x, y in src_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = ce(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        val = evaluate(model, val_loader, device)
        if val > best_val:
            best_val, best_ep = val, epoch
            torch.save(model.state_dict(), wp)
        if epoch % 10 == 0 or epoch <= 3:
            print("Epoch %2d  train=%.4f  val=%.4f%s" % (epoch, correct / total, val,
                  "  *best*" if epoch == best_ep else ""))

    model.load_state_dict(torch.load(wp, map_location=device))
    tgt = evaluate(model, tgt_loader, device)
    print("\n最佳 val=%.4f (epoch %d)" % (best_val, best_ep))
    print("目标域(未见轴承+未见工况)准确率 = %.4f" % tgt)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in tgt_loader:
            x = x.to(device)
            logits = model(x)
            preds.append(logits.argmax(1).cpu().numpy())
            trues.append(y.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    print("\n分类报告:")
    print(classification_report(yt, yp, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(yt, yp))


if __name__ == "__main__":
    main()
