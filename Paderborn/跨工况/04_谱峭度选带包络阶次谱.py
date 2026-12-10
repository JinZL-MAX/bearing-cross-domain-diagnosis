# -*- coding: utf-8 -*-
# ============================================================================
# 【跨工况】04 谱峭度自动选带 + 包络阶次谱（kurtogram）
# 用途：跨工况 5 类（健康/内圈人工/内圈真实/外圈人工/外圈真实），严格无泄漏
# 数据划分：源域 12 颗轴承，目标域 16 颗轴承，完全不重叠
# ============================================================================
# 相对 03（多频带拼接）改了什么：
#   1. 不再把多个频带的包络谱"拼接"，而是先用"谱峭度"自动选出冲击最强的频带
#   2. 8 个候选频带（带宽 2kHz，中心 2/4/6/8/10/12/14/16 kHz）
#   3. 每个窗口：8 个带通滤波 -> 各算峭度 -> 选峭度最大的那个带 -> 只对该带做包络 -> 阶次谱
#   4. 输入回到 256 维（与 02 的包络阶次谱一致，便于对比）
# 原理：轴承故障冲击会激发某个共振频带，该频带信号"最尖峰"（峭度最大）。
#       谱峭度选带 = 自动找到这个带，比固定频带更对症（经典 kurtogram 思路）。
# 结果：目标域 25.01%（坍缩，全部判成"外圈人工"）—— 失败，不如 02 的包络阶次谱 48.18%
# 失败原因：本文件用的是"时域峭度"（对带通滤波后的信号直接算峭度），
#           不是经典 kurtogram 的"STFT 域谱峭度"。结果 85% 的窗口都选到最高频带
#           (15-17kHz)，所有窗口特征几乎相同，模型从第 1 轮就坍缩(train 一直 0.25)。
#           经典 kurtogram 应在 STFT 谱上算峭度（Antoni 快速峭度图），本文件是简化版。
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
# 8 个候选频带：带宽 2kHz
BAND_CENTERS = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000]
BANDS = [(c - 1000, c + 1000) for c in BAND_CENTERS]
TRAIN_INDICES = list(range(16))
VAL_INDICES = list(range(16, 20))
TEST_INDICES = list(range(20))
BATCH_SIZE = 64
LR = 1e-3

# 预计算滤波器系数（避免每窗口重复设计）
SOS_LIST = [signal.butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos") for lo, hi in BANDS]


def slice_windows_fixed(sig, window, overlap):
    step = window - overlap
    n = (len(sig) - window) // step + 1
    if n <= 0:
        return np.empty((0, window), dtype=np.float32)
    idx = np.arange(n)[:, None] * step + np.arange(window)[None, :]
    return sig[idx].astype(np.float32)


def kurtosis(x):
    m = x.mean()
    s = x.std() + 1e-12
    return float(np.mean(((x - m) / s) ** 4))


def select_band_by_kurtosis(sig):
    """谱峭度选带：返回峭度最大的频带索引"""
    best_idx, best_k = 0, -1.0
    for i, sos in enumerate(SOS_LIST):
        filt = signal.sosfiltfilt(sos, sig)
        k = kurtosis(filt)
        if k > best_k:
            best_k, best_idx = k, i
    return best_idx, best_k


def kurtogram_envelope_order_spectrum(sig, speed_rpm):
    """先谱峭度选带，再只对该带做包络阶次谱"""
    idx, _ = select_band_by_kurtosis(sig)
    filt = signal.sosfiltfilt(SOS_LIST[idx], sig)
    env = np.abs(signal.hilbert(filt))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    spec = np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8), idx


def build_condition(cond, class_map, file_indices, band_counter):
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
            specs = []
            for w in wins:
                spec, idx = kurtogram_envelope_order_spectrum(w, speed)
                specs.append(spec)
                band_counter[idx] += 1
            specs = np.stack(specs, axis=0)
            all_x.append(specs)
            all_y.append(np.full(len(specs), label, dtype=np.int64))
    return np.concatenate(all_x, axis=0).astype(np.float32), np.concatenate(all_y, axis=0).astype(np.int64)


def build_multi(conditions, class_map, file_indices, band_counter):
    Xs, ys = [], []
    for cond in conditions:
        X, y = build_condition(cond, class_map, file_indices, band_counter)
        Xs.append(X)
        ys.append(y)
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


class SignalDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]


class OrderTransformer(nn.Module):
    def __init__(self, seq_len=256, num_classes=5, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, patch_size=8, dropout=0.3):
        super().__init__()
        self.patch_embed = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = seq_len // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.transpose(1, 2)
        x = x + self.pos_embed
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        feat = self.norm(x[:, 0])
        return self.head(feat)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            correct += (logits.argmax(1).cpu() == y).sum().item()
            total += x.size(0)
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("跨工况 5 类（严格无泄漏）谱峭度选带 + 包络阶次谱")
    print("候选频带:", BANDS)
    print("共享轴承:", sorted(set(SOURCE_CLASS_MAP) & set(TARGET_CLASS_MAP)))

    src_counter = np.zeros(len(BANDS), dtype=np.int64)
    tgt_counter = np.zeros(len(BANDS), dtype=np.int64)
    X_src, y_src = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES, src_counter)
    X_val, y_val = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES, src_counter)
    X_tgt, y_tgt = build_multi([TARGET_CONDITION], TARGET_CLASS_MAP, TEST_INDICES, tgt_counter)
    print("  源训练: %s  源验证: %s  目标: %s" % (X_src.shape, X_val.shape, X_tgt.shape))
    print("  源域选带分布:", {BANDS[i]: int(v) for i, v in enumerate(src_counter) if v > 0})
    print("  目标域选带分布:", {BANDS[i]: int(v) for i, v in enumerate(tgt_counter) if v > 0})

    src_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=BATCH_SIZE, shuffle=False)

    model = OrderTransformer(seq_len=ORDER_BINS, num_classes=len(CLASS_NAMES)).to(device)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val, best_ep = 0.0, 0
    wp = r"D:\智能运维\tf轴承故障诊断\Paderborn\best_cross_cond_kurtogram.pt"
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
            total += x.size(0)
        val = evaluate(model, val_loader, device)
        if val > best_val:
            best_val, best_ep = val, epoch
            torch.save(model.state_dict(), wp)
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
