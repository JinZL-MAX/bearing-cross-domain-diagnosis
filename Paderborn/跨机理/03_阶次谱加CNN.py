# -*- coding: utf-8 -*-
# ============================================================================
# 【跨机理】03 阶次谱 + CNN-Transformer
# 用途：在 02 的阶次谱基础上，给网络加"局部 CNN 前端 + SE 通道注意力"
# 相对 02（普通阶次谱）改了什么：
#   1. patch_embed 前加 2 层 Conv1d(3x3) + BN + ReLU（补局部/频带归纳偏置）
#   2. 加 SE 通道注意力（自动加权重要频带）
#   3. 其余不变
# 结果：目标域 51.03%（比 02 的 50.58% 仅 +0.45，网络模块收益微弱）
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨损伤机理：阶次谱 + CNN-Transformer 混合模型
- 预处理同前：8192 点窗口 -> 阶次谱（0~20 阶，256 点）
- 网络升级：
    ① 局部 CNN 前端（2 层 Conv1d + BN + ReLU）→ 补局部/频带特征
    ② SE 通道注意力 → 自动加权重要频带
    ③ patch_embed + Transformer → 全局建模
- 3 类：健康 / 内圈 / 外圈
- 与 baseline（纯 Transformer 阶次谱，50.58%）对比
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from paderborn_loader import DATA_DIR, CONDITIONS, load_vibration

CLASS_NAMES = ["健康", "内圈", "外圈"]
SOURCE_CLASS_MAP = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KA01": 2, "KA03": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2, "KA09": 2,
}
TARGET_CLASS_MAP = {
    "K004": 0, "K005": 0, "K006": 0,
    "KI04": 1, "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA04": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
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


def order_spectrum(sig, speed_rpm, fs=FS, order_max=ORDER_MAX, order_bins=ORDER_BINS):
    N = len(sig)
    mag = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, order_max, order_bins)
    spec = np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)
    spec = spec / (np.linalg.norm(spec) + 1e-8)
    return spec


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
            specs = np.stack([order_spectrum(w, speed) for w in wins], axis=0)
            all_x.append(specs)
            all_y.append(np.full(len(specs), label, dtype=np.int64))
    return np.concatenate(all_x, axis=0).astype(np.float32), np.concatenate(all_y, axis=0).astype(np.int64)


def build_multi(conditions, class_map, file_indices):
    Xs, ys = [], []
    for cond in conditions:
        X, y = build_condition(cond, class_map, file_indices)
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


class SEBlock(nn.Module):
    """通道注意力：自动学哪些频带重要"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        # x: (B, C, L)
        s = x.mean(dim=2)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(2)


class CNNTransformer(nn.Module):
    def __init__(self, seq_len=256, num_classes=3, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, patch_size=8, dropout=0.3):
        super().__init__()
        # ① 局部 CNN 前端（补局部/频带归纳偏置）
        self.local_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
        )
        # ② SE 通道注意力
        self.se = SEBlock(32)
        # ③ patch 嵌入 + Transformer
        self.patch_embed = nn.Conv1d(32, d_model, kernel_size=patch_size, stride=patch_size)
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
        x = self.local_conv(x)        # (B, 32, 256)
        x = self.se(x)                # (B, 32, 256)
        x = self.patch_embed(x)       # (B, d_model, 32)
        x = x.transpose(1, 2)         # (B, 32, d_model)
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
    print("阶次谱 + CNN-Transformer（跨机理）")

    X_src, y_src = build_multi(CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES)
    X_val, y_val = build_multi(CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES)
    X_tgt, y_tgt = build_multi(CONDITIONS, TARGET_CLASS_MAP, TEST_INDICES)
    print("  源训练: X%s  源验证: X%s  目标: X%s"
          % (X_src.shape, X_val.shape, X_tgt.shape))

    src_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=BATCH_SIZE, shuffle=False)

    model = CNNTransformer(seq_len=ORDER_BINS, num_classes=len(CLASS_NAMES)).to(device)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val, best_ep = 0.0, 0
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
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\Paderborn\best_order_cnn.pt")
        print("Epoch %2d  train=%.4f  val=%.4f%s" % (epoch, correct / total, val,
              "  *best*" if epoch == best_ep else ""))

    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\Paderborn\best_order_cnn.pt", map_location=device))
    tgt = evaluate(model, tgt_loader, device)
    print("\n最佳 val=%.4f (epoch %d)" % (best_val, best_ep))
    print("目标域(真实损伤)准确率 = %.4f" % tgt)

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
