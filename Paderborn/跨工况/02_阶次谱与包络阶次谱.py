# -*- coding: utf-8 -*-
# ============================================================================
# 【跨工况】02 阶次谱 / 包络阶次谱
# 用途：同 01，但输入从时域波形换成阶次域表示
# 用法：--mode order（普通阶次谱） / --mode env（包络阶次谱）
# 相对基线（01）改了什么：
#   1. 窗口从 2048 点改为 8192 点（阶次分辨率需要多转）
#   2. 输入从原始波形改为 256 点阶次谱（0~20 阶）
#      - order：FFT -> 频率轴/转频 -> 插值到阶次网格
#      - env：先 Hilbert 包络解调，再做阶次谱
#   3. 模型输入长度从 2048 变为 256（patch 8，仍 32 个 patch）
# 结果：普通阶次谱 27.08%（比基线差）；包络阶次谱 48.18%（比基线 +14，最优）
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨工况（5 类，严格无泄漏）：阶次谱 / 包络阶次谱 对比
- 源/目标轴承完全不重叠
- 源域：源轴承 × 3 工况（N09/N15_M01/N15_M07_F04）
- 目标域：目标轴承 × N15_M07_F10
- --mode order：普通阶次谱；--mode env：包络阶次谱
用法：
  python classify_paderborn_跨工况_阶次谱_干净.py --mode order
  python classify_paderborn_跨工况_阶次谱_干净.py --mode env
"""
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


def order_spectrum_from_sig(sig, speed_rpm, fs=FS, order_max=ORDER_MAX, order_bins=ORDER_BINS):
    N = len(sig)
    mag = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, order_max, order_bins)
    spec = np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8)


def envelope_order_spectrum_from_sig(sig, speed_rpm, fs=FS, order_max=ORDER_MAX, order_bins=ORDER_BINS):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), d=1.0 / fs)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, order_max, order_bins)
    spec = np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8)


def build_condition(cond, class_map, file_indices, mode):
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
            if mode == "env":
                specs = np.stack([envelope_order_spectrum_from_sig(w, speed) for w in wins], axis=0)
            else:
                specs = np.stack([order_spectrum_from_sig(w, speed) for w in wins], axis=0)
            all_x.append(specs)
            all_y.append(np.full(len(specs), label, dtype=np.int64))
    return np.concatenate(all_x, axis=0).astype(np.float32), np.concatenate(all_y, axis=0).astype(np.int64)


def build_multi(conditions, class_map, file_indices, mode):
    Xs, ys = [], []
    for cond in conditions:
        X, y = build_condition(cond, class_map, file_indices, mode)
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
    p.add_argument("--mode", type=str, default="order", choices=["order", "env"])
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("跨工况 5 类（严格无泄漏） mode=%s 源/目标轴承共享: %s"
          % (args.mode, sorted(set(SOURCE_CLASS_MAP) & set(TARGET_CLASS_MAP))))

    X_src, y_src = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES, args.mode)
    X_val, y_val = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES, args.mode)
    X_tgt, y_tgt = build_multi([TARGET_CONDITION], TARGET_CLASS_MAP, TEST_INDICES, args.mode)
    print("  源训练: %s  源验证: %s  目标: %s" % (X_src.shape, X_val.shape, X_tgt.shape))

    src_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=BATCH_SIZE, shuffle=False)

    model = OrderTransformer(seq_len=ORDER_BINS, num_classes=len(CLASS_NAMES)).to(device)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val, best_ep = 0.0, 0
    wp = r"D:\智能运维\tf轴承故障诊断\Paderborn\best_cross_cond_%s.pt" % args.mode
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
