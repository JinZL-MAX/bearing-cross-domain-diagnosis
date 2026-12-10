# -*- coding: utf-8 -*-
# ============================================================================
# 【跨转速】01 三种表示对比（时域 / 阶次谱 / 包络阶次谱）
# 用途：跨转速 3 类（健康/内圈/外圈），1500rpm -> 900rpm
# 数据划分：严格无泄漏，源域 14 颗轴承，目标域 15 颗轴承，完全不重叠
# 源域工况：N15_M01_F10 + N15_M07_F04 + N15_M07_F10（均 1500rpm）
# 目标域工况：N09_M07_F10（900rpm）
# 用法：--mode time / order / env
# 结果：时域 64.42%（最优）；包络阶次谱 54.68%；普通阶次谱 43.80%
# 结论：跨转速任务上，时域波形反而最好；阶次谱在严格划分下并不占优
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨转速（1500rpm -> 900rpm）严格无泄漏版：三种表示对比
- 源/目标轴承完全不重叠
- 源域：源轴承 × 3 个 1500rpm 工况
- 目标域：目标轴承 × 900rpm（N09_M07_F10）
- 3 类：健康 / 内圈 / 外圈
- --mode time/order/env：时域波形 / 普通阶次谱 / 包络阶次谱
用法：
  python classify_paderborn_跨转速_干净.py --mode time
  python classify_paderborn_跨转速_干净.py --mode order
  python classify_paderborn_跨转速_干净.py --mode env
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

CLASS_NAMES = ["健康", "内圈", "外圈"]
SOURCE_CLASS_MAP = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1, "KI04": 1, "KI05": 1, "KI07": 1,
    "KA01": 2, "KA03": 2, "KA04": 2, "KA05": 2, "KA06": 2, "KA07": 2,
}
TARGET_CLASS_MAP = {
    "K004": 0, "K005": 0, "K006": 0,
    "KI08": 1, "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA08": 2, "KA09": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}
SOURCE_CONDITIONS = ["N15_M01_F10", "N15_M07_F04", "N15_M07_F10"]  # 1500 rpm
TARGET_CONDITION = "N09_M07_F10"                                    # 900 rpm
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


def order_spectrum_from_sig(sig, speed_rpm):
    N = len(sig)
    mag = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(N, d=1.0 / FS)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
    spec = np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)
    return spec / (np.linalg.norm(spec) + 1e-8)


def envelope_order_spectrum_from_sig(sig, speed_rpm):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), d=1.0 / FS)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, ORDER_MAX, ORDER_BINS)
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
            if mode == "time":
                arr = wins
            elif mode == "order":
                arr = np.stack([order_spectrum_from_sig(w, speed) for w in wins], axis=0)
            else:
                arr = np.stack([envelope_order_spectrum_from_sig(w, speed) for w in wins], axis=0)
            all_x.append(arr)
            all_y.append(np.full(len(arr), label, dtype=np.int64))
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


class FlexTransformer(nn.Module):
    def __init__(self, seq_len, patch_size, num_classes=3, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, dropout=0.3):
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
    p.add_argument("--mode", type=str, default="env", choices=["time", "order", "env"])
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("跨转速 干净版 mode=%s 共享轴承: %s"
          % (args.mode, sorted(set(SOURCE_CLASS_MAP) & set(TARGET_CLASS_MAP))))

    X_src, y_src = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES, args.mode)
    X_val, y_val = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES, args.mode)
    X_tgt, y_tgt = build_multi([TARGET_CONDITION], TARGET_CLASS_MAP, TEST_INDICES, args.mode)
    print("  源训练: %s  源验证: %s  目标: %s" % (X_src.shape, X_val.shape, X_tgt.shape))

    src_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=BATCH_SIZE, shuffle=False)

    if args.mode == "time":
        model = FlexTransformer(seq_len=WINDOW, patch_size=256, num_classes=len(CLASS_NAMES)).to(device)
    else:
        model = FlexTransformer(seq_len=ORDER_BINS, patch_size=8, num_classes=len(CLASS_NAMES)).to(device)

    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val, best_ep = 0.0, 0
    wp = r"D:\智能运维\tf轴承故障诊断\Paderborn\best_speed_clean_%s.pt" % args.mode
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
    print("目标域(未见轴承+900rpm)准确率 = %.4f" % tgt)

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
