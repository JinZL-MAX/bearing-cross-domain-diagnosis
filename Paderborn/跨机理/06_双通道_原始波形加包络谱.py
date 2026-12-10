# -*- coding: utf-8 -*-
# ============================================================================
# 【跨机理】06 双通道（原始波形 + 包络阶次谱）
# 用途：一支看原始波形（补健康类），一支看包络阶次谱（抓故障类）
# 相对 05（包络阶次谱）改了什么：
#   1. 增加一个"原始波形"分支（8192 点，patch 256，32 patch）
#   2. 两个分支各一个 Transformer，特征拼接后分类
# 结果：目标域 36.44%（比 05 的 66.33% 低 30 点）
# 原因：原始波形分支过拟合源域（源验证 97.13%，目标 36.44%），DG 反而崩
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨损伤机理：双通道（原始波形 + 包络阶次谱）
- 通道 A：原始波形（8192 点）→ 补"健康类"（健康在时域上更可分）
- 通道 B：包络阶次谱（256 阶次点）→ 抓"故障类"（内圈/外圈）
- 两个分支各一个 Transformer，特征拼接后分类
- 3 类：健康 / 内圈 / 外圈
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


def envelope_order_spectrum(sig, speed_rpm, fs=FS, order_max=ORDER_MAX, order_bins=ORDER_BINS):
    env = np.abs(signal.hilbert(sig))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), d=1.0 / fs)
    fr = max(speed_rpm / 60.0, 1e-6)
    orders = freqs / fr
    grid = np.linspace(0.0, order_max, order_bins)
    spec = np.interp(grid, orders, mag, left=0.0, right=0.0).astype(np.float32)
    spec = spec / (np.linalg.norm(spec) + 1e-8)
    return spec


def build_condition(cond, class_map, file_indices):
    raws, envs, ys = [], [], []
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
            specs = np.stack([envelope_order_spectrum(w, speed) for w in wins], axis=0)
            raws.append(wins)
            envs.append(specs)
            ys.append(np.full(len(wins), label, dtype=np.int64))
    return (np.concatenate(raws, axis=0).astype(np.float32),
            np.concatenate(envs, axis=0).astype(np.float32),
            np.concatenate(ys, axis=0).astype(np.int64))


def build_multi(conditions, class_map, file_indices):
    Rs, Es, Ys = [], [], []
    for cond in conditions:
        r, e, y = build_condition(cond, class_map, file_indices)
        Rs.append(r); Es.append(e); Ys.append(y)
    return (np.concatenate(Rs, axis=0), np.concatenate(Es, axis=0), np.concatenate(Ys, axis=0))


class DualDataset(Dataset):
    def __init__(self, raw, env, y):
        self.raw = torch.from_numpy(raw)
        self.env = torch.from_numpy(env)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.raw[idx].unsqueeze(0), self.env[idx].unsqueeze(0), self.y[idx]


class Branch(nn.Module):
    def __init__(self, in_len, patch_size, d_model=128, nhead=4, num_layers=2,
                 dim_feedforward=256, dropout=0.3):
        super().__init__()
        self.patch_embed = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = in_len // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.transpose(1, 2)
        x = x + self.pos_embed
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        return self.norm(x[:, 0])


class DualBranchNet(nn.Module):
    def __init__(self, num_classes=3, d_model=128):
        super().__init__()
        self.raw_branch = Branch(in_len=WINDOW, patch_size=256, d_model=d_model)
        self.env_branch = Branch(in_len=ORDER_BINS, patch_size=8, d_model=d_model)
        self.head = nn.Linear(d_model * 2, num_classes)

    def forward(self, raw, env):
        f_raw = self.raw_branch(raw)
        f_env = self.env_branch(env)
        return self.head(torch.cat([f_raw, f_env], dim=1))


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for raw, env, y in loader:
            raw, env = raw.to(device), env.to(device)
            logits = model(raw, env)
            correct += (logits.argmax(1).cpu() == y).sum().item()
            total += x_batch(y)
    return correct / total


def x_batch(y):
    return y.size(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("双通道（原始波形 + 包络阶次谱）")

    R_src, E_src, y_src = build_multi(CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES)
    R_val, E_val, y_val = build_multi(CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES)
    R_tgt, E_tgt, y_tgt = build_multi(CONDITIONS, TARGET_CLASS_MAP, TEST_INDICES)
    print("  源训练: raw%s env%s  源验证: raw%s  目标: raw%s"
          % (R_src.shape, E_src.shape, R_val.shape, R_tgt.shape))

    src_loader = DataLoader(DualDataset(R_src, E_src, y_src), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(DualDataset(R_val, E_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(DualDataset(R_tgt, E_tgt, y_tgt), batch_size=BATCH_SIZE, shuffle=False)

    model = DualBranchNet(num_classes=len(CLASS_NAMES)).to(device)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val, best_ep = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = correct = 0
        for raw, env, y in src_loader:
            raw, env, y = raw.to(device), env.to(device), y.to(device)
            logits = model(raw, env)
            loss = ce(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        val = evaluate(model, val_loader, device)
        if val > best_val:
            best_val, best_ep = val, epoch
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\Paderborn\best_dual.pt")
        print("Epoch %2d  train=%.4f  val=%.4f%s" % (epoch, correct / total, val,
              "  *best*" if epoch == best_ep else ""))

    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\Paderborn\best_dual.pt", map_location=device))
    tgt = evaluate(model, tgt_loader, device)
    print("\n最佳 val=%.4f (epoch %d)" % (best_val, best_ep))
    print("目标域(真实损伤)准确率 = %.4f" % tgt)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for raw, env, y in tgt_loader:
            raw, env = raw.to(device), env.to(device)
            logits = model(raw, env)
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
