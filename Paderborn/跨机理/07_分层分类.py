# -*- coding: utf-8 -*-
# ============================================================================
# 【跨机理】07 分层分类（两个独立模型）
# 用途：第一层"健康 vs 故障"用时域统计特征（峭度/RMS/峰值因子等），
#       第二层"内圈 vs 外圈"用包络阶次谱
# 相对 05（包络阶次谱）改了什么：
#   1. 把 3 类拆成两个 2 类问题（决策树式）
#   2. 第一层用 10 维时域统计特征 + MLP
#   3. 第二层用包络阶次谱 + Transformer，并加类别权重平衡内外圈
# 结果：第一层（健康vs故障）目标域 85.16%（很好）；
#       第二层（内圈vs外圈）目标域 45.42%（坍缩到外圈）；
#       端到端 3 类 42.27%（比 05 的 66.33% 低）
# 结论：分层分类在此问题上不 work（第二层坍缩）
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨损伤机理：分层分类（方式 A，两个独立模型）
- 第一层：健康 vs 故障 —— 输入时域统计特征（峭度、RMS、峰值因子等），MLP
- 第二层：内圈 vs 外圈 —— 输入包络阶次谱（256 点），Transformer
- 严格闭卷：两层都只用源域（人工+健康）训练/选模型，目标域只最后评估
- 评估：第一层准确率、第二层准确率、端到端 3 类准确率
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from paderborn_loader import DATA_DIR, CONDITIONS, load_vibration

CLASS_NAMES = ["健康", "内圈", "外圈"]
# 源域：健康 K001-K003 + 人工损伤
SOURCE_CLASS_MAP = {
    "K001": 0, "K002": 0, "K003": 0,
    "KI01": 1, "KI03": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KA01": 2, "KA03": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2, "KA09": 2,
}
# 目标域：健康 K004-K006 + 真实损伤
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


def time_features(x):
    """时域统计特征（10 维）"""
    x = x.astype(np.float64)
    x = x - x.mean()
    std = x.std() + 1e-8
    rms = np.sqrt(np.mean(x ** 2)) + 1e-8
    peak = np.max(np.abs(x))
    mean_abs = np.mean(np.abs(x)) + 1e-8
    kurt = np.mean(x ** 4) / (np.mean(x ** 2) ** 2 + 1e-8)
    skew = np.mean(x ** 3) / (std ** 3)
    crest = peak / rms
    impulse = peak / mean_abs
    shape = rms / mean_abs
    clearance = peak / (np.mean(np.sqrt(np.abs(x))) ** 2 + 1e-8)
    return np.array([kurt, skew, crest, impulse, shape, clearance, rms, peak, std, mean_abs],
                    dtype=np.float32)


def build_condition(cond, class_map, file_indices):
    Fs, Es, Ys = [], [], []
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
            feats = np.stack([time_features(w) for w in wins], axis=0)
            specs = np.stack([envelope_order_spectrum(w, speed) for w in wins], axis=0)
            Fs.append(feats)
            Es.append(specs)
            Ys.append(np.full(len(wins), label, dtype=np.int64))
    return (np.concatenate(Fs, axis=0), np.concatenate(Es, axis=0), np.concatenate(Ys, axis=0))


def build_multi(conditions, class_map, file_indices):
    Fs, Es, Ys = [], [], []
    for cond in conditions:
        f, e, y = build_condition(cond, class_map, file_indices)
        Fs.append(f); Es.append(e); Ys.append(y)
    return (np.concatenate(Fs, axis=0), np.concatenate(Es, axis=0), np.concatenate(Ys, axis=0))


class FeatDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SpecDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]


class MLP(nn.Module):
    def __init__(self, in_dim=10, num_classes=2, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class OrderTransformer(nn.Module):
    def __init__(self, seq_len=256, num_classes=2, d_model=128, nhead=4,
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


def train_binary(model, loader, val_loader, device, epochs, lr=1e-3, class_weights=None):
    if class_weights is not None:
        ce = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val, best_state = 0.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = ce(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = eval_acc(model, val_loader, device)
        if val > best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val


def eval_acc(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            correct += (logits.argmax(1).cpu() == y).sum().item()
            total += y.size(0)
    return correct / total


def predict(model, loader, device):
    model.eval()
    outs = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            outs.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(outs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("分层分类：第一层(健康vs故障,时域特征) + 第二层(内圈vs外圈,包络阶次谱)")

    # ===== 数据（只用源域训练；目标域最后才用）=====
    F_src, E_src, y_src = build_multi(CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES)
    F_val, E_val, y_val = build_multi(CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES)
    F_tgt, E_tgt, y_tgt = build_multi(CONDITIONS, TARGET_CLASS_MAP, TEST_INDICES)
    print("  源训练: %d  源验证: %d  目标: %d" % (len(y_src), len(y_val), len(y_tgt)))

    # 特征标准化（用源域训练集统计，不碰目标域）
    mu = F_src.mean(axis=0, keepdims=True)
    sd = F_src.std(axis=0, keepdims=True) + 1e-8
    F_src_n = (F_src - mu) / sd
    F_val_n = (F_val - mu) / sd
    F_tgt_n = (F_tgt - mu) / sd

    # ===== 第一层：健康 vs 故障 =====
    y1_src = (y_src != 0).astype(np.int64)   # 0=健康, 1=故障
    y1_val = (y_val != 0).astype(np.int64)
    y1_tgt = (y_tgt != 0).astype(np.int64)

    m1 = MLP(in_dim=F_src.shape[1], num_classes=2).to(device)
    v1 = train_binary(m1, DataLoader(FeatDataset(F_src_n, y1_src), batch_size=256, shuffle=True),
                      DataLoader(FeatDataset(F_val_n, y1_val), batch_size=256, shuffle=False),
                      device, args.epochs)
    print("\n[第一层] 健康vs故障 验证准确率 = %.4f" % v1)

    # ===== 第二层：内圈 vs 外圈（只用故障样本）=====
    mask_src = y_src != 0
    mask_val = y_val != 0
    y2_src = (y_src[mask_src] == 2).astype(np.int64)   # 0=内圈, 1=外圈
    y2_val = (y_val[mask_val] == 2).astype(np.int64)
    E_src2 = E_src[mask_src]
    E_val2 = E_val[mask_val]

    m2 = OrderTransformer(seq_len=ORDER_BINS, num_classes=2).to(device)
    # 类别权重：平衡"内圈 vs 外圈"（外圈轴承多，不加权重会坍缩到外圈）
    cnt = np.bincount(y2_src, minlength=2).astype(np.float64)
    w = len(y2_src) / (2.0 * cnt)
    class_w = torch.tensor(w, dtype=torch.float32)
    print("  第二层类别权重(内圈,外圈) =", [round(float(x), 3) for x in w])
    v2 = train_binary(m2, DataLoader(SpecDataset(E_src2, y2_src), batch_size=BATCH_SIZE, shuffle=True),
                      DataLoader(SpecDataset(E_val2, y2_val), batch_size=BATCH_SIZE, shuffle=False),
                      device, args.epochs, class_weights=class_w)
    print("[第二层] 内圈vs外圈 验证准确率 = %.4f" % v2)

    # ===== 目标域评估（只用一次）=====
    p1 = predict(m1, DataLoader(FeatDataset(F_tgt_n, y1_tgt), batch_size=256, shuffle=False), device)
    p2 = predict(m2, DataLoader(SpecDataset(E_tgt, np.zeros(len(E_tgt), dtype=np.int64)),
                                batch_size=BATCH_SIZE, shuffle=False), device)

    final = np.where(p1 == 0, 0, 1 + p2)   # 0=健康, 1=内圈, 2=外圈

    print("\n=== 目标域（真实损伤）评估 ===")
    print("第一层(健康vs故障)准确率 = %.4f" % accuracy_score(y1_tgt, p1))
    fault_mask = y_tgt != 0
    if fault_mask.sum() > 0:
        print("第二层(内圈vs外圈)准确率(真故障上) = %.4f" % accuracy_score(
            (y_tgt[fault_mask] == 2).astype(int), p2[fault_mask]))
    print("端到端 3 类准确率 = %.4f" % accuracy_score(y_tgt, final))
    print("\n分类报告（端到端）:")
    print(classification_report(y_tgt, final, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_tgt, final))


if __name__ == "__main__":
    main()
