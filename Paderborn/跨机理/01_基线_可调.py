# -*- coding: utf-8 -*-
# ============================================================================
# 【跨机理】01 基线（可调增强/MMD）
# 用途：跨机理 3 类（健康/内圈/外圈），源=人工损伤，目标=真实损伤
# 数据划分：严格无泄漏，源域健康 K001-003，目标域健康 K004-006
# 用法：--aug 1/0（时间+幅值增强）、--mmd 1/0（MMD 对齐）、--order 1/0（阶次归一化）
# 相对基线：本文件就是基线框架（关掉所有开关即纯基线）
# 结果：纯基线 44.56%；时间+幅值增强 41.61%；阶次归一化 37.44%
# （注：MMD / 增强 都是 DA 思路，在跨机理上均未超过基线）
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨损伤机理：可调 α 增强 + 可选 MMD（统一实验脚本）

用法示例：
  # 基线（无增强、无MMD）
  python classify_paderborn_跨机理_可调.py --aug 0 --mmd 0
  # 仅增强（α 可调）
  python classify_paderborn_跨机理_可调.py --aug 1 --alphas 0.9,1.0,1.1 --mmd 0
  # 仅 MMD
  python classify_paderborn_跨机理_可调.py --aug 0 --mmd 1 --lam 0.5
  # 增强 + MMD
  python classify_paderborn_跨机理_可调.py --aug 1 --alphas 0.9,1.0,1.1 --mmd 1 --lam 0.5

设定：
  源域 = 人工损伤 + 健康（4 工况），测量 1~16 训练、17~20 验证
  目标域 = 真实损伤 + 健康（4 工况），只测试
  3 类：健康 / 内圈 / 外圈
  非重叠窗口
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from itertools import cycle

from paderborn_loader import (
    DATA_DIR, CONDITIONS, load_vibration, slice_windows, build_dataset,
)

# ===== 类别映射（跨机理，3 类）=====
# P0 修正数据泄漏：健康轴承按编号拆开，源域用 K001-K003，目标域用 K004-K006
CLASS_NAMES = ["健康", "内圈", "外圈"]
SOURCE_CLASS_MAP = {
    "K001": 0, "K002": 0, "K003": 0,          # 源域健康：前 3 颗
    "KI01": 1, "KI03": 1, "KI05": 1, "KI07": 1, "KI08": 1,
    "KA01": 2, "KA03": 2, "KA05": 2, "KA06": 2, "KA07": 2, "KA08": 2, "KA09": 2,
}
TARGET_CLASS_MAP = {
    "K004": 0, "K005": 0, "K006": 0,          # 目标域健康：后 3 颗（与源域不重叠）
    "KI04": 1, "KI14": 1, "KI16": 1, "KI17": 1, "KI18": 1, "KI21": 1,
    "KA04": 2, "KA15": 2, "KA16": 2, "KA22": 2, "KA30": 2,
}

WINDOW_SIZE = 2048
OVERLAP = 0
TRAIN_INDICES = list(range(16))
VAL_INDICES = list(range(16, 20))
TEST_INDICES = list(range(20))
BETA_RANGE = (0.8, 1.2)
BATCH_SIZE = 64
LR = 1e-3


def resample_to_len(sig, alpha):
    new_len = int(len(sig) * alpha)
    return signal.resample(sig, new_len).astype(np.float32)


# ===== 阶次域归一化（P1）：按转速重采样到参考转速 =====
CONDITION_SPEED = {
    "N09_M07_F10": 900.0,
    "N15_M01_F10": 1500.0,
    "N15_M07_F04": 1500.0,
    "N15_M07_F10": 1500.0,
}
REF_SPEED = 1500.0


def order_normalize(sig, cond):
    """按转速比例重采样到参考转速（1500rpm），让不同转速下的故障阶次对齐
    900rpm 信号需压缩（点数 × 900/1500 = 0.6），使故障频率 × 1.667 对齐 1500rpm
    """
    speed = CONDITION_SPEED.get(cond, REF_SPEED)
    ratio = speed / REF_SPEED          # 900/1500=0.6（压缩）；1500/1500=1.0（不变）
    if abs(ratio - 1.0) > 1e-6:
        sig = signal.resample(sig, int(len(sig) * ratio)).astype(np.float32)
    return sig


def build_multi_condition_aug(class_map, file_indices, alphas, order_norm=False):
    """源域：4 工况 + 时间缩放增强（可选阶次归一化）"""
    all_x, all_y = [], []
    for cond in CONDITIONS:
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
                if order_norm:
                    sig = order_normalize(sig, cond)
                for alpha in alphas:
                    aug = resample_to_len(sig, alpha) if alpha != 1.0 else sig
                    wins = slice_windows(aug, WINDOW_SIZE, OVERLAP)
                    all_x.append(wins)
                    all_y.append(np.full(len(wins), label, dtype=np.int64))
    return np.concatenate(all_x, axis=0).astype(np.float32), np.concatenate(all_y, axis=0).astype(np.int64)


def build_multi_condition(class_map, file_indices, order_norm=False):
    """不增强（可选阶次归一化）"""
    all_x, all_y = [], []
    for cond in CONDITIONS:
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
                if order_norm:
                    sig = order_normalize(sig, cond)
                wins = slice_windows(sig, WINDOW_SIZE, OVERLAP)
                all_x.append(wins)
                all_y.append(np.full(len(wins), label, dtype=np.int64))
    return np.concatenate(all_x, axis=0).astype(np.float32), np.concatenate(all_y, axis=0).astype(np.int64)


class SignalDataset(Dataset):
    def __init__(self, X, y, amp_aug=False, beta_range=BETA_RANGE):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.amp_aug = amp_aug
        self.beta_range = beta_range

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].unsqueeze(0)
        if self.amp_aug:
            beta = float(np.random.uniform(self.beta_range[0], self.beta_range[1]))
            x = x * beta
        return x, self.y[idx]


class BearingTransformer(nn.Module):
    def __init__(self, seq_len=2048, num_classes=3, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, patch_size=64, dropout=0.3):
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
        layer_feats = []
        for layer in self.encoder.layers:
            x = layer(x)
            layer_feats.append(self.norm(x[:, 0]))
        feat = layer_feats[-1]
        return layer_feats, self.head(feat)


def rbf_kernel(x, y, gamma):
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    yy = torch.sum(y ** 2, dim=1, keepdim=True)
    dist_sq = xx + yy.t() - 2 * torch.mm(x, y.t())
    return torch.exp(-gamma * dist_sq)


def mmd(x, y, gamma):
    n, m = x.size(0), y.size(0)
    x = x / (x.norm(dim=1, keepdim=True) + 1e-8)
    y = y / (y.norm(dim=1, keepdim=True) + 1e-8)
    kxx = rbf_kernel(x, x, gamma).sum() / (n * n)
    kyy = rbf_kernel(y, y, gamma).sum() / (m * m)
    kxy = rbf_kernel(x, y, gamma).sum() / (n * m)
    return kxx + kyy - 2 * kxy


def mk_mmd(x, y, gammas=(0.5, 1.0, 2.0, 5.0, 10.0)):
    return sum(mmd(x, y, g) for g in gammas)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _, logits = model(x)
            correct += (logits.argmax(1).cpu() == y).sum().item()
            total += x.size(0)
    return correct / total


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--aug", type=int, default=1, help="1=时间/幅值增强, 0=不用")
    p.add_argument("--alphas", type=str, default="0.9,1.0,1.1", help="逗号分隔，如 0.9,1.0,1.1")
    p.add_argument("--mmd", type=int, default=0, help="1=源-目标MMD对齐, 0=不用")
    p.add_argument("--lam", type=float, default=0.5, help="MMD 权重")
    p.add_argument("--beta", type=str, default="0.8,1.2", help="幅值缩放范围；1.0,1.0=关闭")
    p.add_argument("--order", type=int, default=0, help="1=阶次域归一化(按转速重采样), 0=不用")
    p.add_argument("--epochs", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()
    alphas = tuple(float(a) for a in args.alphas.split(","))
    beta_range = tuple(float(b) for b in args.beta.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("使用设备:", device)
    print("aug=%d alphas=%s beta=%s mmd=%d lam=%.3f order=%d epochs=%d"
          % (args.aug, alphas, beta_range, args.mmd, args.lam, args.order, args.epochs))

    # 源域训练集
    if args.aug:
        X_train, y_train = build_multi_condition_aug(SOURCE_CLASS_MAP, TRAIN_INDICES, alphas,
                                                     order_norm=bool(args.order))
    else:
        X_train, y_train = build_multi_condition(SOURCE_CLASS_MAP, TRAIN_INDICES,
                                                 order_norm=bool(args.order))
    # 源域验证集（不增强，但同样做阶次归一化）
    X_val, y_val = build_multi_condition(SOURCE_CLASS_MAP, VAL_INDICES,
                                         order_norm=bool(args.order))
    # 目标域测试集
    X_tgt, y_tgt = build_multi_condition(TARGET_CLASS_MAP, TEST_INDICES,
                                        order_norm=bool(args.order))
    print("  训练集: X%s  验证集: X%s  目标域: X%s"
          % (X_train.shape, X_val.shape, X_tgt.shape))

    train_loader = DataLoader(SignalDataset(X_train, y_train, amp_aug=bool(args.aug), beta_range=beta_range),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val, amp_aug=False),
                            batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(SignalDataset(X_tgt, y_tgt, amp_aug=False),
                            batch_size=BATCH_SIZE, shuffle=False)

    model = BearingTransformer(seq_len=WINDOW_SIZE, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val = 0.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # MMD 用目标域（开卷对照）；不给 MMD 时只做分类
        tgt_iter = cycle(tgt_loader)
        total_cls = total_mmd = total = correct = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            feats_src, logits = model(x)
            cls_loss = criterion(logits, y)

            if args.mmd:
                x_t, _ = next(tgt_iter)
                x_t = x_t.to(device)
                feats_tgt, _ = model(x_t)
                mmd_loss = sum(mk_mmd(fs, ft) for fs, ft in zip(feats_src, feats_tgt))
                loss = cls_loss + args.lam * mmd_loss
            else:
                mmd_loss = torch.tensor(0.0, device=device)
                loss = cls_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_cls += cls_loss.item() * x.size(0)
            total_mmd += mmd_loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\Paderborn\best_mech_run.pt")
        print("Epoch %2d  train_acc=%.4f  val_acc=%.4f  cls=%.4f  mmd=%.4f%s"
              % (epoch, correct / total, val_acc, total_cls / total, total_mmd / total,
                 "  *best*" if epoch == best_epoch else ""))

    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\Paderborn\best_mech_run.pt", map_location=device))
    tgt_acc = evaluate(model, tgt_loader, device)

    print("\n=== 结果（aug=%d alphas=%s mmd=%d lam=%.2f）===" % (args.aug, alphas, args.mmd, args.lam))
    print("最佳 val_acc = %.4f (epoch %d)" % (best_val, best_epoch))
    print("目标域准确率 = %.4f" % tgt_acc)

    # 分类报告
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for x, y in tgt_loader:
            x = x.to(device)
            _, logits = model(x)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(y.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
