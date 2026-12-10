# -*- coding: utf-8 -*-
# ============================================================================
# 【跨工况】01 基线（时域波形）
# 用途：跨工况 5 类（健康/内圈人工/内圈真实/外圈人工/外圈真实）
# 数据划分：严格无泄漏，源域 12 颗轴承（K001-003 + KI01/03 + KI04/14 + KA01/03/05 + KA04/15），
#           目标域 16 颗轴承（K004-006 + KI05/07/08 + KI17/18/21 + KA06-09 + KA16/22/30），
#           源/目标轴承完全不重叠
# 源域工况：N09_M07_F10 + N15_M01_F10 + N15_M07_F04（3 工况）
# 目标域工况：N15_M07_F10
# 相对基线：无（这就是基线）
# 结果：目标域准确率 34.17%
# ============================================================================
# 说明：本文件属于 Paderborn 数据集的跨域故障诊断实验（严格无泄漏）。
#       源域与目标域轴承完全不重叠，训练/选模型只使用源域，目标域仅用于最终评估。
# ============================================================================
"""
Paderborn 跨工况（5 类）—— 严格无泄漏版
- 关键：源域和目标域的【轴承完全不重叠】（不只是健康类，所有类的轴承都拆开）
- 源域：源轴承 × 3 个工况（N09 / N15_M01 / N15_M07_F04）
- 目标域：目标轴承 × 1 个工况（N15_M07_F10）
- 5 类：健康 / 内圈人工 / 内圈真实 / 外圈人工 / 外圈真实
- 闭卷：训练/选模型只用源域，目标域只评估
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from paderborn_loader import build_dataset

CLASS_NAMES = ["健康", "内圈人工", "内圈真实", "外圈人工", "外圈真实"]

# ===== 严格无泄漏：源/目标轴承不重叠 =====
SOURCE_CLASS_MAP = {
    "K001": 0, "K002": 0, "K003": 0,                   # 健康：前 3 颗
    "KI01": 1, "KI03": 1,                              # 内圈人工
    "KI04": 2, "KI14": 2,                              # 内圈真实
    "KA01": 3, "KA03": 3, "KA05": 3,                   # 外圈人工
    "KA04": 4, "KA15": 4,                              # 外圈真实
}
TARGET_CLASS_MAP = {
    "K004": 0, "K005": 0, "K006": 0,                   # 健康：后 3 颗
    "KI05": 1, "KI07": 1, "KI08": 1,                   # 内圈人工
    "KI17": 2, "KI18": 2, "KI21": 2,                   # 内圈真实
    "KA06": 3, "KA07": 3, "KA08": 3, "KA09": 3,        # 外圈人工
    "KA16": 4, "KA22": 4, "KA30": 4,                   # 外圈真实
}

SOURCE_CONDITIONS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TARGET_CONDITION = "N15_M07_F10"

WINDOW_SIZE = 2048
OVERLAP = 1024
TRAIN_INDICES = list(range(16))
VAL_INDICES = list(range(16, 20))
TEST_INDICES = list(range(20))
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_PATH = r"D:\智能运维\tf轴承故障诊断\Paderborn\best_cross_cond_clean.pt"


class SignalDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]


class BearingTransformer(nn.Module):
    def __init__(self, seq_len=2048, num_classes=5, d_model=128, nhead=4,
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
        x = self.encoder(x)
        feat = self.norm(x[:, 0])
        return self.head(feat)


def build_multi(conditions, class_map, file_indices):
    Xs, ys = [], []
    for cond in conditions:
        X, y = build_dataset(cond, class_map=class_map, window_size=WINDOW_SIZE,
                             overlap=OVERLAP, file_indices=file_indices)
        Xs.append(X)
        ys.append(y)
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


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
    print("跨工况 5 类（严格无泄漏：源/目标轴承不重叠）")
    print("源轴承:", sorted(SOURCE_CLASS_MAP.keys()))
    print("目标轴承:", sorted(TARGET_CLASS_MAP.keys()))
    print("共享轴承:", sorted(set(SOURCE_CLASS_MAP) & set(TARGET_CLASS_MAP)))

    X_src, y_src = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, TRAIN_INDICES)
    X_val, y_val = build_multi(SOURCE_CONDITIONS, SOURCE_CLASS_MAP, VAL_INDICES)
    X_tgt, y_tgt = build_multi([TARGET_CONDITION], TARGET_CLASS_MAP, TEST_INDICES)
    print("  源训练: %s  源验证: %s  目标: %s" % (X_src.shape, X_val.shape, X_tgt.shape))

    src_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=BATCH_SIZE, shuffle=False)

    model = BearingTransformer(seq_len=WINDOW_SIZE, num_classes=len(CLASS_NAMES)).to(device)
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
            torch.save(model.state_dict(), WEIGHT_PATH)
        print("Epoch %2d  train=%.4f  val=%.4f%s" % (epoch, correct / total, val,
              "  *best*" if epoch == best_ep else ""))

    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    tgt = evaluate(model, tgt_loader, device)
    print("\n最佳 val=%.4f (epoch %d)" % (best_val, best_ep))
    print("目标域(未见工况+未见轴承)准确率 = %.4f" % tgt)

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
