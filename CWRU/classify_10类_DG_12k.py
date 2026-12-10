# -*- coding: utf-8 -*-
"""
DG 基线（领域泛化基线）：只用源域(负载0/1/2)训练，完全不碰目标域(负载3)，最后测试
- 无 MMD、无域对齐、训练时看不到目标域任何数据
- 这是"闭卷考试"：模型训练时从没见过负载3
"""
import os
import sys
import numpy as np
import scipy.io as sio
from scipy import signal
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

torch.manual_seed(42)
np.random.seed(42)

DATA_DIR = r"D:\智能运维\tf轴承故障诊断\CWRU\CWRU_DATASET"

# 12k 文件编号 -> 标签
LABEL_MAP = {
    97: 0, 98: 0, 99: 0, 100: 0,          # 正常（48k，重采样到12k）
    105: 1, 106: 1, 107: 1, 108: 1,       # 内圈 0.007
    118: 2, 119: 2, 120: 2, 121: 2,       # 滚动体 0.007
    130: 3, 131: 3, 132: 3, 133: 3,       # 外圈 0.007
    169: 4, 170: 4, 171: 4, 172: 4,       # 内圈 0.014
    185: 5, 186: 5, 187: 5, 188: 5,       # 滚动体 0.014
    197: 6, 198: 6, 199: 6, 200: 6,       # 外圈 0.014
    209: 7, 210: 7, 211: 7, 212: 7,       # 内圈 0.021
    222: 8, 223: 8, 224: 8, 225: 8,       # 滚动体 0.021
    234: 9, 235: 9, 236: 9, 237: 9,       # 外圈 0.021
}
CLASS_NAMES = ["正常", "内圈.007", "滚动体.007", "外圈.007",
               "内圈.014", "滚动体.014", "外圈.014",
               "内圈.021", "滚动体.021", "外圈.021"]


def find_file(num):
    if 97 <= num <= 100:
        folder = "Normal Baseline Data"
    else:
        folder = "12k Drive End Bearing Fault Data"
    return os.path.join(DATA_DIR, folder, f"{num}.mat")


def load_signal(num, target_fs=12000):
    mat = sio.loadmat(find_file(num))
    key = f"X{num:03d}_DE_time"
    sig = mat[key].ravel()
    orig_fs = 48000 if len(sig) > 200000 else 12000
    if orig_fs != target_fs:
        sig = signal.resample(sig, int(len(sig) * target_fs / orig_fs))
    return sig


def slice_windows(sig, window_size=1024, overlap=512):
    step = window_size - overlap
    windows = []
    for start in range(0, len(sig) - window_size + 1, step):
        windows.append(sig[start:start + window_size])
    return np.array(windows)


def split_files(source_loads=(0, 1, 2), target_load=3):
    """按负载划分：源域=负载0/1/2，目标域=负载3"""
    source_files, target_files = [], []
    for label in range(len(CLASS_NAMES)):
        files = [num for num, lab in LABEL_MAP.items() if lab == label]
        for load_idx, num in enumerate(files):
            if load_idx == target_load:
                target_files.append(num)
            elif load_idx in source_loads:
                source_files.append(num)
    return source_files, target_files


def build_dataset(file_list, window_size=1024, overlap=512):
    all_x, all_y = [], []
    for num in file_list:
        sig = load_signal(num)
        wins = slice_windows(sig, window_size, overlap)
        all_x.append(wins)
        all_y.append(np.full(len(wins), LABEL_MAP[num]))
    X = np.concatenate(all_x).astype(np.float32)
    y = np.concatenate(all_y).astype(np.int64)
    return X, y


class SignalDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]


class BearingTransformer(nn.Module):
    def __init__(self, seq_len=1024, num_classes=10, d_model=128, nhead=4,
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
        x = self.norm(x[:, 0])
        return self.head(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    # 只加载源域（负载0/1/2），训练
    source_files, target_files = split_files()
    X_src, y_src = build_dataset(source_files)
    print("源域(负载0/1/2)样本:", X_src.shape, " 目标域文件数:", len(target_files))
    source_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=64, shuffle=True)

    model = BearingTransformer(seq_len=1024, num_classes=10, d_model=128, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 训练：只用源域，纯分类，无目标域、无 MMD
    epochs = 20
    for epoch in range(1, epochs + 1):
        model.train()
        correct = total = 0
        for x, y in source_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        print(f"Epoch {epoch:2d}  train_acc={correct/total:.4f}")

    # 训练结束后，才第一次加载目标域（负载3）并测试
    X_tgt, y_tgt = build_dataset(target_files)
    target_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=64, shuffle=False)

    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for x, y in target_loader:
            x = x.to(device)
            logits = model(x)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(y.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    print("\n=== 目标域(负载3)最终结果（DG 基线）===")
    print("目标域准确率 =", accuracy_score(y_true, y_pred))
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()