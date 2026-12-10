# -*- coding: utf-8 -*-
"""
包络谱版本：原始信号 -> 希尔伯特变换取包络 -> FFT -> Transformer 分类
用于对比「原始波形版」的结果。
关键差异只有一处：build_dataset 里用 to_envelope_spectrum 代替原始窗口。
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

# 复现性：固定随机种子
torch.manual_seed(42)
np.random.seed(42)

# ============ 1. 常量配置 ============
DATA_DIR = r"D:\智能运维\tf轴承故障诊断\CWRU\CWRU_DATASET"

LABEL_MAP = {
    97: 0, 98: 0, 99: 0, 100: 0,          # 正常
    105: 1, 106: 1, 107: 1, 108: 1,       # 内圈 0.007
    118: 2, 119: 2, 120: 2, 121: 2,       # 滚动体 0.007
    130: 3, 131: 3, 132: 3, 133: 3,       # 外圈 0.007
}
CLASS_NAMES = ["正常", "内圈.007", "滚动体.007", "外圈.007"]


# ============ 2. 数据读取 ============
def find_file(num):
    if 97 <= num <= 100:
        folder = "Normal Baseline Data"
    else:
        folder = "12k Drive End Bearing Fault Data"
    return os.path.join(DATA_DIR, folder, f"{num}.mat")


def load_de_signal(num, target_fs=12000):
    mat = sio.loadmat(find_file(num))
    key = f"X{num:03d}_DE_time"
    sig = mat[key].ravel()
    orig_fs = 48000 if len(sig) > 200000 else 12000
    if orig_fs != target_fs:
        new_len = int(len(sig) * target_fs / orig_fs)
        sig = signal.resample(sig, new_len)
    return sig


def slice_windows(sig, window_size=1024, overlap=512):
    step = window_size - overlap
    windows = []
    for start in range(0, len(sig) - window_size + 1, step):
        windows.append(sig[start:start + window_size])
    return np.array(windows)


# ============ 3. 包络谱特征（核心差异）============
def to_envelope_spectrum(wins, n_bins=512):
    """把每个窗口变成包络谱。
    流程：窗口 -> 希尔伯特变换取包络 -> 去均值(DC) -> FFT -> 取幅度谱
    """
    analytic = signal.hilbert(wins, axis=1)                      # 解析信号 (N, 1024)
    envelope = np.abs(analytic)                                  # 包络 (N, 1024)
    envelope = envelope - envelope.mean(axis=1, keepdims=True)   # 去掉直流分量
    spec = np.abs(np.fft.rfft(envelope, axis=1))[:, :n_bins]     # 包络谱 (N, 512)
    return spec.astype(np.float32)


# ============ 4. 文件级划分 + Dataset ============
def split_files(test_load=3, val_load=2):
    train_files, val_files, test_files = [], [], []
    for label in range(len(CLASS_NAMES)):
        files = [num for num, lab in LABEL_MAP.items() if lab == label]
        for load_idx, num in enumerate(files):
            if load_idx == test_load:
                test_files.append(num)
            elif load_idx == val_load:
                val_files.append(num)
            else:
                train_files.append(num)
    return train_files, val_files, test_files


def build_dataset(file_list, window_size=1024, overlap=512):
    all_x, all_y = [], []
    for num in file_list:
        sig = load_de_signal(num)
        wins = slice_windows(sig, window_size, overlap)
        feats = to_envelope_spectrum(wins)          # 关键：包络谱代替原始波形
        all_x.append(feats)
        all_y.append(np.full(len(feats), LABEL_MAP[num]))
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


def get_dataloaders(window_size=1024, overlap=512, test_load=3, val_load=2, batch_size=64):
    train_files, val_files, test_files = split_files(test_load, val_load)

    X_train, y_train = build_dataset(train_files, window_size, overlap)
    X_val, y_val = build_dataset(val_files, window_size, overlap)
    X_test, y_test = build_dataset(test_files, window_size, overlap)

    train_loader = DataLoader(SignalDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SignalDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(SignalDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# ============ 5. Transformer 模型 ============
class BearingTransformer(nn.Module):
    def __init__(self, seq_len=512, num_classes=4, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, patch_size=32, dropout=0.3):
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


# ============ 6. 训练 + 评估 ============
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    train_loader, val_loader, test_loader = get_dataloaders()

    model = BearingTransformer(seq_len=512, num_classes=4, d_model=128, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 20
    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:2d}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\CWRU\best_envelope.pt")

    # 最终在测试集上评估
    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\CWRU\best_envelope.pt", map_location=device))
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(y.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    print(f"\n最佳验证准确率 = {best_val_acc:.4f}")
    print(f"测试集准确率 = {accuracy_score(y_true, y_pred):.4f}")
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
