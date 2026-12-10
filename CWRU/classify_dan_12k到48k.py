# -*- coding: utf-8 -*-
"""
跨采样率 DAN：源域 = 12k，目标域 = 48k，相同物理时长 0.085s
- 12k 窗口 = 1024 点(0.085s)，pad 到 4096
- 48k 窗口 = 4096 点(0.085s)，不 pad
- 模型统一 seq_len=4096（patch_size=64 -> 64 个 patch）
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
from itertools import cycle

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

torch.manual_seed(42)
np.random.seed(42)

DATA_DIR = r"D:\智能运维\tf轴承故障诊断\CWRU\CWRU_DATASET"

# 源域（12k）文件编号 -> 标签
LABEL_MAP_12K = {
    97: 0, 98: 0, 99: 0, 100: 0,
    105: 1, 106: 1, 107: 1, 108: 1,
    118: 2, 119: 2, 120: 2, 121: 2,
    130: 3, 131: 3, 132: 3, 133: 3,
    169: 4, 170: 4, 171: 4, 172: 4,
    185: 5, 186: 5, 187: 5, 188: 5,
    197: 6, 198: 6, 199: 6, 200: 6,
    209: 7, 210: 7, 211: 7, 212: 7,
    222: 8, 223: 8, 224: 8, 225: 8,
    234: 9, 235: 9, 236: 9, 237: 9,
}

# 目标域（48k）文件编号 -> 标签
LABEL_MAP_48K = {
    97: 0, 98: 0, 99: 0, 100: 0,
    109: 1, 110: 1, 111: 1, 112: 1,
    122: 2, 123: 2, 124: 2, 125: 2,
    135: 3, 136: 3, 137: 3, 138: 3,
    174: 4, 175: 4, 176: 4, 177: 4,
    189: 5, 190: 5, 191: 5, 192: 5,
    201: 6, 202: 6, 203: 6, 204: 6,
    213: 7, 214: 7, 215: 7, 217: 7,
    226: 8, 227: 8, 228: 8, 229: 8,
    238: 9, 239: 9, 240: 9, 241: 9,
}

CLASS_NAMES = ["正常", "内圈.007", "滚动体.007", "外圈.007",
               "内圈.014", "滚动体.014", "外圈.014",
               "内圈.021", "滚动体.021", "外圈.021"]


def find_file(num, rate):
    if 97 <= num <= 100:
        folder = "Normal Baseline Data"
    elif rate == '12k':
        folder = "12k Drive End Bearing Fault Data"
    else:
        folder = "48k Drive End Bearing Fault Data"
    return os.path.join(DATA_DIR, folder, f"{num}.mat")


def load_signal(num, rate, target_fs=None):
    mat = sio.loadmat(find_file(num, rate))
    # 48k 有"变量名和文件名不一致"的坑（如 174.mat 里叫 X173）
    expected = f"X{num:03d}_DE_time"
    de_keys = [k for k in mat.keys() if k.endswith("_DE_time")]
    key = expected if expected in de_keys else de_keys[0]
    sig = mat[key].ravel()
    if target_fs is not None:
        orig_fs = 48000 if len(sig) > 200000 else 12000
        if orig_fs != target_fs:
            sig = signal.resample(sig, int(len(sig) * target_fs / orig_fs))
    return sig


def slice_windows(sig, window_size, overlap):
    step = window_size - overlap
    windows = []
    for start in range(0, len(sig) - window_size + 1, step):
        windows.append(sig[start:start + window_size])
    return np.array(windows)


def build_dataset(file_list, rate, target_fs, window_size, seq_len=4096):
    """构建数据集，并把窗口 pad 到 seq_len（12k 1024->4096，48k 4096 不 pad）"""
    all_x, all_y = [], []
    for num, label in file_list.items():
        sig = load_signal(num, rate, target_fs)
        wins = slice_windows(sig, window_size, window_size // 2)
        if wins.shape[1] < seq_len:
            wins = np.pad(wins, ((0, 0), (0, seq_len - wins.shape[1])))
        all_x.append(wins)
        all_y.append(np.full(len(wins), label))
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
    def __init__(self, seq_len=4096, num_classes=10, d_model=128, nhead=4,
                 num_layers=2, dim_feedforward=256, patch_size=64, dropout=0.3):
        super().__init__()
        self.patch_embed = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = seq_len // patch_size          # 4096//64 = 64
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    # 源域 12k：窗口 1024 点(0.085s) -> pad 到 4096
    X_src, y_src = build_dataset(LABEL_MAP_12K, '12k', target_fs=12000, window_size=1024)
    # 目标域 48k：窗口 4096 点(0.085s) -> 不 pad
    X_tgt, y_tgt = build_dataset(LABEL_MAP_48K, '48k', target_fs=None, window_size=4096)
    print("源域(12k)样本:", X_src.shape, " 目标域(48k)样本:", X_tgt.shape)

    source_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=64, shuffle=True)
    target_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=64, shuffle=True)

    model = BearingTransformer(seq_len=4096, num_classes=10, d_model=128, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    lam = 0.0
    # λ = 0.5, best_target_acc = 0.39456200787401574
    # λ = 0.0, best_target_acc = 0.26021161417322836
    # λ = 1.0, best_target_acc = 0.43553149606299213
    # λ = 1.5, best_target_acc = 0.47576279527559057
    # λ = 2.0, best_target_acc = 0.6131889763779528
    # λ = 2.5, best_target_acc = 0.6177411417322834
    # λ = 3.0, best_target_acc = 0.46124507874015747
    epochs = 20
    best_target_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        target_iter = cycle(target_loader)
        total_cls = total_mmd = total = correct = 0.0

        for x_src, y_src in source_loader:
            x_src, y_src = x_src.to(device), y_src.to(device)
            x_tgt, _ = next(target_iter)
            x_tgt = x_tgt.to(device)

            feats_src, logits = model(x_src)
            feats_tgt, _ = model(x_tgt)

            cls_loss = criterion(logits, y_src)
            mmd_loss = sum(mk_mmd(fs, ft) for fs, ft in zip(feats_src, feats_tgt))
            loss = cls_loss + lam * mmd_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_cls += cls_loss.item() * x_src.size(0)
            total_mmd += mmd_loss.item() * x_src.size(0)
            correct += (logits.argmax(1) == y_src).sum().item()
            total += x_src.size(0)

        model.eval()
        tc = tt = 0
        with torch.no_grad():
            for x, y in target_loader:
                x = x.to(device)
                _, logits = model(x)
                tc += (logits.argmax(1).cpu() == y).sum().item()
                tt += x.size(0)
        target_acc = tc / tt
        if target_acc > best_target_acc:
            best_target_acc = target_acc
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\CWRU\best_dan_48k_fair.pt")
        print(f"Epoch {epoch:2d}  train_acc={correct/total:.4f}  "
              f"cls_loss={total_cls/total:.4f}  mmd={total_mmd/total:.4f}  "
              f"target_acc={target_acc:.4f}")

    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\CWRU\best_dan_48k_fair.pt", map_location=device))
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for x, y in target_loader:
            x = x.to(device)
            _, logits = model(x)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(y.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    print("\n=== 目标域(48k)最终结果 ===")
    print("目标域准确率 =", accuracy_score(y_true, y_pred))
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()

    ###
    # λ = 0.5, best_target_acc = 0.39456200787401574
    # λ = 0.0, best_target_acc = 0.26021161417322836
    # λ = 1.0, best_target_acc = 0.43553149606299213

    ###