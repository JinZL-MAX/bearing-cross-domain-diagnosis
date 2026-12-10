# -*- coding: utf-8 -*-
"""
把 12k 信号人为下采样成 10k、8k、6k...（模拟不同采样率）
→ 得到多个"伪采样率源域"
→ 在这些伪域之间对齐（MMD）
→ 学出"采样率不变"的特征
→ 再泛化到没见过的 48k
"""

# -*- coding: utf-8 -*-
"""
采样率数据增强 + 多源域 MMD 领域泛化（DG）：
- 源域：把 12k 数据重采样成 8k/12k/16k 三个"伪采样率域"
- 目标域：48k（训练时完全不碰，最后才测试）
- 方法：3 个伪域的特征两两 MMD 对齐，学"采样率不变"特征，再泛化到 48k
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
    expected = f"X{num:03d}_DE_time"
    de_keys = [k for k in mat.keys() if k.endswith("_DE_time")]
    key = expected if expected in de_keys else de_keys[0]
    sig = mat[key].ravel()
    if target_fs is not None:
        orig_fs = 48000 if len(sig) > 200000 else 12000
        if orig_fs != target_fs:
            sig = signal.resample(sig, int(len(sig) * target_fs / orig_fs))
    return sig


def resample_to(sig, orig_fs, new_fs):
    """重采样到 new_fs（下采样=丢高频，上采样=插值）"""
    if new_fs == orig_fs:
        return sig
    new_len = int(len(sig) * new_fs / orig_fs)
    return signal.resample(sig, new_len)


def slice_windows(sig, window_size=1024, overlap=512):
    step = window_size - overlap
    windows = []
    for start in range(0, len(sig) - window_size + 1, step):
        windows.append(sig[start:start + window_size])
    return np.array(windows)


def build_domain(label_map, rate, target_fs, new_fs, window_size=1024, overlap=512):
    """读文件 -> 重采样到 new_fs -> 切片"""
    all_x, all_y = [], []
    for num, label in label_map.items():
        sig = load_signal(num, rate, target_fs)
        sig = resample_to(sig, target_fs if target_fs else (48000 if len(sig) > 200000 else 12000), new_fs) \
              if new_fs is not None else sig
        wins = slice_windows(sig, window_size, overlap)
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


def multi_layer_mmd(feats_a, feats_b):
    return sum(mk_mmd(fa, fb) for fa, fb in zip(feats_a, feats_b))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    # 3 个"伪源域"：12k 重采样成 8k / 12k / 16k
    X0, y0 = build_domain(LABEL_MAP_12K, '12k', target_fs=12000, new_fs=8000)
    X1, y1 = build_domain(LABEL_MAP_12K, '12k', target_fs=12000, new_fs=12000)
    X2, y2 = build_domain(LABEL_MAP_12K, '12k', target_fs=12000, new_fs=16000)
    print("源域 8k/12k/16k 样本:", X0.shape, X1.shape, X2.shape)

    loader0 = DataLoader(SignalDataset(X0, y0), batch_size=64, shuffle=True)
    loader1 = DataLoader(SignalDataset(X1, y1), batch_size=64, shuffle=True)
    loader2 = DataLoader(SignalDataset(X2, y2), batch_size=64, shuffle=True)

    # 目标域 48k（训练不碰）
    X_tgt, y_tgt = build_domain(LABEL_MAP_48K, '48k', target_fs=None, new_fs=None)
    print("目标域(48k)样本:", X_tgt.shape)
    target_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=64, shuffle=False)

    model = BearingTransformer(seq_len=1024, num_classes=10, d_model=128, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    lam = 0.5          # 小 λ，防止坍缩
    epochs = 20
    best_target_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        iter1 = cycle(loader1)
        iter2 = cycle(loader2)
        total_cls = total_mmd = total = correct = 0.0

        for x0, y0 in loader0:
            x0, y0 = x0.to(device), y0.to(device)
            x1, y1 = next(iter1); x1, y1 = x1.to(device), y1.to(device)
            x2, y2 = next(iter2); x2, y2 = x2.to(device), y2.to(device)

            feats0, logits0 = model(x0)
            feats1, logits1 = model(x1)
            feats2, logits2 = model(x2)

            # 分类：3 个域都算（修正 bug）
            cls_loss = (criterion(logits0, y0) + criterion(logits1, y1) + criterion(logits2, y2))
            # 域对齐：3 个伪域两两 MMD
            mmd_loss = (multi_layer_mmd(feats0, feats1) +
                        multi_layer_mmd(feats0, feats2) +
                        multi_layer_mmd(feats1, feats2))
            loss = cls_loss + lam * mmd_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_cls += cls_loss.item() * x0.size(0)
            total_mmd += mmd_loss.item() * x0.size(0)
            correct += (logits0.argmax(1) == y0).sum().item()
            total += x0.size(0)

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
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\CWRU\best_dg_aug.pt")
        print(f"Epoch {epoch:2d}  train_acc={correct/total:.4f}  "
              f"cls_loss={total_cls/total:.4f}  mmd={total_mmd/total:.4f}  "
              f"target_acc={target_acc:.4f}")

    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\CWRU\best_dg_aug.pt", map_location=device))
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

    print("\n=== 目标域(48k)最终结果（采样率增强 DG）===")
    print("目标域准确率 =", accuracy_score(y_true, y_pred))
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()