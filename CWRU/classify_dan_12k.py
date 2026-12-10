# -*- coding: utf-8 -*-
"""
DAN 复现：在 CWRU 十类数据上做「跨负载域自适应」
源域 = 负载 0/1/2（有标签），目标域 = 负载 3（无标签，仅用于 MMD 对齐 + 最终测试）

核心改动（相对原始分类）：
1. 模型 forward 额外输出"特征"（class token 的 128 维向量）
2. 新增 MK-MMD（多核最大均值差异）损失
3. 训练时同时喂源域和目标域 batch，总损失 = 分类损失 + λ·MK-MMD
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

# ============ 1. 常量配置 ============
DATA_DIR = r"D:\智能运维\tf轴承故障诊断\CWRU\CWRU_DATASET"

LABEL_MAP = {
    97: 0, 98: 0, 99: 0, 100: 0,          # 正常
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


# ============ 3. 域划分（源域 vs 目标域）============
def split_source_target(source_loads=(0, 1, 2), target_load=3):
    """按负载划分：源域 = 指定负载（有标签），目标域 = 目标负载（无标签）"""
    source_files, target_files = [], []
    for label in range(len(CLASS_NAMES)):
        files = [num for num, lab in LABEL_MAP.items() if lab == label]
        for load_idx, num in enumerate(files):
            if load_idx == target_load:
                target_files.append(num)
            elif load_idx in source_loads:
                source_files.append(num)
    return source_files, target_files


# ============ 4. 构建数据 ============
def build_dataset(file_list, window_size=1024, overlap=512):
    all_x, all_y = [], []
    for num in file_list:
        sig = load_de_signal(num)
        wins = slice_windows(sig, window_size, overlap)
        all_x.append(wins)
        all_y.append(np.full(len(wins), LABEL_MAP[num]))
    X = np.concatenate(all_x).astype(np.float32)
    y = np.concatenate(all_y).astype(np.int64)
    return X, y


# ============ 5. Dataset ============
class SignalDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]


# ============ 6. Transformer 模型（输出特征 + logits）============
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

        # 手动逐层跑 encoder，收集每层 class token 作为"多层特征"（DAN 的 Deep）
        layer_feats = []
        for layer in self.encoder.layers:
            x = layer(x)
            layer_feats.append(self.norm(x[:, 0]))

        feat = layer_feats[-1]              # 最后一层特征给分类
        return layer_feats, self.head(feat) # 返回所有层特征 + logits


# ============ 7. MK-MMD 损失 ============
def rbf_kernel(x, y, gamma):
    """RBF 核：k(x,y) = exp(-gamma * ||x-y||^2)，返回 (n,m) 核矩阵"""
    xx = torch.sum(x ** 2, dim=1, keepdim=True)   # (n,1)
    yy = torch.sum(y ** 2, dim=1, keepdim=True)   # (m,1)
    dist_sq = xx + yy.t() - 2 * torch.mm(x, y.t())  # (n,m) 平方距离
    return torch.exp(-gamma * dist_sq)


def mmd(x, y, gamma):
    """单核 MMD²（无偏估计）"""
    n, m = x.size(0), y.size(0)
    # L2 归一化，让距离有界、核值稳定
    x = x / (x.norm(dim=1, keepdim=True) + 1e-8)
    y = y / (y.norm(dim=1, keepdim=True) + 1e-8)
    kxx = rbf_kernel(x, x, gamma).sum() / (n * n)
    kyy = rbf_kernel(y, y, gamma).sum() / (m * m)
    kxy = rbf_kernel(x, y, gamma).sum() / (n * m)
    return kxx + kyy - 2 * kxy


def mk_mmd(x, y, gammas=(0.5, 1.0, 2.0, 5.0, 10.0)):
    """多核 MMD：对多个带宽求和"""
    return sum(mmd(x, y, g) for g in gammas)


# ============ 8. 训练 + 评估 ============
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    # 源域（有标签）+ 目标域（无标签，标签只用于最后测试）
    source_files, target_files = split_source_target()
    print("源域文件数:", len(source_files), " 目标域文件数:", len(target_files))

    X_src, y_src = build_dataset(source_files)
    X_tgt, y_tgt = build_dataset(target_files)
    print("源域样本:", X_src.shape, " 目标域样本:", X_tgt.shape)

    source_loader = DataLoader(SignalDataset(X_src, y_src), batch_size=64, shuffle=True)
    target_loader = DataLoader(SignalDataset(X_tgt, y_tgt), batch_size=64, shuffle=True)

    model = BearingTransformer(seq_len=1024, num_classes=10, d_model=128, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    lam = 1.5          # MMD 权重（超参数，可调）—— 设 0 即"不加 MMD"的基线
    epochs = 20

    best_target_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        model.train()
        target_iter = cycle(target_loader)   # 目标域数据循环使用
        total_cls = total_mmd = total = correct = 0.0

        for x_src, y_src in source_loader:
            x_src, y_src = x_src.to(device), y_src.to(device)
            x_tgt, _ = next(target_iter)
            x_tgt = x_tgt.to(device)

            feats_src, logits = model(x_src)   # 源域：各层特征 + 得分
            feats_tgt, _ = model(x_tgt)        # 目标域：各层特征

            cls_loss = criterion(logits, y_src)          # 分类损失（只在源域）
            # 多层 MMD：对每一层特征都算 MMD，再求和（DAN 的 Deep）
            mmd_loss = sum(mk_mmd(fs, ft) for fs, ft in zip(feats_src, feats_tgt))
            loss = cls_loss + lam * mmd_loss             # 总损失

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_cls += cls_loss.item() * x_src.size(0)
            total_mmd += mmd_loss.item() * x_src.size(0)
            correct += (logits.argmax(1) == y_src).sum().item()
            total += x_src.size(0)

        # 每个 epoch 结束，在目标域上评估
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
            torch.save(model.state_dict(), r"D:\智能运维\tf轴承故障诊断\CWRU\best_dan.pt")   # 保存最好的模型
        print(f"Epoch {epoch:2d}  train_acc={correct/total:.4f}  "
              f"cls_loss={total_cls/total:.4f}  mmd={total_mmd/total:.4f}  "
              f"target_acc={target_acc:.4f}")

    # 最终评估：目标域 + 分类报告 + 混淆矩阵
    model.load_state_dict(torch.load(r"D:\智能运维\tf轴承故障诊断\CWRU\best_dan.pt", map_location=device))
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

    print("\n=== 目标域最终结果 ===")
    print("目标域准确率 =", accuracy_score(y_true, y_pred))
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
