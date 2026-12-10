# -*- coding: utf-8 -*-
# 画「跨采样率」λ 消融实验的折线图（源域12k -> 目标域48k）
import matplotlib.pyplot as plt

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 数据：λ 和对应的目标域(48k)准确率（%）
lams = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
accs = [26.02, 39.46, 43.55, 47.58, 61.32, 61.77, 46.12]

# 画折线图（λ 等间隔，直接用真实值当 x）
plt.figure(figsize=(8, 5))
plt.plot(lams, accs, marker='o', color='#1f77b4', linewidth=2, markersize=7)

# 轴标签 + 标题
plt.xlabel('λ（MMD 权重）')
plt.ylabel('目标域准确率（%）')
plt.title('MMD 权重 λ 对目标域(48k)准确率的影响（跨采样率）')

# 网格
plt.grid(True, linestyle='--', alpha=0.5)

# 收紧 y 轴，让"先升后降"更明显
plt.ylim(20, 70)

# 标注最优点（红色箭头）
plt.annotate('最优 λ=2.5\n准确率 61.77%',
             xy=(2.5, 61.77), xytext=(1.2, 50),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=11, color='red')

plt.tight_layout()
plt.savefig(r"D:\智能运维\tf轴承故障诊断\weekly\images\ablation_lambda_crossrate.png", dpi=150, bbox_inches='tight')
plt.show()
print("已保存 weekly/images/ablation_lambda_crossrate.png")