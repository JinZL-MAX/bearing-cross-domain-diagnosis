# -*- coding: utf-8 -*-
# 画 λ 消融实验的折线图
import matplotlib.pyplot as plt

# 中文字体（Windows 上让中文正常显示）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 数据：λ 和对应的目标域准确率（多层 MMD 版本）
lams = [0, 0.01, 0.05, 0.1, 0.5, 1.0, 1.5]
accs = [99.24, 98.61, 98.95, 99.07, 99.32, 99.62, 99.53]

# 画折线图：用"等距下标"当 x（因为 λ 间隔不均匀，直接当 x 会让图失真）
plt.figure(figsize=(8, 5))
plt.plot(range(len(lams)), accs, marker='o', color='#1f77b4',
         linewidth=2, markersize=7)

# x 轴刻度：把下标换成 λ 值
plt.xticks(range(len(lams)), [str(l) for l in lams])

# 轴标签 + 标题
plt.xlabel('λ（MMD 权重）')
plt.ylabel('目标域准确率（%）')
plt.title('MMD 权重 λ 对目标域准确率的影响（多层 MMD）')

# 网格（虚线、半透明）
plt.grid(True, linestyle='--', alpha=0.5)

# 收紧 y 轴范围，让趋势更明显
plt.ylim(98.0, 100.0)

# 标注最优点（红色箭头指过去）
plt.annotate('最优 λ=1.0\n准确率 99.62%',
             xy=(5, 99.62), xytext=(3, 98.8),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=11, color='red')

plt.tight_layout()
plt.savefig(r"D:\智能运维\tf轴承故障诊断\weekly\images\ablation_lambda.png", dpi=150, bbox_inches='tight')
plt.show()
print("已保存 weekly/images/ablation_lambda.png")
