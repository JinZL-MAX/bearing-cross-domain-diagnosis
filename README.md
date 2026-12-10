# 跨域场景下滚动轴承故障诊断领域泛化方法研究

基于 Transformer 的滚动轴承跨域故障诊断与领域泛化实验代码。核心思路是把**包络阶次谱**（Hilbert 包络 + 阶次归一化）作为对转速与负载不敏感的表征，输入一维卷积切 patch 的 Transformer 编码器，在 Paderborn 与 CWRU 两个公开数据集上做跨工况、跨转速、跨损伤来源的严格划分实验。

## 核心结论

- 在**同轴承跨工况**（划分 A）下，包络阶次谱与时域波形差距不大；但在**不同轴承跨工况**（划分 B，测试轴承从未出现）下，时域模型性能显著下降，包络阶次谱的泛化优势才显现。
- 数据泄漏（同一测量序列的窗口同时落在训练集与测试集）会明显高估性能，本仓库的划分全部按**测量序号**隔离。

## 目录结构

```
.
├── Paderborn/                     Paderborn 数据集实验
│   ├── _数据工具/                 数据集下载、解析、加载器
│   ├── 跨工况/                    跨工况实验（基线 → 各种谱表示 → 严格划分）
│   ├── 跨转速/                    跨转速实验
│   ├── 跨机理/                    跨损伤机理实验
│   └── _实验/                     统一实验框架与消融（模型权重不入库）
├── CWRU/                          CWRU 数据集实验（12k / 48k、域泛化、DANN 等）
├── thesis/
│   ├── figures/                   论文插图（含 .drawio / .vsdx 可编辑源）
│   └── 工具/                      Markdown→Word 排版流水线、公式渲染、引用解析、作图脚本
├── weekly/                        周报
├── reading/                       论文精读笔记
├── 文献  tf+跨域/                  文献整理与 bib 条目
└── references.bib                 参考文献汇总
```

## 数据准备

两个数据集均为公开数据集，**未包含在本仓库中**，需自行下载后放到约定位置：

| 数据集 | 放置位置 | 说明 |
|---|---|---|
| Paderborn（KAT） | `Paderborn/Paderborn_DATASET/` | 按轴承型号分文件夹（K001/K002/KA01…），每个 `.mat` 含 256001 点振动信号 |
| CWRU | `CWRU/CWRU_DATASET/` | 12k 驱动端/风扇端、48k 驱动端、正常基线 |

- Paderborn：<https://mb.uni-paderborn.de/kat/datacenter>（Bearing Data Center）
- CWRU：<https://engineering.case.edu/bearingdatacenter>

数据集路径在各加载器中是绝对路径常量（如 `Paderborn/_数据工具/paderborn_loader.py` 的 `DATA_DIR`），换机器后修改该常量即可。

## 环境

```bash
pip install numpy scipy torch pandas matplotlib
```

排版流水线额外需要 `python-docx`；公式渲染需要 matplotlib 的 mathtext。

## 复现顺序

单组实验（以跨工况为例）：

```bash
cd Paderborn/跨工况
python 02_阶次谱与包络阶次谱.py
```

实验脚本会在 `Paderborn/_实验/_cache/` 生成 `.npz` 特征缓存（已被 git 忽略），首次运行较慢，之后直接复用。

排版流水线：

```bash
cd thesis
python 工具/_resolve_cites.py        # {{cite:key}} → [n]
python 工具/_md2docx.py              # Markdown → docx
python 工具/_prerender_equations.py  # 公式 PNG
python 工具/_restore_math2.py        # 回填 OMML 公式
python 工具/_replace_img.py          # 换图
python 工具/_audit_final.py          # 全文审计
```

## 关于未入库的内容

以下内容被 `.gitignore` 排除：

- 原始数据集 `.mat`（21 GB）与特征缓存 `.npz`（12.6 GB）
- 模型权重 `*.pt`
- 学位论文与小论文的正文（论文尚未发表，暂不公开）
- 文献原文 PDF（版权原因）
- 本地凭据（Zotero API 密钥等）

## 许可证

代码部分采用 MIT 许可证。论文插图与文字内容的版权归作者所有。
