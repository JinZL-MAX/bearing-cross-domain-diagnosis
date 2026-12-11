"""按已提交的实验日志和轴承名单，生成小论文表 5、表 9 的核对清单。"""

import ast
import codecs
import re
from fractions import Fraction
from pathlib import Path
from statistics import mean


EXPERIMENTS = Path(__file__).resolve().parent
PADERBORN = EXPERIMENTS.parent
CLASSES = ("健康", "内圈", "外圈")
TABLE5_SCRIPT = "_splitD_2x2b.py"
TABLE5_LOG = "u_D_2x2bal.log"
LOBO_LOG = "u_lobo_full.log"


def read_log(filename):
    raw = (PADERBORN / filename).read_bytes()
    encoding = (
        "utf-16"
        if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        else "utf-8-sig"
    )
    return raw.decode(encoding).replace("\r\n", "\n")


def read_constants(filename, *names):
    module = ast.parse((EXPERIMENTS / filename).read_text(encoding="utf-8-sig"))
    values = {}
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                values[name] = ast.literal_eval(node.value)
    return [values[name] for name in names]


def md_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def percent(value):
    return f"{float(value * 100):.2f}%"


def table5():
    log = read_log(TABLE5_LOG)
    trials = re.findall(
        r"^\s*split=([AD])\s+input=(time|env)\s+seed=(\d+)\s+"
        r"源验证=\d+\.\d+\s+目标域=(\d+\.\d+)$", log, re.M,
    )
    expected = {("A", "time"), ("A", "env"), ("D", "time"), ("D", "env")}
    if (
        len(trials) != len(expected)
        or {(split, kind) for split, kind, _, _ in trials} != expected
        or len({seed for _, _, seed, _ in trials}) != 1
    ):
        raise ValueError(f"{TABLE5_LOG} 应含同一种子的 A/D × 两种输入共四条结果")
    scores = {(split, kind): Fraction(score) for split, kind, _, score in trials}
    rows = []
    for kind, label in (("time", "时域波形"), ("env", "包络阶次谱")):
        a, d = scores["A", kind], scores["D", kind]
        reported = re.search(
            rf"^{label}\s+\d+\.\d+%\s+\d+\.\d+%\s+([+-]\d+\.\d+)$", log, re.M
        )
        if reported is None:
            raise ValueError(f"{TABLE5_LOG} 缺少 {label} 的汇总行")
        difference = float((d - a) * 100)
        rows.append([label, percent(a), percent(d), reported[1], f"{difference:+.2f}"])
    return trials[0][2], md_table(
        ["输入", "划分 A", "划分 D", "日志变化（百分点）", "按显示值相减（百分点）"], rows
    )


def read_lobo_folds():
    log = read_log(LOBO_LOG)
    folds = {}
    for bearing, label, size, *counts in re.findall(
        r"^\s*fold\s+\d+/\d+\s+(\w+)\((健康|内圈|外圈)\).*?"
        r"\[(\d+) 样本\]\s+预测分布:\s*健康(\d+)\s+内圈(\d+)\s+外圈(\d+)$",
        log, re.M,
    ):
        label_id = CLASSES.index(label)
        n = int(size)
        predictions = list(map(int, counts))
        if bearing in folds or not n or sum(predictions) != n:
            raise ValueError(f"{LOBO_LOG} 的 {bearing} 折重复或样本数不一致")
        folds[bearing] = (label_id, n, predictions[label_id])
    summary = re.search(r"折数:\s*(\d+)\s+种子:\s*\[([^\]]+)\]\s+epochs:\s*(\d+)", log)
    (expected,) = read_constants("_lobo_exp.py", "ALL28")
    if (
        summary is None
        or int(summary[1]) != len(folds)
        or {bearing: data[0] for bearing, data in folds.items()} != expected
    ):
        raise ValueError(f"{LOBO_LOG} 的折数或轴承标签与训练脚本不一致")
    return folds, summary[2], summary[3]


def observed_scores(log, prefix, filename):
    rows = re.findall(
        rf"^\s*{prefix}\s+seed=(\d+)\s+源验证=\d+\.\d+\s+目标域=(\d+\.\d+)$",
        log, re.M,
    )
    if sorted(seed for seed, _ in rows) != ["0", "1", "2"]:
        raise ValueError(f"{filename} 应含种子 0、1、2 各一条平衡采样基线")
    return [Fraction(score) for _, score in sorted(rows)]


def table9(folds, target_b, target_d):
    log_b = "u_B29_methods.log"
    log_d = "u_D_methods.log"
    # B 的日志末尾另有一次对调轴承的实验，不计入原划分 B。
    original_b = read_log(log_b).split("\n[划分B 29套·健康类对调]", 1)[0]
    rows = []
    for split, target, scores in (
        ("B", target_b, observed_scores(original_b, r"env\s+bal", log_b)),
        ("D", target_d, observed_scores(read_log(log_d), r"\[bal\]", log_d)),
    ):
        groups = [[] for _ in CLASSES]
        for bearing, label in target.items():
            fold_label, size, correct = folds[bearing]
            if fold_label != label:
                raise ValueError(f"划分 {split} 和 LOBO 对 {bearing} 的类别标注不同")
            groups[label].append((size, correct))

        class_sizes = [sum(size for size, _ in group) for group in groups]
        class_recalls = [
            mean(Fraction(correct, size) for size, correct in group) for group in groups
        ]
        weighted_recalls = sum(size * recall for size, recall in zip(class_sizes, class_recalls))
        estimate = weighted_recalls / sum(class_sizes)
        observed = mean(scores)
        error = float(abs(estimate - observed) * 100)
        rows.append([
            split, str(len(target)), " / ".join(map(str, class_sizes)), percent(estimate),
            " / ".join(map(percent, scores)), percent(observed), f"{error:.2f}",
        ])
    return md_table(
        ["划分", "目标轴承数", "各类窗口数", "LOBO 估计", "实测种子 0 / 1 / 2",
         "实测均值", "绝对差（百分点）"],
        rows,
    )


def report():
    seed, results5 = table5()
    source_d, target_d, source_conditions, target_condition = read_constants(
        TABLE5_SCRIPT, "SRC3", "TGT3", "SRC_CONDS", "TGT_COND"
    )
    source_b, target_b = read_constants("_splitB_new.py", "SRC_B", "TGT_B")
    if (source_d, target_d) != tuple(read_constants("_splitD_methods.py", "SRC3", "TGT3")):
        raise ValueError("表 5 和表 9 对划分 D 的轴承名单不一致")
    folds, lobo_seeds, epochs = read_lobo_folds()
    lobo_labels = {bearing: label for bearing, (label, _, _) in folds.items()}
    splits = [("B", source_b, target_b), ("D", source_d, target_d)]
    for split, source, target in splits:
        if source.keys() & target.keys() or (source | target) != lobo_labels:
            raise ValueError(f"划分 {split} 的源域/目标域应是 LOBO 轴承池的无重叠划分")
    roster = md_table(
        ["划分", "源域轴承", "目标域轴承"],
        [[name, "、".join(source), "、".join(target)] for name, source, target in splits],
    )
    average = mean(Fraction(correct, size) for _, size, correct in folds.values())
    return f"""# Paderborn 小论文表 5 和表 9 核对清单

在仓库根目录运行以下命令，可用已有日志重新生成本页。

```sh
python "Paderborn/_实验/audit_paper_tables.py" > Paderborn/paper_tables_audit.md
```

## 表 5 同一随机种子下的 A 与 D 划分

来源为 [A/D 实验脚本](_实验/{TABLE5_SCRIPT}) 和 [平衡采样日志]({TABLE5_LOG})。
四组都是种子 {seed}、类别平衡采样。源工况为 `{'、'.join(source_conditions)}`，
目标工况为 `{target_condition}`。源域第 1–16 次测量训练、第 17–20 次验证，
目标工况使用全部 20 次测量测试。

{results5}

时域的日志汇总差值与按两位小数准确率相减的结果相差 0.01 个百分点。
日志没有保存此处完整精度的准确率，表中保留两种口径供核对。
划分 A 的训练和测试均覆盖 {len(folds)} 套轴承。划分 D 的训练和测试分别覆盖
{len(source_d)} 和 {len(target_d)} 套互不相交的轴承。训练轴承池和测试轴承池
同时变化，因此这些差值用于描述两种划分下的表现。

## 表 9 基于已测轴承的划分难度估计

来源为 [LOBO 脚本](_实验/_lobo_exp.py)、[LOBO 日志]({LOBO_LOG})、
[B 划分脚本](_实验/_splitB_new.py)、[B 基线日志](u_B29_methods.log)、
[D 基线脚本](_实验/_splitD_methods.py) 和 [D 基线日志](u_D_methods.log)。
原日志开头的“28 套”是旧提示，按逐折记录核对共 {len(folds)} 折。
训练种子为 {lobo_seeds}，每折 {epochs} 轮，使用类别平衡采样和谱域增强。
折间等权平均召回率为 {percent(average)}。

逐折以正确预测窗口数除以该轴承测试窗口数得到召回率。对每个划分，
先对各类别的目标轴承等权平均，再按该类的目标窗口数加权。窗口数按
健康／内圈／外圈顺序列出，绝对差由四舍五入前的估计值与实测均值计算。

{table9(folds, target_b, target_d)}

实测值为各划分使用类别平衡采样的三个种子的均值。B 的健康轴承对调实验单独记录。
LOBO 每折用其余 {len(folds)-1} 套轴承训练，估计使用了目标轴承已知标签下的留一召回率。
以上差值描述这两种既有划分的回顾性核对。

### B 和 D 的轴承名单

{roster}
"""


if __name__ == "__main__":
    print(report(), end="")
