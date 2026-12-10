# -*- coding: utf-8 -*-
"""
解析 {{cite:key}} 占位符：
  1. 按全文首次出现顺序编号
  2. 替换为 [n] / [n,m] / [n-m]
  3. 生成 GB/T 7714 顺序编码制参考文献表
"""
import re
import sys

sys.path.insert(0, r"D:\智能运维\tf轴承故障诊断\thesis")
from _import_cnki import api, BASE as API_BASE

DIR = r"D:\智能运维\tf轴承故障诊断\thesis"
CHAPS = [(1, "ch01_绪论.md"), (2, "ch02_相关理论基础.md"), (3, "ch03_方法设计.md"),
         (4, "ch04_数据划分与评估.md"), (5, "ch05_实验与分析.md"), (6, "ch06_总结与展望.md")]

# 引用键 -> Zotero item key
KEYMAP = {
    # 中文
    "ding2026": "EQFLZQVJ", "hu2022": "B5A46SKS", "wen2020": "QF6TJTBH",
    "zhangxn2020": "2Z777ZNM", "huang2023": "BNEHXJRA", "shen2021": "EB99J527",
    "yu2020": "TM3L4Q9I", "kang2006": "PZK4CCAE", "kang2007": "WUCQ4BI7",
    "zhangxh2021": "CZER22PS", "zhangchao2024": "E995GU7L", "wangyn": "BYWMF83S",
    "luohl2022": "QSGYEC46", "liufei2022": "K2VNDBRA", "han2026": "9LKD7RM5",
    "xu2026": "E3ASSZ9D", "luo2026": "LGI32GAM", "guo2026": "QE2T4JUU",
    "li2026": "LFZB8SCT", "zhanghy2026": "N3BA3AFK", "fwl2026": "KBJR7IXF",
    "liyj2026": "SBZR2W5N", "hdy2026": "AQ82LQIS",
    # 英文
    "mcfadden1984": "M3D372NG", "borgwardt2006": "JG7PK6YF", "pan2010": "7KTUDLHV",
    "randall2011": "IPV9WUYG", "yan2014": "X4LWXBQT", "long2015": "83AL6U7L",
    "smith2015": "BIHXQ9QJ", "lessmeier2016": "8RRB8X92", "jia2016": "4JEKYDAX",
    "he2016": "RVBXTMUI", "ganin2016": "MTB3ITQ6", "vaswani2017": "UP39L3KT",
    "wang2021dg": "QUCKFSW9", "zhu2021": "XUJ6AITA", "guo2022": "HFVBJ832",
}


def load_items():
    items = []
    start = 0
    while True:
        b = api(f"{API_BASE}/items?limit=100&start={start}")
        if not b:
            break
        items += b
        start += 100
    return {x["data"]["key"]: x["data"] for x in items
            if x["data"].get("itemType") not in ("attachment", "note")}


def has_cjk(s):
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def fmt_authors(creators):
    names, zh = [], False
    for c in creators or []:
        if c.get("name"):
            names.append(c["name"])
            zh = zh or has_cjk(c["name"])
        else:
            ln, fn = c.get("lastName", ""), c.get("firstName", "")
            if has_cjk(ln):
                names.append(ln); zh = True
            else:
                ini = "".join(w[0].upper() for w in re.split(r"[\s.\-]+", fn) if w)
                names.append(f"{ln} {ini}".strip())
    if not names:
        return "佚名"
    if len(names) > 3:
        return ", ".join(names[:3]) + (", 等" if zh else ", et al")
    return ", ".join(names)


OVERRIDE = {
    "BYWMF83S": "王亚南, 刘韬, 王振亚, 等. 基于NTFE的变工况滚动轴承特征提取研究[J/OL]. "
                "振动、测试与诊断, 2026: 1-10.",
    "MTB3ITQ6": "Ganin Y, Ustinova E, Ajakan H, et al. Domain-Adversarial Training of Neural Networks[J]. "
                "Journal of Machine Learning Research, 2016, 17: 1-35.",
    "83AL6U7L": "Long M, Cao Y, Wang J, et al. Learning Transferable Features with Deep Adaptation Networks[C]// "
                "Proceedings of the 32nd International Conference on Machine Learning. 2015: 97-105.",
    "UP39L3KT": "Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need[C]// "
                "Advances in Neural Information Processing Systems. 2017: 5998-6008.",
}


def fmt_ref(d):
    if d.get("key") in OVERRIDE:
        return OVERRIDE[d["key"]]
    au = fmt_authors(d.get("creators"))
    ti = (d.get("title") or "").rstrip(".")
    jf = d.get("publicationTitle") or d.get("proceedingsTitle") or ""
    yr = (d.get("date") or "")[:4]
    vol, iss, pg = d.get("volume", ""), d.get("issue", ""), d.get("pages", "")
    t = d.get("itemType")
    if t == "journalArticle":
        s = f"{au}. {ti}[J]. {jf}, {yr}"
        if vol:
            s += f", {vol}"
        if iss:
            s += f"({iss})"
        if pg:
            s += f": {pg}"
        return s + "."
    if t == "conferencePaper":
        s = f"{au}. {ti}[C]// {jf}. {yr}"
        return s + (f": {pg}." if pg else ".")
    # preprint 等
    s = f"{au}. {ti}[R/OL]. {yr}"
    if d.get("DOI"):
        s += f". DOI: {d['DOI']}"
    return s + "."


def compress(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if j == i else (f"{nums[i]}-{nums[j]}" if j > i + 1 else f"{nums[i]},{nums[j]}"))
        i = j + 1
    return ",".join(out)


def main():
    items = load_items()
    texts = {}
    for c, fn in CHAPS:
        try:
            texts[c] = open(f"{DIR}\\{fn}", encoding="utf-8").read()
        except FileNotFoundError:
            pass

    # 按章节顺序扫描，首次出现即编号
    order, num = [], {}
    unknown = set()
    for c in sorted(texts):
        for m in re.finditer(r"\{\{cite:([^}]+)\}\}", texts[c]):
            for k in [x.strip() for x in m.group(1).split(",")]:
                if k not in num:
                    if k not in KEYMAP or KEYMAP[k] not in items:
                        unknown.add(k); continue
                    num[k] = len(order) + 1
                    order.append(k)

    print(f"引用文献 {len(order)} 篇" + (f"，未知键 {unknown}" if unknown else ""))

    for c in sorted(texts):
        def rep(m):
            ks = [x.strip() for x in m.group(1).split(",") if x.strip() in num]
            return f"[{compress([num[k] for k in ks])}]" if ks else ""
        texts[c] = re.sub(r"\{\{cite:([^}]+)\}\}", rep, texts[c])
        open(f"{DIR}\\{CHAPS[c-1][1]}", "w", encoding="utf-8").write(texts[c])

    # 参考文献表
    lines = ["# 参考文献", ""]
    for i, k in enumerate(order, 1):
        lines.append(f"[{i}] {fmt_ref(items[KEYMAP[k]])}")
    open(f"{DIR}\\ch07_参考文献.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("已生成 ch07_参考文献.md")
    for l in lines[2:]:
        print(" ", l[:110])


if __name__ == "__main__":
    main()
