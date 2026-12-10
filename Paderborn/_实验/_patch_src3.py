# -*- coding: utf-8 -*-
"""把三个实验脚本的划分 B 源域补上 KI16（12 -> 13 套）"""
import os

D = r"D:\智能运维\tf轴承故障诊断\Paderborn\_实验"
OLD = ('SRC3 = {"K001": 0, "K002": 0, "K003": 0, "KI01": 1, "KI03": 1, "KI04": 1,\n'
       '        "KI14": 1, "KA01": 2, "KA03": 2, "KA05": 2, "KA04": 2, "KA15": 2}')
NEW = ('SRC3 = {"K001": 0, "K002": 0, "K003": 0, "KI01": 1, "KI03": 1, "KI04": 1,\n'
       '        "KI14": 1, "KI16": 1, "KA01": 2, "KA03": 2, "KA05": 2, "KA04": 2, "KA15": 2}')

FILES = ["_amp_exp.py", "_phase_fusion2.py", "_overlap_exp.py", "_blca2_exp.py",
         "_phase_exp.py", "_phase_fusion.py", "_swapAB_exp.py"]

for f in FILES:
    p = os.path.join(D, f)
    if not os.path.exists(p):
        print(f"  {f}: 不存在，跳过")
        continue
    s = open(p, encoding="utf-8").read()
    if '"KI16"' in s:
        print(f"  {f}: 已含 KI16，跳过")
        continue
    if OLD in s:
        s = s.replace(OLD, NEW)
        open(p, "w", encoding="utf-8").write(s)
        print(f"  {f}: 已补 KI16")
    else:
        print(f"  {f}: 未匹配到 SRC3 定义，需手工处理")

print("\n验证：")
for f in FILES:
    p = os.path.join(D, f)
    if os.path.exists(p):
        s = open(p, encoding="utf-8").read()
        print(f"  {f}: KI16={'有' if chr(34)+'KI16'+chr(34) in s else '无'}")
