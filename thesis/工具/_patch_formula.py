# -*- coding: utf-8 -*-
"""简化公式文本 + 重新导出"""
import os
import re
import shutil
import subprocess
import sys

P = r"D:\智能运维\tf轴承故障诊断\thesis\工具\draw_visio_rich.ps1"
s = open(P, encoding="utf-8").read()

old = "'Â = Σ n_c r̄_c / Σ n_c'"
new = "'Â = Σ n·r / Σ n'"
if old in s:
    s = s.replace(old, new)
    open(P, "w", encoding="utf-8").write(s)
    print("公式已简化")
else:
    # 宽松匹配
    m = re.search(r"'Â = Σ[^']*'", s)
    if m:
        s = s.replace(m.group(0), new)
        open(P, "w", encoding="utf-8").write(s)
        print("公式已简化（宽松匹配）")
    else:
        print("未匹配到公式文本")
