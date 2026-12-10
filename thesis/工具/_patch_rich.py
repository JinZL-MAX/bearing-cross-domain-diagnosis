# -*- coding: utf-8 -*-
"""修补 draw_visio_rich.ps1"""
P = r"D:\智能运维\tf轴承故障诊断\thesis\工具\draw_visio_rich.ps1"
s = open(P, encoding="utf-8").read()

FIX = [
    # ① 向量图标固定高度
    ("$hh = 3 + 8 * [math]::Abs([math]::Sin($k * 1.1)) + (if ($k -eq 2) { 0 } else { 0 })",
     "$heights = @(4,7,11,6,9,5,10,7,4,8,6,9,5,7,4,6); $hh = $heights[$k]"),
    # ① 箭头方向
    ("New-Arrow -page $page -x1 ($xv - 12 + 34) -y1 139.2 -x2 $xv -y2 139.2",
     "New-Arrow -page $page -x1 141 -y1 139.2 -x2 ($xv - 1) -y2 139.2"),
    # ② Transformer 文字靠上
    ("-fill 'RGB(255,230,204)' -line 'RGB(215,155,0)' -fontSize 8\nSet-C $tb 'Rounding' '2 mm'",
     "-fill 'RGB(255,230,204)' -line 'RGB(215,155,0)' -fontSize 8 -vAlign 0\nSet-C $tb 'Rounding' '2 mm'\nSet-C $tb 'TopMargin' '1.2 mm'"),
    # ② 注意力图标移入框内
    ("for ($k = 0; $k -lt 5; $k++) { $ac += ,@((88 + $k * 2.4), (100.5)) }",
     "for ($k = 0; $k -lt 5; $k++) { $ac += ,@((62 + $k * 6.0), (97.5)) }"),
    # 波浪号
    ("第 17~20 次测量", "第 17–20 次测量"),
    # 标签
    ("'29 折召回率 r_b'", "'29 折召回率'"),
    # 公式框分三行
    ("-lines @('划分性能预测  Â = Σ n_c·r̄_c / Σ n_c', '以 LOBO 加权召回预估任意划分')",
     "-lines @('划分性能预测', 'Â = Σ n_c r̄_c / Σ n_c', '以 LOBO 加权召回预估任意划分')"),
]

n = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new)
        n += 1
        print(f"  OK  {old[:46]}")
    else:
        print(f"  未匹配  {old[:46]}")

open(P, "w", encoding="utf-8").write(s)
print(f"\n{ n }/{len(FIX)} 处已修补")
