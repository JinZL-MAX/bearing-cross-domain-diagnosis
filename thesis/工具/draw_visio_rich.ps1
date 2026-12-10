# 图2 框架图（丰富版）：7 个真实缩略图 + 矢量图标 + 神经网络图标
$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }
$DIR = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
$TH  = Join-Path $DIR '_thumbs'
function MM([double]$v) { return $v / 25.4 }
$NL = [char]10

$app = [Runtime.InteropServices.Marshal]::GetActiveObject('Visio.Application')
try { $app.AlertResponse = 1 } catch { }
try { if ($app.ActiveDocument) { $app.ActiveDocument.Close() } } catch { }
$doc = $app.Documents.Add('')
$page = $doc.Pages.Item(1)

function Set-C {
    param($shape, [string]$cell, [string]$formula)
    for ($i = 0; $i -lt 12; $i++) {
        try { $shape.CellsU($cell).FormulaU = $formula; return }
        catch { Start-Sleep -Milliseconds (120 + 120 * $i) }
    }
    throw "Set-C 失败: $cell"
}

Set-C $page.PageSheet 'PageWidth'  '200 mm'
Set-C $page.PageSheet 'PageHeight' '160 mm'
foreach ($k in 'Left','Right','Top','Bottom') { Set-C $page.PageSheet ("Page${k}"+'Margin') '4 mm' }

# 白色底衬
$bg = $page.DrawRectangle((MM 0), (MM 0), (MM 200), (MM 160))
Set-C $bg 'FillPattern' '1'; Set-C $bg 'FillForegnd' 'RGB(255,255,255)'; Set-C $bg 'LinePattern' '0'
try { $bg.SendToBack() } catch { }

function New-Box {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h,
          [string[]]$lines, [string]$fill, [string]$line,
          [double]$fontSize = 8.5, [bool]$bold = $false, [double]$rounding = 2,
          [bool]$dashed = $false, [int]$hAlign = 1, [int]$vAlign = 1,
          [int]$lineWeight = 1, [string]$fontColor = 'RGB(38,38,38)')
    $s = $page.DrawRectangle((MM $x), (MM $y), (MM ($x + $w)), (MM ($y + $h)))
    Set-C $s 'FillPattern' '1'; Set-C $s 'FillForegnd' $fill
    Set-C $s 'LineColor' $line; Set-C $s 'LineWeight' "$lineWeight pt"
    Set-C $s 'Rounding' "$rounding mm"
    if ($dashed) { Set-C $s 'LinePattern' '2' } else { Set-C $s 'LinePattern' '1' }
    foreach ($m in @('Left','Right','Top','Bottom')) { Set-C $s "${m}Margin" '0.8 mm' }
    Set-C $s 'Para.HorzAlign' "$hAlign"; Set-C $s 'VerticalAlign' "$vAlign"
    $s.Text = [string]::Join($NL, $lines)
    Set-C $s 'Char.Font' '"宋体"'; Set-C $s 'Char.Size' "$fontSize pt"
    Set-C $s 'Char.Color' $fontColor
    if ($bold) { Set-C $s 'Char.Style' '1' } else { Set-C $s 'Char.Style' '0' }
    return $s
}

function New-Text {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h, [string[]]$lines,
          [double]$fontSize = 8, [bool]$bold = $false, [int]$hAlign = 1,
          [string]$color = 'RGB(60,60,60)')
    $s = $page.DrawRectangle((MM $x), (MM $y), (MM ($x + $w)), (MM ($y + $h)))
    Set-C $s 'FillPattern' '0'; Set-C $s 'LinePattern' '0'
    Set-C $s 'Para.HorzAlign' "$hAlign"; Set-C $s 'VerticalAlign' '1'
    foreach ($m in @('Left','Right','Top','Bottom')) { Set-C $s "${m}Margin" '0 mm' }
    $s.Text = [string]::Join($NL, $lines)
    Set-C $s 'Char.Font' '"宋体"'; Set-C $s 'Char.Size' "$fontSize pt"
    Set-C $s 'Char.Color' $color
    if ($bold) { Set-C $s 'Char.Style' '1' } else { Set-C $s 'Char.Style' '0' }
    return $s
}

function New-Pic {
    param($page, [string]$file, [double]$x, [double]$y, [double]$w, [double]$h)
    $p = $page.Import($file)
    Set-C $p 'LockAspect' '0'
    Set-C $p 'Width'  "$w mm"
    Set-C $p 'Height' "$h mm"
    Set-C $p 'PinX'   ("{0} mm" -f ($x + $w / 2))
    Set-C $p 'PinY'   ("{0} mm" -f ($y + $h / 2))
    Set-C $p 'LinePattern' '0'
    return $p
}

function New-Arrow {
    param($page, [double]$x1, [double]$y1, [double]$x2, [double]$y2, [double]$weight = 1.2)
    $l = $page.DrawLine((MM $x1), (MM $y1), (MM $x2), (MM $y2))
    Set-C $l 'LineColor' 'RGB(64,64,64)'; Set-C $l 'LineWeight' "$weight pt"
    Set-C $l 'EndArrow' '4'; Set-C $l 'EndArrowSize' '1'
    return $l
}

function New-Circle {
    param($page, [double]$cx, [double]$cy, [double]$d, [string]$fill, [string]$line)
    $s = $page.DrawOval((MM ($cx - $d / 2)), (MM ($cy - $d / 2)), (MM ($cx + $d / 2)), (MM ($cy + $d / 2)))
    Set-C $s 'FillPattern' '1'; Set-C $s 'FillForegnd' $fill
    Set-C $s 'LineColor' $line; Set-C $s 'LineWeight' '1 pt'
    return $s
}

# ================= 页面参数 =================
$Z1 = 126; $Z2 = 86; $Z3 = 46; $ZH = 30
$ZX = 10;  $ZW = 180

# ================= ① 表示 =================
$z1box = New-Box -page $page -x $ZX -y $Z1 -w $ZW -h $ZH -lines @('① 表示　式 (2)-(6)') `
    -fill 'RGB(240,246,252)' -line 'RGB(108,142,191)' -fontSize 10 -bold $true `
    -rounding 3 -dashed $true -hAlign 0 -vAlign 0
Set-C $z1box 'TopMargin' '1.5 mm'; Set-C $z1box 'LeftMargin' '3 mm'

$W1 = 34; $G1 = 12; $X1 = 14
$items1 = @(
    @{ f = 'th_wave.png';  t = @('原始振动信号', '8192 点，64 kHz') },
    @{ f = 'th_env.png';   t = @('Hilbert 包络', '去除共振载波') },
    @{ f = 'th_order.png'; t = @('包络阶次谱', '0~20 阶，256 点') }
)
$i = 0
foreach ($it in $items1) {
    $x = $X1 + $i * ($W1 + $G1)
    New-Pic -page $page -file (Join-Path $TH $it.f) -x $x -y 133.5 -w $W1 -h 11.5 | Out-Null
    New-Text -page $page -x $x -y 128.5 -w $W1 -h 4.5 -lines $it.t -fontSize 7.5 | Out-Null
    if ($i -lt 2) { New-Arrow -page $page -x1 ($x + $W1) -y1 139.2 -x2 ($x + $W1 + $G1) -y2 139.2 | Out-Null }
    $i++
}
# 第四个：向量图标（16 根小竖条）
$xv = $X1 + 3 * ($W1 + $G1)
for ($k = 0; $k -lt 16; $k++) {
    $heights = @(4,7,11,6,9,5,10,7,4,8,6,9,5,7,4,6); $hh = $heights[$k]
    $bar = $page.DrawRectangle((MM ($xv + $k * 2.1)), (MM 136.5), (MM ($xv + $k * 2.1 + 1.5)), (MM (136.5 + $hh)))
    Set-C $bar 'FillPattern' '1'; Set-C $bar 'FillForegnd' 'RGB(112,48,160)'; Set-C $bar 'LinePattern' '0'
}
New-Arrow -page $page -x1 141 -y1 139.2 -x2 ($xv - 1) -y2 139.2 | Out-Null
New-Text -page $page -x $xv -y 128.5 -w 34 -h 4.5 -lines @('L2 归一化向量', '256 维') -fontSize 7.5 | Out-Null
L '① 表示 完成'

# ================= ② 网络 =================
$z2box = New-Box -page $page -x $ZX -y $Z2 -w $ZW -h $ZH -lines @('② 网络　式 (7)-(8)') `
    -fill 'RGB(255,247,236)' -line 'RGB(215,155,0)' -fontSize 10 -bold $true `
    -rounding 3 -dashed $true -hAlign 0 -vAlign 0
Set-C $z2box 'TopMargin' '1.5 mm'; Set-C $z2box 'LeftMargin' '3 mm'

New-Pic -page $page -file (Join-Path $TH 'th_patch.png') -x 14 -y 95 -w 26 -h 15 | Out-Null
New-Text -page $page -x 14 -y 89.5 -w 26 -h 4.5 -lines @('patch 嵌入', '32 × 128') -fontSize 7.5 | Out-Null

# ⊕
$p1 = New-Text -page $page -x 41 -y 99 -w 8 -h 8 -lines @('⊕') -fontSize 15 -color 'RGB(64,64,64)'
New-Arrow -page $page -x1 40 -y1 102.5 -x2 41 -y2 102.5 | Out-Null

# Transformer 块
$tb = New-Box -page $page -x 50 -y 94 -w 44 -h 17 `
    -lines @('Transformer 编码器 × 2', '4 头自注意力', '前馈 256') `
    -fill 'RGB(255,230,204)' -line 'RGB(215,155,0)' -fontSize 8 -vAlign 0
Set-C $tb 'Rounding' '2 mm'
Set-C $tb 'TopMargin' '1.2 mm'
New-Arrow -page $page -x1 49 -y1 102.5 -x2 50 -y2 102.5 | Out-Null

# 注意力小图标（5 点连线）
$ac = @()
for ($k = 0; $k -lt 5; $k++) { $ac += ,@((62 + $k * 6.0), (97.5)) }
for ($a = 0; $a -lt 5; $a++) {
    for ($b = $a + 1; $b -lt 5; $b++) {
        $ln = $page.DrawLine((MM $ac[$a][0]), (MM $ac[$a][1]), (MM $ac[$b][0]), (MM $ac[$b][1]))
        Set-C $ln 'LineColor' 'RGB(200,120,40)'; Set-C $ln 'LineWeight' '0.4 pt'
    }
}
for ($k = 0; $k -lt 5; $k++) {
    New-Circle -page $page -cx $ac[$k][0] -cy $ac[$k][1] -d 1.6 -fill 'RGB(255,200,120)' -line 'RGB(180,110,20)' | Out-Null
}

New-Arrow -page $page -x1 94 -y1 102.5 -x2 97 -y2 102.5 | Out-Null
$p2 = New-Text -page $page -x 97 -y 99 -w 8 -h 8 -lines @('⊕') -fontSize 15 -color 'RGB(64,64,64)'
New-Arrow -page $page -x1 105 -y1 102.5 -x2 108 -y2 102.5 | Out-Null

New-Pic -page $page -file (Join-Path $TH 'th_token.png') -x 108 -y 95 -w 26 -h 15 | Out-Null
New-Text -page $page -x 108 -y 89.5 -w 26 -h 4.5 -lines @('token 序列', '33 × 128') -fontSize 7.5 | Out-Null

New-Arrow -page $page -x1 134 -y1 102.5 -x2 138 -y2 102.5 | Out-Null

# LN -> FC -> 三个输出节点
$fc = New-Box -page $page -x 138 -y 97 -w 16 -h 11 -lines @('LN', 'FC') `
    -fill 'RGB(255,230,204)' -line 'RGB(215,155,0)' -fontSize 8
$cls = New-Text -page $page -x 138 -y 87.5 -w 16 -h 8 -lines @('[CLS]') -fontSize 7.2 -color 'RGB(150,90,0)'
$clsY = @(106.0, 102.5, 99.0)
$clsN = @('健康', '内圈', '外圈')
for ($k = 0; $k -lt 3; $k++) {
    New-Arrow -page $page -x1 154 -y1 102.5 -x2 158.5 -y2 $clsY[$k] -weight 0.9 | Out-Null
    New-Circle -page $page -cx 160.5 -cy $clsY[$k] -d 3.6 -fill 'RGB(255,214,160)' -line 'RGB(200,120,20)' | Out-Null
    New-Text -page $page -x 163 -y ($clsY[$k] - 2) -w 14 -h 4 -lines @($clsN[$k]) -fontSize 7.5 -hAlign 0 | Out-Null
}
L '② 网络 完成'

# ================= ③ 评估 =================
$z3box = New-Box -page $page -x $ZX -y $Z3 -w $ZW -h $ZH -lines @('③ 评估　式 (9)-(10)') `
    -fill 'RGB(242,249,239)' -line 'RGB(130,179,102)' -fontSize 10 -bold $true `
    -rounding 3 -dashed $true -hAlign 0 -vAlign 0
Set-C $z3box 'TopMargin' '1.5 mm'; Set-C $z3box 'LeftMargin' '3 mm'

New-Pic -page $page -file (Join-Path $TH 'th_ring.png') -x 16 -y 53 -w 17 -h 17 | Out-Null
New-Text -page $page -x 15 -y 48.6 -w 19 -h 4 -lines @('留一轴承验证') -fontSize 7.5 | Out-Null
New-Arrow -page $page -x1 34 -y1 61.5 -x2 40 -y2 61.5 | Out-Null

New-Pic -page $page -file (Join-Path $TH 'th_lobo.png') -x 40 -y 55 -w 40 -h 13 | Out-Null
New-Text -page $page -x 40 -y 48.6 -w 40 -h 6 -lines @('29 折召回率', '（均值 71.64%，标准差 36.67）') -fontSize 7.2 | Out-Null
New-Arrow -page $page -x1 81 -y1 61.5 -x2 87 -y2 61.5 | Out-Null

$fb = New-Box -page $page -x 87 -y 55 -w 46 -h 13 `
    -lines @('划分性能预测', 'Â = Σ n·r / Σ n', '以 LOBO 加权召回预估任意划分') `
    -fill 'RGB(255,255,255)' -line 'RGB(130,179,102)' -fontSize 8
New-Arrow -page $page -x1 134 -y1 61.5 -x2 140 -y2 61.5 | Out-Null

New-Box -page $page -x 140 -y 53 -w 46 -h 17 `
    -lines @('事前预估划分难易', '误差 0.42 / 1.75 个百分点', '避免误判方法优劣') `
    -fill 'RGB(213,232,212)' -line 'RGB(130,179,102)' -fontSize 8 | Out-Null
L '③ 评估 完成'

# ================= 训练策略条 =================
$tband = New-Box -page $page -x $ZX -y 14 -w $ZW -h 18 `
    -lines @('训练策略：类别平衡采样（每批每类 2 套轴承 × 16 个窗口）  ＋  谱域增强（加性噪声、幅值缩放）', '模型选择仅用源域第 17–20 次测量；目标域数据在训练与选择阶段均不可见') `
    -fill 'RGB(242,242,242)' -line 'RGB(166,166,166)' -fontSize 8 -rounding 2
L '训练条 完成'

# ================= 竖向箭头 =================
$midX = $ZX + $ZW / 2
New-Arrow -page $page -x1 $midX -y1 $Z1 -x2 $midX -y2 ($Z2 + $ZH) -weight 1.6 | Out-Null
New-Arrow -page $page -x1 $midX -y1 $Z2 -x2 $midX -y2 ($Z3 + $ZH) -weight 1.6 | Out-Null
New-Arrow -page $page -x1 $midX -y1 $Z3 -x2 $midX -y2 32 -weight 1.6 | Out-Null

# ================= 保存与导出 =================
$vsdx = Join-Path $DIR '图2_框架图.vsdx'
if (Test-Path $vsdx) { Remove-Item $vsdx -Force }
$doc.SaveAs($vsdx)
L 'VSDX 已保存'

$app.Settings.SetRasterExportResolution(1, 300, 300)
$app.Settings.RasterExportQuality = 100
Start-Sleep -Milliseconds 600
$png = Join-Path $DIR '图2_框架图.png'
if (Test-Path $png) { Remove-Item $png -Force }
$page.Export($png)
$b = [System.IO.File]::ReadAllBytes($png)
$w = [int]$b[16]*16777216 + [int]$b[17]*65536 + [int]$b[18]*256 + [int]$b[19]
$h = [int]$b[20]*16777216 + [int]$b[21]*65536 + [int]$b[22]*256 + [int]$b[23]
L ("PNG: {0} x {1} px, {2} KB" -f $w, $h, [math]::Round($b.Length/1KB, 0))
$svg = Join-Path $DIR '图2_框架图.svg'
if (Test-Path $svg) { Remove-Item $svg -Force }
$page.Export($svg)
L 'DONE'
