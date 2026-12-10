# 图2(a) 方法框架 + 图2(b) 评估协议 —— 拆分成两张
$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }
$DIR = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
$TH  = Join-Path $DIR '_thumbs'
function MM([double]$v) { return $v / 25.4 }
$NL = [char]10

$app = [Runtime.InteropServices.Marshal]::GetActiveObject('Visio.Application')
try { $app.AlertResponse = 1 } catch { }

function Set-C {
    param($shape, [string]$cell, [string]$formula)
    for ($i = 0; $i -lt 12; $i++) {
        try { $shape.CellsU($cell).FormulaU = $formula; return }
        catch { Start-Sleep -Milliseconds (120 + 120 * $i) }
    }
    throw "Set-C 失败: $cell"
}
function New-Box {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h, [string[]]$lines,
          [string]$fill, [string]$line, [double]$fontSize = 8.5, [bool]$bold = $false,
          [double]$rounding = 2, [bool]$dashed = $false, [int]$hAlign = 1, [int]$vAlign = 1)
    $s = $page.DrawRectangle((MM $x), (MM $y), (MM ($x + $w)), (MM ($y + $h)))
    Set-C $s 'FillPattern' '1'; Set-C $s 'FillForegnd' $fill
    Set-C $s 'LineColor' $line; Set-C $s 'LineWeight' '1.25 pt'
    Set-C $s 'Rounding' "$rounding mm"
    if ($dashed) { Set-C $s 'LinePattern' '2' } else { Set-C $s 'LinePattern' '1' }
    foreach ($m in @('Left','Right','Top','Bottom')) { Set-C $s "${m}Margin" '0.8 mm' }
    Set-C $s 'Para.HorzAlign' "$hAlign"; Set-C $s 'VerticalAlign' "$vAlign"
    $s.Text = [string]::Join($NL, $lines)
    Set-C $s 'Char.Font' '"宋体"'; Set-C $s 'Char.Size' "$fontSize pt"
    Set-C $s 'Char.Color' 'RGB(38,38,38)'
    if ($bold) { Set-C $s 'Char.Style' '1' } else { Set-C $s 'Char.Style' '0' }
    return $s
}
function New-Text {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h, [string[]]$lines,
          [double]$fontSize = 8, [bool]$bold = $false, [int]$hAlign = 1, [string]$color = 'RGB(60,60,60)')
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
    Set-C $p 'Width' "$w mm"; Set-C $p 'Height' "$h mm"
    Set-C $p 'PinX' ("{0} mm" -f ($x + $w / 2)); Set-C $p 'PinY' ("{0} mm" -f ($y + $h / 2))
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
function New-Doc {
    param($app, [double]$pw, [double]$ph)
    try { if ($app.ActiveDocument) { $app.ActiveDocument.Close() } } catch { }
    Start-Sleep -Milliseconds 900
    $d = $null
    for ($i = 0; $i -lt 20; $i++) {
        try { $d = $app.Documents.Add(''); break }
        catch { Start-Sleep -Milliseconds (400 + 300 * $i) }
    }
    if ($d -eq $null) { throw 'Documents.Add 失败' }
    Start-Sleep -Milliseconds 800
    $pg = $null
    for ($i = 0; $i -lt 20; $i++) {
        try { $pg = $d.Pages.Item(1); break }
        catch { Start-Sleep -Milliseconds (300 + 250 * $i) }
    }
    if ($pg -eq $null) { throw 'Pages.Item 失败' }
    Start-Sleep -Milliseconds 400
    for ($i = 0; $i -lt 20; $i++) {
        try { $pg.PageSheet.CellsU('PageWidth').FormulaU = "$pw mm"; break }
        catch { Start-Sleep -Milliseconds (300 + 250 * $i) }
    }
    Set-C $pg.PageSheet 'PageHeight' "$ph mm"
    foreach ($k in 'Left','Right','Top','Bottom') { Set-C $pg.PageSheet ("Page${k}"+'Margin') '4 mm' }
    $bg = $pg.DrawRectangle((MM 0), (MM 0), (MM $pw), (MM $ph))
    Set-C $bg 'FillPattern' '1'
    Set-C $bg 'FillForegnd' 'RGB(255,255,255)'
    Set-C $bg 'LinePattern' '0'
    try { $bg.SendToBack() } catch { }
    return @($d, $pg)
}

function Export-Doc {
    param($app, $doc, $page, [string]$base)
    $vsdx = Join-Path $DIR "$base.vsdx"
    if (Test-Path $vsdx) { Remove-Item $vsdx -Force }
    $doc.SaveAs($vsdx)
    $app.Settings.SetRasterExportResolution(1, 300, 300)
    $app.Settings.RasterExportQuality = 100
    Start-Sleep -Milliseconds 500
    $png = Join-Path $DIR "$base.png"
    if (Test-Path $png) { Remove-Item $png -Force }
    $page.Export($png)
    $b = [System.IO.File]::ReadAllBytes($png)
    $w = [int]$b[16]*16777216 + [int]$b[17]*65536 + [int]$b[18]*256 + [int]$b[19]
    $h = [int]$b[20]*16777216 + [int]$b[21]*65536 + [int]$b[22]*256 + [int]$b[23]
    L ("{0}: {1} x {2} px" -f $base, $w, $h)
    $svg = Join-Path $DIR "$base.svg"
    if (Test-Path $svg) { Remove-Item $svg -Force }
    $page.Export($svg)
}

# ============================================================
# 图2(a) 方法框架
# ============================================================
$r = New-Doc -app $app -pw 200 -ph 104
$d2a = $r[0]; $pg2a = $r[1]

$Z1 = 70; $Z2 = 34; $ZH = 28; $ZX = 10; $ZW = 180
$W1 = 34; $G1 = 12; $X1 = 14

# ① 表示
$zb = New-Box -page $pg2a -x $ZX -y $Z1 -w $ZW -h $ZH -lines @('① 表示　式 (2)-(6)') `
    -fill 'RGB(240,246,252)' -line 'RGB(108,142,191)' -fontSize 10 -bold $true `
    -rounding 3 -dashed $true -hAlign 0 -vAlign 0
Set-C $zb 'TopMargin' '1.2 mm'; Set-C $zb 'LeftMargin' '3 mm'

$it1 = @(
    @{ f = 'th_wave.png';  t = @('原始振动信号', '8192 点，64 kHz') },
    @{ f = 'th_env.png';   t = @('Hilbert 包络', '去除共振载波') },
    @{ f = 'th_order.png'; t = @('包络阶次谱', '0~20 阶，256 点') }
)
$i = 0
foreach ($it in $it1) {
    $x = $X1 + $i * ($W1 + $G1)
    New-Pic -page $pg2a -file (Join-Path $TH $it.f) -x $x -y 78 -w $W1 -h 11 | Out-Null
    New-Text -page $pg2a -x $x -y 73.2 -w $W1 -h 4.4 -lines $it.t -fontSize 7.5 | Out-Null
    if ($i -lt 2) { New-Arrow -page $pg2a -x1 ($x + $W1) -y1 83.5 -x2 ($x + $W1 + $G1) -y2 83.5 | Out-Null }
    $i++
}
$xv = $X1 + 3 * ($W1 + $G1)
$heights = @(4,6.5,10,5.5,8,4.5,9,6.5,4,7,5.5,8,4.5,6.5,4,5.5)
for ($k = 0; $k -lt 16; $k++) {
    $bar = $pg2a.DrawRectangle((MM ($xv + $k * 2.1)), (MM 79), (MM ($xv + $k * 2.1 + 1.5)), (MM (79 + $heights[$k])))
    Set-C $bar 'FillPattern' '1'; Set-C $bar 'FillForegnd' 'RGB(112,48,160)'; Set-C $bar 'LinePattern' '0'
}
New-Arrow -page $pg2a -x1 141 -y1 83.5 -x2 ($xv - 1) -y2 83.5 | Out-Null
New-Text -page $pg2a -x $xv -y 73.2 -w 34 -h 4.4 -lines @('L2 归一化向量', '256 维') -fontSize 7.5 | Out-Null
L '2a ① 完成'

# ② 网络
$zb2 = New-Box -page $pg2a -x $ZX -y $Z2 -w $ZW -h $ZH -lines @('② 网络　式 (7)-(8)') `
    -fill 'RGB(255,247,236)' -line 'RGB(215,155,0)' -fontSize 10 -bold $true `
    -rounding 3 -dashed $true -hAlign 0 -vAlign 0
Set-C $zb2 'TopMargin' '1.2 mm'; Set-C $zb2 'LeftMargin' '3 mm'

New-Pic -page $pg2a -file (Join-Path $TH 'th_patch.png') -x 14 -y 43 -w 26 -h 13 | Out-Null
New-Text -page $pg2a -x 14 -y 38 -w 26 -h 4.4 -lines @('patch 嵌入', '32 × 128') -fontSize 7.5 | Out-Null
New-Arrow -page $pg2a -x1 40 -y1 49.5 -x2 41.5 -y2 49.5 | Out-Null
New-Text -page $pg2a -x 41 -y 46 -w 8 -h 8 -lines @('⊕') -fontSize 15 | Out-Null

$tb = New-Box -page $pg2a -x 51 -y 42 -w 43 -h 15 -lines @('Transformer 编码器 × 2', '4 头自注意力', '前馈 256') `
    -fill 'RGB(255,230,204)' -line 'RGB(215,155,0)' -fontSize 8 -vAlign 0
Set-C $tb 'Rounding' '2 mm'; Set-C $tb 'TopMargin' '1.2 mm'
New-Arrow -page $pg2a -x1 50 -y1 49.5 -x2 51 -y2 49.5 | Out-Null
$ac = @()
for ($k = 0; $k -lt 4; $k++) { $ac += ,@((62 + $k * 6.0), (44.5)) }
for ($k = 0; $k -lt 4; $k++) {
    New-Circle -page $pg2a -cx $ac[$k][0] -cy $ac[$k][1] -d 1.7 -fill 'RGB(255,200,120)' -line 'RGB(180,110,20)' | Out-Null
}
New-Arrow -page $pg2a -x1 95 -y1 49.5 -x2 96.5 -y2 49.5 | Out-Null
New-Text -page $pg2a -x 96 -y 46 -w 8 -h 8 -lines @('⊕') -fontSize 15 | Out-Null
New-Arrow -page $pg2a -x1 104.5 -y1 49.5 -x2 107 -y2 49.5 | Out-Null

New-Pic -page $pg2a -file (Join-Path $TH 'th_token.png') -x 107 -y 43 -w 26 -h 13 | Out-Null
New-Text -page $pg2a -x 107 -y 38 -w 26 -h 4.4 -lines @('token 序列', '33 × 128') -fontSize 7.5 | Out-Null
New-Arrow -page $pg2a -x1 133 -y1 49.5 -x2 137 -y2 49.5 | Out-Null

New-Box -page $pg2a -x 137 -y 45 -w 16 -h 10 -lines @('LN', 'FC') `
    -fill 'RGB(255,230,204)' -line 'RGB(215,155,0)' -fontSize 8 | Out-Null
New-Text -page $pg2a -x 137 -y 37 -w 16 -h 7 -lines @('[CLS]') -fontSize 7.2 -color 'RGB(150,90,0)' | Out-Null
$cy = @(53.5, 50.0, 46.5); $cn = @('健康', '内圈', '外圈')
for ($k = 0; $k -lt 3; $k++) {
    New-Arrow -page $pg2a -x1 153 -y1 50 -x2 157.5 -y2 $cy[$k] -weight 0.9 | Out-Null
    New-Circle -page $pg2a -cx 159.5 -cy $cy[$k] -d 3.6 -fill 'RGB(255,214,160)' -line 'RGB(200,120,20)' | Out-Null
    New-Text -page $pg2a -x 162 -y ($cy[$k] - 2) -w 14 -h 4 -lines @($cn[$k]) -fontSize 7.5 -hAlign 0 | Out-Null
}
L '2a ② 完成'

# 训练条
New-Box -page $pg2a -x $ZX -y 10 -w $ZW -h 16 `
    -lines @('训练策略：类别平衡采样（每批每类 2 套轴承 × 16 个窗口）  ＋  谱域增强（加性噪声、幅值缩放）',
             '零泄漏：模型选择仅用源域第 17–20 次测量；目标域数据在训练与选择阶段均不可见') `
    -fill 'RGB(242,242,242)' -line 'RGB(166,166,166)' -fontSize 8 -rounding 2 | Out-Null
$midX = $ZX + $ZW / 2
New-Arrow -page $pg2a -x1 $midX -y1 $Z1 -x2 $midX -y2 ($Z2 + $ZH) -weight 1.6 | Out-Null
New-Arrow -page $pg2a -x1 $midX -y1 $Z2 -x2 $midX -y2 26 -weight 1.6 | Out-Null
L '2a 完成'
Export-Doc -app $app -doc $d2a -page $pg2a -base '图2a_方法框架'

# ============================================================
# 图2(b) 评估协议
# ============================================================
$r = New-Doc -app $app -pw 200 -ph 86
$d2b = $r[0]; $pg2b = $r[1]

$Z3 = 44; $ZH3 = 34
$zb3 = New-Box -page $pg2b -x $ZX -y $Z3 -w $ZW -h $ZH3 -lines @('③ 轴承级留一验证与性能预测　式 (9)-(10)') `
    -fill 'RGB(242,249,239)' -line 'RGB(130,179,102)' -fontSize 10 -bold $true `
    -rounding 3 -dashed $true -hAlign 0 -vAlign 0
Set-C $zb3 'TopMargin' '1.2 mm'; Set-C $zb3 'LeftMargin' '3 mm'

New-Pic -page $pg2b -file (Join-Path $TH 'th_ring.png') -x 14 -y 50 -w 18 -h 18 | Out-Null
New-Text -page $pg2b -x 12 -y 45 -w 22 -h 4.4 -lines @('29 折环形') -fontSize 7.5 | Out-Null
New-Arrow -page $pg2b -x1 33 -y1 59 -x2 38 -y2 59 | Out-Null

New-Box -page $pg2b -x 38 -y 48 -w 38 -h 20 `
    -lines @('逐轴承召回率 r', '每次留出 1 套作为目标域', '其余 28 套训练') `
    -fill 'RGB(213,232,212)' -line 'RGB(130,179,102)' -fontSize 8 | Out-Null
New-Arrow -page $pg2b -x1 77 -y1 59 -x2 82 -y2 59 | Out-Null

New-Box -page $pg2b -x 82 -y 48 -w 46 -h 20 `
    -lines @('加权预测', 'Â = Σ n·r / Σ n', '以 LOBO 加权召回预估') `
    -fill 'RGB(255,255,255)' -line 'RGB(130,179,102)' -fontSize 8 | Out-Null
New-Arrow -page $pg2b -x1 129 -y1 59 -x2 134 -y2 59 | Out-Null

New-Box -page $pg2b -x 134 -y 48 -w 52 -h 20 `
    -lines @('事前预估任意划分的难易', '预测误差 0.42 / 1.75 个百分点', '划分设计从"事后解释"变为"事前可算"') `
    -fill 'RGB(213,232,212)' -line 'RGB(130,179,102)' -fontSize 8 | Out-Null
L '2b ③ 完成'

# 三准则
$zz = New-Box -page $pg2b -x $ZX -y 8 -w $ZW -h 26 -lines @('划分设计三条准则') `
    -fill 'RGB(252,252,252)' -line 'RGB(166,166,166)' -fontSize 9.5 -bold $true `
    -rounding 2 -dashed $true -hAlign 0 -vAlign 0
Set-C $zz 'TopMargin' '1.2 mm'; Set-C $zz 'LeftMargin' '3 mm'
$rules = @(
    @{ x = 18;  t = @('(1) 类内子型覆盖', '每个类别的各子型在两域中均出现', '且源域每种子型至少 2 套轴承') },
    @{ x = 75;  t = @('(2) 幅值分布一致', '各类别内部按平均均方根值排序', '后交替分配给两域') },
    @{ x = 132; t = @('(3) 源域不少于目标域', '划分 D：源 15 套 / 目标 14 套', '两域轴承交集为空') }
)
foreach ($rr in $rules) {
    New-Box -page $pg2b -x $rr.x -y 12 -w 50 -h 16 -lines $rr.t `
        -fill 'RGB(255,255,255)' -line 'RGB(130,179,102)' -fontSize 7.8 | Out-Null
}
New-Arrow -page $pg2b -x1 100 -y1 $Z3 -x2 100 -y2 34 -weight 1.6 | Out-Null
L '2b 完成'
Export-Doc -app $app -doc $d2b -page $pg2b -base '图2b_评估协议'
L 'DONE'
