# -*- coding: utf-8 -*-
"""在已运行的 Visio 里重画图2（修正页面高度与文字换行），然后导出"""
$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }

$DIR = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
function MM([double]$v) { return $v / 25.4 }

L '连接已运行的 Visio'
$app = [Runtime.InteropServices.Marshal]::GetActiveObject('Visio.Application')
try { $app.AlertResponse = 1 } catch { }

# 关掉当前文档
try { if ($app.ActiveDocument) { $app.ActiveDocument.Close() ; L '已关闭旧文档' } } catch { L "关闭旧文档失败" }

L '新建文档'
$doc = $app.Documents.Add('')
$page = $doc.Pages.Item(1)

function Set-C {
    param($shape, [string]$cell, [string]$formula)
    for ($i = 0; $i -lt 12; $i++) {
        try { $shape.CellsU($cell).FormulaU = $formula; return }
        catch { Start-Sleep -Milliseconds (150 + 150 * $i) }
    }
    throw "Set-C 失败: $cell"
}

# 页面 200 x 104 mm
Set-C $page.PageSheet 'PageWidth'  '200 mm'
Set-C $page.PageSheet 'PageHeight' '104 mm'
Set-C $page.PageSheet 'PageLeftMargin'   '4 mm'
Set-C $page.PageSheet 'PageRightMargin'  '4 mm'
Set-C $page.PageSheet 'PageTopMargin'    '4 mm'
Set-C $page.PageSheet 'PageBottomMargin' '4 mm'

function New-Box {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h,
          [string]$text, [string]$fill, [string]$line,
          [double]$fontSize = 8.5, [bool]$bold = $false,
          [double]$rounding = 2, [bool]$dashed = $false,
          [int]$hAlign = 1, [int]$vAlign = 1)
    $s = $page.DrawRectangle((MM $x), (MM $y), (MM ($x + $w)), (MM ($y + $h)))
    Set-C $s 'FillPattern' '1'
    Set-C $s 'FillForegnd' $fill
    Set-C $s 'LineColor'   $line
    Set-C $s 'LineWeight'  '1.25 pt'
    Set-C $s 'Rounding'    "$rounding mm"
    if ($dashed) { Set-C $s 'LinePattern' '2' } else { Set-C $s 'LinePattern' '1' }
    Set-C $s 'Char.Font'  '"宋体"'
    Set-C $s 'Char.Size'  "$fontSize pt"
    if ($bold) { Set-C $s 'Char.Style' '1' } else { Set-C $s 'Char.Style' '0' }
    Set-C $s 'Char.Color' 'RGB(38,38,38)'
    Set-C $s 'Para.HorzAlign' "$hAlign"
    Set-C $s 'VerticalAlign'  "$vAlign"
    Set-C $s 'LeftMargin'   '1 mm'
    Set-C $s 'RightMargin'  '1 mm'
    Set-C $s 'TopMargin'    '0.8 mm'
    Set-C $s 'BottomMargin' '0.8 mm'
    $s.Text = $text
    return $s
}

function New-Arrow {
    param($page, [double]$x1, [double]$y1, [double]$x2, [double]$y2, [double]$weight = 1.25)
    $l = $page.DrawLine((MM $x1), (MM $y1), (MM $x2), (MM $y2))
    Set-C $l 'LineColor'    'RGB(64,64,64)'
    Set-C $l 'LineWeight'   "$weight pt"
    Set-C $l 'EndArrow'     '4'
    Set-C $l 'EndArrowSize' '1'
    return $l
}

# 布局：三区，y = 4, 38, 72，高 26
$ZONE_X = 10; $ZONE_W = 180; $ZONE_H = 26
$BOX_W = 39;  $BOX_H = 14.5; $BOX_GAP = 6
$BOX_X0 = 13.5

$ZONES = @(
    @{ y = 72; fill = 'RGB(240,246,252)'; line = 'RGB(108,142,191)';
       title = '① 表示　式 (2)-(6)';
       boxFill = 'RGB(218,232,252)'; boxLine = 'RGB(108,142,191)';
       texts = @(
         "原始振动信号`r64 kHz, 8192 点",
         "Hilbert 包络`r去除共振载波",
         "阶次重采样`r0~20 阶 → 256 点",
         "L2 归一化`r包络阶次谱"
       ) },
    @{ y = 38; fill = 'RGB(255,247,236)'; line = 'RGB(215,155,0)';
       title = '② 网络　式 (7)-(8)';
       boxFill = 'RGB(255,230,204)'; boxLine = 'RGB(215,155,0)';
       texts = @(
         "一维卷积 patch 嵌入`rkernel = 8, 32 patch`r维度 d = 128",
         "位置编码 + [CLS]`r均可学习",
         "Transformer 编码器 ×2`r4 头, 前馈 256",
         "全连接`r健康 / 内圈 / 外圈"
       ) },
    @{ y = 4; fill = 'RGB(242,249,239)'; line = 'RGB(130,179,102)';
       title = '③ 评估　式 (9)-(10)';
       boxFill = 'RGB(213,232,212)'; boxLine = 'RGB(130,179,102)';
       texts = @(
         "留一轴承验证 (LOBO)`r逐折留 1 套作目标域",
         "轴承认可性`r召回率，共 29 折",
         "划分性能预测`rLOBO 加权召回",
         "事前预估`r给定划分即可算"
       ) }
)

foreach ($z in $ZONES) {
    $zbox = New-Box -page $page -x $ZONE_X -y $z.y -w $ZONE_W -h $ZONE_H `
        -text $z.title -fill $z.fill -line $z.line -fontSize 10 -bold $true `
        -rounding 3 -dashed $true -hAlign 0 -vAlign 0
    Set-C $zbox 'TopMargin'  '2 mm'
    Set-C $zbox 'LeftMargin' '3 mm'

    $by = $z.y + 4.6
    for ($i = 0; $i -lt 4; $i++) {
        $bx = $BOX_X0 + $i * ($BOX_W + $BOX_GAP)
        New-Box -page $page -x $bx -y $by -w $BOX_W -h $BOX_H `
            -text $z.texts[$i] -fill $z.boxFill -line $z.boxLine -fontSize 8.5 | Out-Null
        if ($i -lt 3) {
            New-Arrow -page $page -x1 ($bx + $BOX_W) -y1 ($by + $BOX_H / 2) `
                      -x2 ($bx + $BOX_W + $BOX_GAP) -y2 ($by + $BOX_H / 2) | Out-Null
        }
    }
    L "区域画完: $($z.title)"
}

$midX = $ZONE_X + $ZONE_W / 2
New-Arrow -page $page -x1 $midX -y1 72 -x2 $midX -y2 64 -weight 1.6 | Out-Null
New-Arrow -page $page -x1 $midX -y1 38 -x2 $midX -y2 30 -weight 1.6 | Out-Null
L '竖向箭头画完'

# 保存并导出
$vsdx = Join-Path $DIR '图2_框架图.vsdx'
if (Test-Path $vsdx) { Remove-Item $vsdx -Force }
$doc.SaveAs($vsdx)
L 'VSDX 已保存'

$app.Settings.SetRasterExportResolution(1, 300, 300)
$app.Settings.RasterExportQuality = 100
Start-Sleep -Milliseconds 500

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
L 'SVG 已导出'
L 'DONE'
