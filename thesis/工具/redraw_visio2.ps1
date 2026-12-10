# 在已运行的 Visio 里重画图2（v4：显式 [char]10 换行）
$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }
$DIR = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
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
        catch { Start-Sleep -Milliseconds (150 + 150 * $i) }
    }
    throw "Set-C 失败: $cell"
}

Set-C $page.PageSheet 'PageWidth'  '200 mm'
Set-C $page.PageSheet 'PageHeight' '110 mm'
Set-C $page.PageSheet 'PageLeftMargin'   '4 mm'
Set-C $page.PageSheet 'PageRightMargin'  '4 mm'
Set-C $page.PageSheet 'PageTopMargin'    '4 mm'
Set-C $page.PageSheet 'PageBottomMargin' '4 mm'

# 铺满页面的白色底衬，用于撑开导出范围（避免下边框被裁）
$bg = $page.DrawRectangle((MM 0), (MM 0), (MM 200), (MM 110))
Set-C $bg 'FillPattern' '1'
Set-C $bg 'FillForegnd' 'RGB(255,255,255)'
Set-C $bg 'LinePattern' '0'
try { $bg.SendToBack() } catch { L 'SendToBack 失败(不影响)' }
function New-Box {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h,
          [string[]]$lines, [string]$fill, [string]$line,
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
    Set-C $s 'LeftMargin'   '1 mm'
    Set-C $s 'RightMargin'  '1 mm'
    Set-C $s 'TopMargin'    '0.8 mm'
    Set-C $s 'BottomMargin' '0.8 mm'
    Set-C $s 'Para.HorzAlign' "$hAlign"
    Set-C $s 'VerticalAlign'  "$vAlign"
    # 先写文字，再设字体（顺序很关键）
    $txt = [string]::Join($NL, $lines)
    $s.Text = $txt
    Set-C $s 'Char.Font'  '"宋体"'
    Set-C $s 'Char.Size'  "$fontSize pt"
    if ($bold) { Set-C $s 'Char.Style' '1' } else { Set-C $s 'Char.Style' '0' }
    Set-C $s 'Char.Color' 'RGB(38,38,38)'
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

$ZONE_X = 10; $ZONE_W = 180; $ZONE_H = 26
$BOX_W = 39;  $BOX_H = 14.5; $BOX_GAP = 6
$BOX_X0 = 13.5

$ZONES = @(
    @{ y = 76; fill = 'RGB(240,246,252)'; line = 'RGB(108,142,191)';
       title = @('① 表示　式 (2)-(6)');
       boxFill = 'RGB(218,232,252)'; boxLine = 'RGB(108,142,191)';
       texts = @(
         @('原始振动信号', '64 kHz, 8192 点'),
         @('Hilbert 包络', '去除共振载波'),
         @('阶次重采样', '0~20 阶 → 256 点'),
         @('L2 归一化', '包络阶次谱')
       ) },
    @{ y = 42; fill = 'RGB(255,247,236)'; line = 'RGB(215,155,0)';
       title = @('② 网络　式 (7)-(8)');
       boxFill = 'RGB(255,230,204)'; boxLine = 'RGB(215,155,0)';
       texts = @(
         @('一维卷积 patch 嵌入', 'kernel=8, 32 patch', '维度 d=128'),
         @('位置编码 + [CLS]', '均为可学习参数'),
         @('Transformer 编码器 ×2', '4 头, 前馈 256'),
         @('全连接', '健康 / 内圈 / 外圈')
       ) },
    @{ y = 8; fill = 'RGB(242,249,239)'; line = 'RGB(130,179,102)';
       title = @('③ 评估　式 (9)-(10)');
       boxFill = 'RGB(213,232,212)'; boxLine = 'RGB(130,179,102)';
       texts = @(
         @('留一轴承验证 (LOBO)', '逐折留 1 套作目标域'),
         @('轴承认可性', '召回率，共 29 折'),
         @('划分性能预测', 'LOBO 加权召回'),
         @('事前预估', '给定划分即可算')
       ) }
)

foreach ($z in $ZONES) {
    $zbox = New-Box -page $page -x $ZONE_X -y $z.y -w $ZONE_W -h $ZONE_H `
        -lines $z.title -fill $z.fill -line $z.line -fontSize 10 -bold $true `
        -rounding 3 -dashed $true -hAlign 0 -vAlign 0
    Set-C $zbox 'TopMargin'  '2 mm'
    Set-C $zbox 'LeftMargin' '3 mm'

    $by = $z.y + 4.6
    for ($i = 0; $i -lt 4; $i++) {
        $bx = $BOX_X0 + $i * ($BOX_W + $BOX_GAP)
        New-Box -page $page -x $bx -y $by -w $BOX_W -h $BOX_H `
            -lines $z.texts[$i] -fill $z.boxFill -line $z.boxLine -fontSize 8.5 | Out-Null
        if ($i -lt 3) {
            New-Arrow -page $page -x1 ($bx + $BOX_W) -y1 ($by + $BOX_H / 2) `
                      -x2 ($bx + $BOX_W + $BOX_GAP) -y2 ($by + $BOX_H / 2) | Out-Null
        }
    }
    L "区域画完: $($z.title[0])"
}

$midX = $ZONE_X + $ZONE_W / 2
New-Arrow -page $page -x1 $midX -y1 76 -x2 $midX -y2 68 -weight 1.6 | Out-Null
New-Arrow -page $page -x1 $midX -y1 42 -x2 $midX -y2 34 -weight 1.6 | Out-Null
L '竖向箭头画完'

$vsdx = Join-Path $DIR '图2_框架图.vsdx'
if (Test-Path $vsdx) { Remove-Item $vsdx -Force }
$doc.SaveAs($vsdx)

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
L 'DONE'
