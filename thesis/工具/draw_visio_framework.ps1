# 用 Visio COM 自动化画「图2 跨轴承故障诊断与评估框架」(v2 带重试)
$ErrorActionPreference = 'Stop'

$OUT_DIR = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
if (-not (Test-Path $OUT_DIR)) { New-Item -ItemType Directory -Path $OUT_DIR | Out-Null }

function MM([double]$v) { return $v / 25.4 }

# ---- COM 调用重试（Visio 启动瞬间会返回 RPC_E_CALL_REJECTED） ----
function Set-C {
    param($shape, [string]$cell, [string]$formula, [int]$tries = 15)
    for ($i = 0; $i -lt $tries; $i++) {
        try { $shape.CellsU($cell).FormulaU = $formula; return }
        catch { Start-Sleep -Milliseconds (200 + 200 * $i) }
    }
    throw "Set-C 失败: $cell = $formula"
}

function Set-Prop {
    param($obj, [string]$prop, $value, [int]$tries = 15)
    for ($i = 0; $i -lt $tries; $i++) {
        try { $obj.$prop = $value; return }
        catch { Start-Sleep -Milliseconds (200 + 200 * $i) }
    }
    throw "Set-Prop 失败: $prop"
}

Write-Host '启动 Visio ...'
$app = New-Object -ComObject Visio.Application
Start-Sleep -Seconds 6

Set-Prop -obj $app -prop 'AlertResponse' -value 1
try { Set-Prop -obj $app -prop 'Visible' -value $true } catch { Write-Host '  (保持后台运行)' }

Write-Host '新建文档 ...'
$doc = $null
for ($i = 0; $i -lt 15; $i++) {
    try { $doc = $app.Documents.Add(''); break }
    catch { Start-Sleep -Milliseconds (400 + 300 * $i) }
}
if ($doc -eq $null) { throw '无法新建文档' }
$page = $doc.Pages.Item(1)

Set-C $page.PageSheet 'PageWidth'  '200 mm'
Set-C $page.PageSheet 'PageHeight' '116 mm'
Set-C $page.PageSheet 'PageLeftMargin'   '5 mm'
Set-C $page.PageSheet 'PageRightMargin'  '5 mm'
Set-C $page.PageSheet 'PageTopMargin'    '5 mm'
Set-C $page.PageSheet 'PageBottomMargin' '5 mm'
Write-Host '页面设置完成'

# ================= 工具函数 =================
function New-Box {
    param($page, [double]$x, [double]$y, [double]$w, [double]$h,
          [string]$text, [string]$fill, [string]$line,
          [double]$fontSize = 9, [bool]$bold = $false,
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
    Set-C $s 'TopMargin'    '1 mm'
    Set-C $s 'BottomMargin' '1 mm'
    $s.Text = $text
    return $s
}

function New-Arrow {
    param($page, [double]$x1, [double]$y1, [double]$x2, [double]$y2,
          [double]$weight = 1.25)
    $l = $page.DrawLine((MM $x1), (MM $y1), (MM $x2), (MM $y2))
    Set-C $l 'LineColor'   'RGB(64,64,64)'
    Set-C $l 'LineWeight'  "$weight pt"
    Set-C $l 'EndArrow'    '4'
    Set-C $l 'EndArrowSize' '1'
    return $l
}

# ================= 布局（mm）=================
$ZONE_X = 10; $ZONE_W = 180; $ZONE_H = 27
$BOX_W = 39;  $BOX_H = 15;  $BOX_GAP = 6
$BOX_X0 = 13.5

$ZONES = @(
    @{ y = 82; fill = 'RGB(240,246,252)'; line = 'RGB(108,142,191)';
       title = '① 表示　式 (2)-(6)';
       boxFill = 'RGB(218,232,252)'; boxLine = 'RGB(108,142,191)';
       texts = @(
         "原始振动信号`r64 kHz, 8192 点",
         "Hilbert 包络`r去除共振载波",
         "阶次重采样`r0~20 阶 → 256 点",
         "L2 归一化`r包络阶次谱"
       ) },
    @{ y = 47; fill = 'RGB(255,247,236)'; line = 'RGB(215,155,0)';
       title = '② 网络　式 (7)-(8)';
       boxFill = 'RGB(255,230,204)'; boxLine = 'RGB(215,155,0)';
       texts = @(
         "一维卷积 patch 嵌入`rkernel = 8, 32 patch, d = 128",
         "位置编码 + [CLS]`r可学习参数",
         "Transformer 编码器 ×2`r4 头, 前馈 256, 后归一化",
         "全连接`r健康 / 内圈 / 外圈"
       ) },
    @{ y = 12; fill = 'RGB(242,249,239)'; line = 'RGB(130,179,102)';
       title = '③ 评估　式 (9)-(10)';
       boxFill = 'RGB(213,232,212)'; boxLine = 'RGB(130,179,102)';
       texts = @(
         "留一轴承验证 (LOBO)`r逐折留 1 套作目标域",
         "轴承认可性`r召回率 r_b，共 29 折",
         "划分性能预测`rLOBO 加权召回",
         "事前预估`r给定划分即可算"
       ) }
)

foreach ($z in $ZONES) {
    $zbox = New-Box -page $page -x $ZONE_X -y $z.y -w $ZONE_W -h $ZONE_H `
        -text $z.title -fill $z.fill -line $z.line -fontSize 10 -bold $true `
        -rounding 3 -dashed $true -hAlign 0 -vAlign 0
    Set-C $zbox 'TopMargin' '2 mm'
    Set-C $zbox 'LeftMargin' '3 mm'

    $by = $z.y + 5.0
    for ($i = 0; $i -lt 4; $i++) {
        $bx = $BOX_X0 + $i * ($BOX_W + $BOX_GAP)
        $b = New-Box -page $page -x $bx -y $by -w $BOX_W -h $BOX_H `
            -text $z.texts[$i] -fill $z.boxFill -line $z.boxLine -fontSize 8.5
        Set-C $b 'LeftMargin'  '0.8 mm'
        Set-C $b 'RightMargin' '0.8 mm'
        if ($i -lt 3) {
            New-Arrow -page $page -x1 ($bx + $BOX_W) -y1 ($by + $BOX_H / 2) `
                      -x2 ($bx + $BOX_W + $BOX_GAP) -y2 ($by + $BOX_H / 2) -weight 1.25 | Out-Null
        }
    }
    Write-Host "  区域画完: $($z.title)"
}

$midX = $ZONE_X + $ZONE_W / 2
New-Arrow -page $page -x1 $midX -y1 $ZONES[0].y -x2 $midX -y2 ($ZONES[1].y + $ZONE_H) -weight 1.6 | Out-Null
New-Arrow -page $page -x1 $midX -y1 $ZONES[1].y -x2 $midX -y2 ($ZONES[2].y + $ZONE_H) -weight 1.6 | Out-Null
Write-Host '竖向箭头画完'

# ================= 保存与导出 =================
$vsdx = Join-Path $OUT_DIR '图2_框架图.vsdx'
if (Test-Path $vsdx) { Remove-Item $vsdx -Force }
$doc.SaveAs($vsdx)
Write-Host "已保存 VSDX: $vsdx"

$pdf = Join-Path $OUT_DIR '图2_框架图.pdf'
if (Test-Path $pdf) { Remove-Item $pdf -Force }
try {
    $doc.ExportAsFixedFormat(0, $pdf, 1, 0)
    Write-Host "已导出 PDF: $pdf"
} catch { Write-Host "PDF 导出失败: $_" }

$doc.Close()
$app.Quit()
Write-Host 'DONE'
