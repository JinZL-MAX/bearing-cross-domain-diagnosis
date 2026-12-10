# 修正图2：向量图标 / 箭头方向 / 注意力图标位置 / 波浪号
$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }
$DIR = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
$TH  = Join-Path $DIR '_thumbs'

$app = [Runtime.InteropServices.Marshal]::GetActiveObject('Visio.Application')
$page = $app.ActiveDocument.Pages.Item(1)

# 找出要删的错位元素（Transformer 块外的 5 个圆点与连线）
$toDel = @()
foreach ($s in $page.Shapes) {
    $x = $s.CellsU('PinX').ResultIU * 25.4
    $y = $s.CellsU('PinY').ResultIU * 25.4
    $w = $s.CellsU('Width').ResultIU * 25.4
    $h = $s.CellsU('Height').ResultIU * 25.4
    if ($x -gt 86 -and $x -lt 100 -and $y -gt 98 -and $y -lt 103 -and $w -lt 3 -and $h -lt 3) {
        $toDel += $s
    }
}
L ("找到错位小圆点 {0} 个" -f $toDel.Count)
foreach ($s in $toDel) { $s.Delete() }
