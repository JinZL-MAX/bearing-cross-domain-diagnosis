$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
Remove-Item $LOG -ErrorAction SilentlyContinue
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }

$DIR  = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
$VSDX = Join-Path $DIR '图2_框架图.vsdx'

L '创建 Visio 实例'
$app = New-Object -ComObject Visio.Application
Start-Sleep -Seconds 8
try { $app.AlertResponse = 1 } catch { }
try { $app.Visible = $false; L 'Visible=false' } catch { L 'Visible 失败' }

$flags = @(64, 128, 256, 384, 448, 0)
$doc = $null
foreach ($f in $flags) {
    try {
        $doc = $app.Documents.OpenEx($VSDX, $f)
        L "打开成功 flags=$f"
        break
    } catch {
        L "flags=$f 失败: $($_.Exception.Message)"
    }
}

if ($doc -eq $null) {
    L '全部打开方式失败'
} else {
    $page = $doc.Pages.Item(1)
    $png = Join-Path $DIR '图2_框架图.png'
    if (Test-Path $png) { Remove-Item $png -Force }
    L '导出 PNG'
    try { $page.Export($png); L "PNG 完成" } catch { L "PNG 失败: $($_.Exception.Message)" }
    $svg = Join-Path $DIR '图2_框架图.svg'
    if (Test-Path $svg) { Remove-Item $svg -Force }
    L '导出 SVG'
    try { $page.Export($svg); L "SVG 完成" } catch { L "SVG 失败: $($_.Exception.Message)" }
    try { $doc.Close() } catch { }
}
try { $app.Quit() } catch { }
L 'DONE'
