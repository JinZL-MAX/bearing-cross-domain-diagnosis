$ErrorActionPreference = 'Continue'
$LOG = 'D:\智能运维\tf轴承故障诊断\thesis\工具\_visio_export.log'
Remove-Item $LOG -ErrorAction SilentlyContinue
function L([string]$m) { Add-Content -Path $LOG -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }

$DIR  = 'D:\智能运维\tf轴承故障诊断\thesis\figures\可编辑源'
$VSDX = Join-Path $DIR '图2_框架图.vsdx'

L '创建 Visio 实例'
$app = $null
try { $app = New-Object -ComObject Visio.Application } catch { L "创建失败: $_"; exit 1 }
L '实例已创建，等待就绪'
Start-Sleep -Seconds 8

try { $app.AlertResponse = 1; L 'AlertResponse=1' } catch { L "AlertResponse 设置失败" }
try { $app.Visible = $true; L 'Visible=true' } catch { L "Visible 设置失败(继续)" }

L '打开 vsdx'
$doc = $null
for ($i = 0; $i -lt 10; $i++) {
    try { $doc = $app.Documents.OpenEx($VSDX, 128); L "已打开(第 $($i+1) 次尝试)"; break }
    catch {
        L "打开失败($($i+1)): $($_.Exception.Message)"
        try { $doc = $app.Documents.Open($VSDX); L "已打开(Open, 第 $($i+1) 次)"; break } catch { L "  Open 也失败" }
        Start-Sleep -Milliseconds 800
    }
}
if ($doc -eq $null) { L '无法打开，退出'; exit 1 }

$page = $doc.Pages.Item(1)
L ("页面尺寸: {0} x {1}" -f $page.PageSheet.CellsU('PageWidth').ResultIU, $page.PageSheet.CellsU('PageHeight').ResultIU)

# 试设置导出分辨率
$settings = @(
    @('RasterExportResolution', 2),
    @('RasterExportUseCustomResolution', $true),
    @('RasterExportCustomResolutionX', 300),
    @('RasterExportCustomResolutionY', 300)
)
foreach ($s in $settings) {
    try { $app.Settings.($s[0]) = $s[1]; L "设置 $($s[0]) = $($s[1]) 成功" }
    catch { L "设置 $($s[0]) 失败" }
}

$png = Join-Path $DIR '图2_框架图.png'
if (Test-Path $png) { Remove-Item $png -Force }
L '导出 PNG'
try { $page.Export($png); L "PNG 完成: $png" } catch { L "PNG 失败: $($_.Exception.Message)" }

$svg = Join-Path $DIR '图2_框架图.svg'
if (Test-Path $svg) { Remove-Item $svg -Force }
L '导出 SVG'
try { $page.Export($svg); L "SVG 完成: $svg" } catch { L "SVG 失败: $($_.Exception.Message)" }

L '关闭'
try { $doc.Close() } catch { L "Close 失败" }
try { $app.Quit() } catch { L "Quit 失败" }
L 'DONE'
