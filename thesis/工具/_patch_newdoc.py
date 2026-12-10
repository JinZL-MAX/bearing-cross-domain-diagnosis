# -*- coding: utf-8 -*-
"""给 draw_visio_split.ps1 的 New-Doc 加重试"""
P = r"D:\智能运维\tf轴承故障诊断\thesis\工具\draw_visio_split.ps1"
s = open(P, encoding="utf-8").read()

i = s.find("function New-Doc {")
j = s.find("function Export-Doc {")
assert i > 0 and j > i, "定位失败"

NEW = '''function New-Doc {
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

'''
s = s[:i] + NEW + s[j:]
open(P, "w", encoding="utf-8").write(s)
print("New-Doc 已替换（含 4 段重试）")
