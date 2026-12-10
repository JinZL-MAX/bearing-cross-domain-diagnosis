# -*- coding: utf-8 -*-
"""通用：替换 docx 内指定 media 文件"""
import hashlib
import os
import shutil
import sys
import zipfile

D = r"D:\智能运维\tf轴承故障诊断\thesis"
DOC = os.path.join(D, "论文_全文.docx")
TMP = os.path.join(D, "_rb.docx")

# 目标 media -> 新图片
JOBS = {"word/media/image48.png": os.path.join(D, "figures", "图5-1_轴承间MMD.png")}

zin = zipfile.ZipFile(DOC)
# 先比对确认
for name, path in JOBS.items():
    old = zin.read(name)
    new = open(path, "rb").read()
    print(f"{name}")
    print(f"  旧: {len(old)} bytes  md5={hashlib.md5(old).hexdigest()[:10]}")
    print(f"  新: {len(new)} bytes  md5={hashlib.md5(new).hexdigest()[:10]}")

zout = zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED)
done = 0
for item in zin.infolist():
    data = zin.read(item.filename)
    if item.filename in JOBS:
        data = open(JOBS[item.filename], "rb").read()
        done += 1
    zout.writestr(item, data)
zout.close()
zin.close()

if done != len(JOBS):
    os.remove(TMP)
    raise SystemExit(f"只替换了 {done}/{len(JOBS)}，已放弃")

shutil.move(TMP, DOC)
print(f"\n已替换 {done} 张")

z = zipfile.ZipFile(DOC)
for name, path in JOBS.items():
    h = hashlib.md5(z.read(name)).hexdigest()[:10]
    ok = h == hashlib.md5(open(path, "rb").read()).hexdigest()[:10]
    print(f"  校验 {name}: {'OK' if ok else '失败'} md5={h}")

from docx import Document
d = Document(DOC)
print(f"\n段落 {len(d.paragraphs)} | 表格 {len(d.tables)} | 图 {len(d.inline_shapes)}")
