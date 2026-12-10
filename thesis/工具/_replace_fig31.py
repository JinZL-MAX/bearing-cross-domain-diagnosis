# -*- coding: utf-8 -*-
"""把 docx 里的 image10.png（旧图3-1）替换为新生成的图3-1"""
import hashlib
import os
import shutil
import zipfile

D = r"D:\智能运维\tf轴承故障诊断\thesis"
DOC = os.path.join(D, "论文_全文.docx")
NEW = os.path.join(D, "figures", "图3-1_实验流程.png")
TMP = os.path.join(D, "_rebuild.docx")
TARGET = "word/media/image10.png"

new_bytes = open(NEW, "rb").read()
print(f"新图: {len(new_bytes)} bytes, md5={hashlib.md5(new_bytes).hexdigest()[:10]}")

zin = zipfile.ZipFile(DOC, "r")
zout = zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED)
replaced = False
for item in zin.infolist():
    data = zin.read(item.filename)
    if item.filename == TARGET:
        data = new_bytes
        replaced = True
    zout.writestr(item, data)
zout.close()
zin.close()

if not replaced:
    raise SystemExit("未找到目标图片")

shutil.move(TMP, DOC)
print("已替换 image10.png")

# 验证
z = zipfile.ZipFile(DOC)
h = hashlib.md5(z.read(TARGET)).hexdigest()[:10]
print("替换后 md5:", h, "(应为 68c9948b1b)")
print("图片总数:", len([n for n in z.namelist() if n.startswith("word/media/")]))
