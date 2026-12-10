# -*- coding: utf-8 -*-
"""逐篇导入 BibTeX 到 Zotero（避免一次性导入超时）
用法: python _zotero_import.py <bib文件> [--skip key1,key2]
"""
import os
import re
import subprocess
import sys
import time

SCRIPT = r"C:\Users\Administrator\.dsh\profiles\desktop\node_modules\dsh-zotero-skill\zotero\scripts\zotero.py"

if len(sys.argv) < 2:
    print("用法: python _zotero_import.py <bib文件> [--skip key1,key2]")
    sys.exit(1)

BIB = sys.argv[1]
skip = set()
if "--skip" in sys.argv:
    idx = sys.argv.index("--skip")
    if idx + 1 < len(sys.argv):
        skip = set(k.strip() for k in sys.argv[idx + 1].split(",") if k.strip())

text = open(BIB, encoding="utf-8").read()
parts = re.split(r"(?=@article\{)", text)
entries = [p.strip() for p in parts if p.strip().startswith("@article{")]
print(f"共 {len(entries)} 条")

env = dict(os.environ)
env["PYTHONIOENCODING"] = "utf-8"

ok = fail = 0
for i, entry in enumerate(entries, 1):
    m = re.match(r"@article\{([^,]+),", entry)
    key = m.group(1) if m else f"entry{i}"
    if key in skip:
        print(f"[{i}] {key} 跳过")
        continue
    try:
        r = subprocess.run(
            [sys.executable, SCRIPT, "import-bibtex", "--text", entry, "--yes"],
            capture_output=True, text=True, timeout=90, env=env,
        )
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0:
            ok += 1
            print(f"[{i}] {key} OK")
        else:
            fail += 1
            print(f"[{i}] {key} FAIL: {out.strip()[:150]}")
    except subprocess.TimeoutExpired:
        fail += 1
        print(f"[{i}] {key} TIMEOUT")
    time.sleep(1)

print(f"\n完成：成功 {ok}，失败 {fail}")
