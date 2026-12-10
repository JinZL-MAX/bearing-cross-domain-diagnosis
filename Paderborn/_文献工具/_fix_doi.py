# -*- coding: utf-8 -*-
"""修复 Zotero 条目里被截断的 DOI：用 refs_dg2026.bib 里的正确 DOI 回填"""
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:23119"
USER = "/api/users/0"
BIB = r"D:\智能运维\tf轴承故障诊断\文献  tf+跨域\refs_dg2026.bib"

kd = json.load(open(os.path.join(os.path.expanduser("~"), ".zotero-skill", "local-key.json"), encoding="utf-8"))
AK, SID = kd["key"], kd["serverId"]


def get(path):
    req = urllib.request.Request(BASE + path, headers={"Zotero-API-Version": "3"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def patch(path, payload, ver=None):
    h = {"Zotero-API-Key": AK, "Zotero-Server-ID": SID,
         "Content-Type": "application/json", "Zotero-API-Version": "3"}
    if ver is not None:
        h["If-Unmodified-Since-Version"] = str(ver)
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"),
                                 headers=h, method="PATCH")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


# 1) 从 bib 提取 title -> doi
bib = open(BIB, encoding="utf-8").read()
title2doi = {}
for m in re.finditer(r"@article\{[^,]+,(.*?)\n\}", bib, re.S):
    block = m.group(1)
    tm = re.search(r"title\s*=\s*\{(.*?)\},", block, re.S)
    dm = re.search(r"doi\s*=\s*\{?([^,}\s]+)\}?", block)
    if tm and dm:
        title2doi[norm(tm.group(1))] = dm.group(1)

print("bib 里条目:", len(title2doi))

# 2) 找 Zotero 里 DOI 异常（"10" 或空）的条目
items = [it for it in get(USER + "/items?limit=300") if it["data"].get("itemType") not in ("attachment", "note")]
fixed = 0
for it in items:
    d = it["data"]
    doi = (d.get("DOI") or "").strip()
    if doi and doi != "10":
        continue
    key = next((k for k, v in title2doi.items() if k and (k in norm(d.get("title")) or norm(d.get("title")) in k)), None)
    if not key:
        print("  未匹配:", (d.get("title") or "")[:60])
        continue
    newdoi = title2doi[key]
    st = patch(f"{USER}/items/{urllib.parse.quote(it['key'])}", {"DOI": newdoi}, it.get("version"))
    if st in (200, 204):
        fixed += 1
        print(f"  修复 {it['key']}: {newdoi}")
    else:
        print(f"  失败 {it['key']} status={st}")

print("\n修复完成:", fixed)
