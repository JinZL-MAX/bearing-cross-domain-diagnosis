# -*- coding: utf-8 -*-
"""把 CNKI 导出的 RefWorks 题录批量建成 Zotero 条目"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

SRC = r"D:\智能运维\tf轴承故障诊断\thesis\参考文献\CNKI-20261205212435128.txt"
BASE = "http://127.0.0.1:23119/api/users/0"
HDR = {"Zotero-API-Version": "3", "Content-Type": "application/json"}


def parse(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    recs, cur = [], {}
    for line in raw.split("\n"):
        if not line.strip():
            if cur:
                recs.append(cur); cur = {}
            continue
        m = re.match(r"^([A-Za-z0-9]{2})\s(.*)$", line)
        if m:
            cur[m.group(1).upper()] = m.group(2).strip()
    if cur:
        recs.append(cur)
    return [r for r in recs if r.get("T1")]


def to_item(r):
    authors = [a.strip() for a in r.get("A1", "").rstrip(";").split(";") if a.strip()]
    creators = []
    for a in authors:
        # 英文名 "Meng-Hao Guo" 拆分，中文名整体存
        if re.match(r"^[A-Za-z]", a):
            parts = a.split()
            if len(parts) >= 2:
                creators.append({"creatorType": "author",
                                 "firstName": " ".join(parts[:-1]),
                                 "lastName": parts[-1]})
            else:
                creators.append({"creatorType": "author", "name": a})
        else:
            creators.append({"creatorType": "author", "name": a})
    tags = [{"tag": k.strip()} for k in r.get("K1", "").split(";") if k.strip()]
    item = {
        "itemType": "journalArticle",
        "title": r.get("T1", ""),
        "creators": creators,
        "publicationTitle": r.get("JF", ""),
        "date": r.get("YR", ""),
        "volume": r.get("VO", ""),
        "issue": r.get("IS", ""),
        "pages": r.get("OP", ""),
        "DOI": r.get("DO", ""),
        "ISSN": r.get("SN", ""),
        "abstractNote": r.get("AB", ""),
        "tags": tags,
        "language": "zh-CN" if any("\u4e00" <= c <= "\u9fff" for c in r.get("T1", "")) else "en",
    }
    return {k: v for k, v in item.items() if v not in ("", [], None)}


def api(url, method="GET", data=None):
    hdr = dict(HDR)
    body = json.dumps(data).encode("utf-8") if data is not None else None
    hdr["Zotero-Server-ID"] = server_id()
    hdr["Zotero-API-Key"] = api_key()
    req = urllib.request.Request(url, data=body, headers=hdr, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


_SID = [None]
_KEY = [None]


def server_id():
    """从本地 API 的响应头读出 Zotero-Server-ID"""
    if _SID[0] is None:
        req = urllib.request.Request(f"{BASE}/items?limit=1", headers=HDR)
        with urllib.request.urlopen(req, timeout=30) as r:
            _SID[0] = r.headers.get("Zotero-Server-ID", "")
    return _SID[0]


def api_key():
    """优先读缓存文件，否则向本地 authorize 端点申请"""
    if _KEY[0] is None:
        kp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_zotero_key.txt")
        if os.path.exists(kp):
            _KEY[0] = open(kp, encoding="ascii").read().strip()
    if _KEY[0] is None:
        hdr = dict(HDR)
        hdr["Zotero-Server-ID"] = server_id()
        body = json.dumps({"appName": "DeepSeek Harness", "keyType": "user"}).encode()
        req = urllib.request.Request("http://127.0.0.1:23119/api/local/authorize",
                                     data=body, headers=hdr, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            _KEY[0] = json.loads(r.read().decode("utf-8"))["key"]
    return _KEY[0]


def main():
    recs = parse(SRC)
    print(f"解析 {len(recs)} 条")

    # 已存在条目
    existing = set()
    start = 0
    while True:
        batch = api(f"{BASE}/items?limit=100&start={start}")
        if not batch:
            break
        for it in batch:
            d = it["data"]
            if d.get("title"):
                existing.add(d["title"].strip())
        start += 100
    print(f"库内已有 {len(existing)} 个标题")

    new_items, skipped = [], []
    for r in recs:
        t = r.get("T1", "").strip()
        if t in existing:
            skipped.append(t)
        else:
            new_items.append(to_item(r))

    print(f"新增 {len(new_items)} 条，跳过已存在 {len(skipped)} 条")
    if skipped:
        for s in skipped:
            print("   跳过:", s[:40])

    ok = 0
    for i in range(0, len(new_items), 10):
        chunk = new_items[i:i + 10]
        try:
            res = api(f"{BASE}/items", "POST", chunk)
            ok += len(res.get("successful", {}))
            for k, v in res.get("failed", {}).items():
                print("   失败:", chunk[int(k)]["title"][:40], v)
        except urllib.error.HTTPError as e:
            print("   HTTP 错误:", e.code, e.read().decode("utf-8", "ignore")[:200])
    print(f"成功导入 {ok} 条")


if __name__ == "__main__":
    main()
