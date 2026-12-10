# -*- coding: utf-8 -*-
"""清理 Zotero 库里的重复条目：按标题分组，每组保留第一条，其余 PATCH deleted=1"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

BASE = "http://127.0.0.1:23119"
USER = "/api/users/0"

key_path = os.path.join(os.path.expanduser("~"), ".zotero-skill", "local-key.json")
kd = json.load(open(key_path, encoding="utf-8"))
API_KEY = kd["key"]
SERVER_ID = kd["serverId"]


def api_get(path):
    req = urllib.request.Request(BASE + path, headers={"Zotero-API-Version": "3"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def api_patch(path, payload, version=None):
    headers = {
        "Zotero-API-Key": API_KEY,
        "Zotero-Server-ID": SERVER_ID,
        "Content-Type": "application/json",
        "Zotero-API-Version": "3",
    }
    if version is not None:
        headers["If-Unmodified-Since-Version"] = str(version)
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="PATCH",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read(200)
    except urllib.error.HTTPError as e:
        return e.code, e.read(200)


items = api_get(USER + "/items?limit=200")
items = [it for it in items if it["data"].get("itemType") not in ("attachment", "note")]
print("总条目:", len(items))

groups = defaultdict(list)
for it in items:
    groups[it["data"].get("title", "(无标题)")].append(it)

print("不同标题:", len(groups))

trashed = 0
failed = 0
for title, group in groups.items():
    if len(group) <= 1:
        continue
    # 保留第一条（按 key 排序，保证幂等）
    group.sort(key=lambda x: x["key"])
    for it in group[1:]:
        status, body = api_patch(
            f"{USER}/items/{urllib.parse.quote(it['key'])}",
            {"deleted": 1},
            it.get("version"),
        )
        if status in (200, 204):
            trashed += 1
            print(f"  回收站: {it['key']}  {title[:55]}")
        else:
            failed += 1
            print(f"  失败 {status}: {it['key']}  {body[:100]}")

print(f"\n清理完成：移入回收站 {trashed} 条，失败 {failed} 条")
