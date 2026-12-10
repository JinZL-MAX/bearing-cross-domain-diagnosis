# -*- coding: utf-8 -*-
"""整理 Zotero 文献库：去重 + 建 5 个文件夹 + 归类 + 打标签"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:23119"
USER = "/api/users/0"
kd = json.load(open(os.path.join(os.path.expanduser("~"), ".zotero-skill", "local-key.json"), encoding="utf-8"))
API_KEY = kd["key"]
SERVER_ID = kd["serverId"]

COLLS = [
    "01_跨域轴承诊断",
    "02_领域泛化方法",
    "03_域适应与对齐基础",
    "04_信号处理与特征",
    "05_基准与深度学习基础",
]


def get(path):
    req = urllib.request.Request(BASE + path, headers={"Zotero-API-Version": "3"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def write(path, method, payload, version=None):
    headers = {
        "Zotero-API-Key": API_KEY,
        "Zotero-Server-ID": SERVER_ID,
        "Content-Type": "application/json",
        "Zotero-API-Version": "3",
    }
    if version is not None:
        headers["If-Unmodified-Since-Version"] = str(version)
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def classify(title):
    t = title.lower()
    # 01 跨域轴承诊断
    if "physics-guided statistical framework" in t:
        return "01_跨域轴承诊断"
    if "multiconstraint 1-d domain adaptation" in t:
        return "01_跨域轴承诊断"
    if "explainable domain-adaptive cnn" in t:
        return "01_跨域轴承诊断"
    # 03 域适应与对齐基础
    if "survey on transfer learning" in t:
        return "03_域适应与对齐基础"
    if "kernel maximum mean discrepancy" in t:
        return "03_域适应与对齐基础"
    if "domain-adversarial training" in t:
        return "03_域适应与对齐基础"
    if "deep adaptation networks" in t:
        return "03_域适应与对齐基础"
    if "subdomain adaptation" in t:
        return "03_域适应与对齐基础"
    # 04 信号处理
    if "wavelets for fault diagnosis" in t:
        return "04_信号处理与特征"
    # 05 基准与深度学习基础
    if "case western reserve" in t:
        return "05_基准与深度学习基础"
    if "deep neural networks: a promising tool" in t:
        return "05_基准与深度学习基础"
    if "deep residual learning" in t:
        return "05_基准与深度学习基础"
    # 02 领域泛化
    if "generalizing to unseen domains" in t:
        return "02_领域泛化方法"
    if ("domain generalization" in t or "domain generalisation" in t
            or "single-domain generalization" in t or "dg" in t):
        return "02_领域泛化方法"
    return None


def main():
    items = get(USER + "/items?limit=300")
    items = [it for it in items if it["data"].get("itemType") not in ("attachment", "note")]
    print("总条目:", len(items))

    # 1) 去重 Siddique
    sidd = [it for it in items if "physics-guided statistical framework" in (it["data"].get("title") or "").lower()]
    sidd.sort(key=lambda x: x["key"])
    if len(sidd) > 1:
        keep = sidd[0]
        print(f"Siddique 重复 {len(sidd)} 条，保留 {keep['key']}")
        for it in sidd[1:]:
            st, _ = write(f"{USER}/items/{urllib.parse.quote(it['key'])}", "PATCH", {"deleted": 1}, it.get("version"))
            print(f"  回收站 {it['key']} -> {st}")
        items = [it for it in items if it["key"] != keep["key"] or it is keep]
        items = [it for it in items if not (it in sidd[1:])]

    # 2) 建文件夹
    existing = {}
    for c in get(USER + "/collections?limit=200"):
        existing[c["data"]["name"]] = c["key"]
    coll_keys = {}
    for name in COLLS:
        if name in existing:
            coll_keys[name] = existing[name]
            print(f"文件夹已存在: {name} ({existing[name]})")
        else:
            st, body = write(USER + "/collections", "POST", [{"name": name, "parentCollection": False}])
            key = None
            try:
                j = json.loads(body)
                succ = j.get("successful", {})
                if succ:
                    key = next(iter(succ.values())).get("key")
                elif "key" in j:
                    key = j["key"]
                elif isinstance(j, list) and j:
                    key = j[0].get("key")
            except Exception:
                pass
            if st in (200, 201) and key:
                coll_keys[name] = key
                print(f"新建文件夹: {name} ({key})")
            else:
                print(f"建文件夹失败: {name} status={st} body={body[:200]}")

    # 3) 归类 + 打标签
    moved = 0
    unmatched = []
    for it in items:
        d = it["data"]
        title = d.get("title") or ""
        target = classify(title)
        if not target or target not in coll_keys:
            unmatched.append(title[:70])
            continue
        new_colls = list(dict.fromkeys((d.get("collections") or []) + [coll_keys[target]]))
        tags = [{"tag": t["tag"]} for t in d.get("tags", [])]
        if not any(t["tag"].startswith("状态:") for t in tags):
            tags.append({"tag": "状态:未读"})
        st, body = write(f"{USER}/items/{urllib.parse.quote(it['key'])}", "PATCH",
                         {"collections": new_colls, "tags": tags}, it.get("version"))
        if st in (200, 204):
            moved += 1
        else:
            print(f"  归类失败 {it['key']} {st} {body[:150]}")
    print(f"\n归类完成: {moved} 条; 未匹配: {len(unmatched)}")
    for u in unmatched:
        print("  未匹配:", u)


if __name__ == "__main__":
    main()
