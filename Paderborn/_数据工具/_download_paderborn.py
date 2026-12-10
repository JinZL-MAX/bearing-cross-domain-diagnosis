# -*- coding: utf-8 -*-
"""带自动重试的 Paderborn 下载（断点续传，断了自动接上）"""
import os
import time

os.environ["KAGGLEHUB_CACHE"] = r"D:\智能运维\tf轴承故障诊断\.kagglehub_cache"

import kagglehub

print("开始下载 Paderborn（自动重试版）...", flush=True)

# 最多重试 200 次，每次断了 5 秒后接上继续
for attempt in range(1, 201):
    try:
        path = kagglehub.dataset_download("dippatel03/paderborn-db")
        print(f"\n下载完成！路径: {path}", flush=True)

        # 复制到目标目录
        import shutil
        target = r"D:\智能运维\tf轴承故障诊断\Paderborn\Paderborn_DATASET"
        os.makedirs(target, exist_ok=True)
        for item in os.listdir(path):
            src = os.path.join(path, item)
            dst = os.path.join(target, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        print(f"已复制到: {target}", flush=True)
        break
    except Exception as e:
        print(f"\n第 {attempt} 次中断: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(5)
else:
    print("重试 200 次仍未完成，请检查网络/梯子", flush=True)
