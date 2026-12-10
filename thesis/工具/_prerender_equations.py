# -*- coding: utf-8 -*-
"""把 Markdown 里的 $$...$$ 显示公式预渲染成 PNG，并重写为图片引用"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(latex, path):
    fig = plt.figure(figsize=(0.5, 0.5))
    fig.text(0, 0, f"${latex}$", fontsize=12, ha="left", va="bottom")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.02,
                facecolor="white")
    plt.close(fig)


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.replace(".md", "_rendered.md")
    chap = sys.argv[3] if len(sys.argv) > 3 else "3"
    base = os.path.dirname(os.path.abspath(src))
    eqdir = os.path.join(base, "figures", "_eq")
    os.makedirs(eqdir, exist_ok=True)

    lines = open(src, encoding="utf-8").read().splitlines()
    out = []
    i, n = 0, len(lines)
    count = 0
    while i < n:
        s = lines[i].strip()
        if s == "$$":
            i += 1
            block = []
            while i < n and lines[i].strip() != "$$":
                block.append(lines[i].strip())
                i += 1
            i += 1
            latex = " ".join(x for x in block if x)
            if latex:
                count += 1
                name = f"eq{chap}_{count:03d}.png"
                path = os.path.join(eqdir, name)
                render(latex, path)
                out.append(f"![#eq|{chap}-{count}](figures/_eq/{name})")
            continue
        out.append(lines[i])
        i += 1

    open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"渲染公式 {count} 个 -> {dst}")


if __name__ == "__main__":
    main()
