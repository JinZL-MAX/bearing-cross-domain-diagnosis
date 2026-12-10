# -*- coding: utf-8 -*-
"""从 Crossref 按 DOI 拉元数据，生成 BibTeX 文件"""
import json
import re
import urllib.parse
import urllib.request

DOIS = [
    "10.1109/TKDE.2009.191",              # Pan & Yang 2010 迁移学习综述
    "10.24963/ijcai.2021/628",            # Wang 2021 DG 综述
    "10.1016/j.ymssp.2015.10.025",        # Jia 2016 深度故障诊断
    "10.1016/j.ymssp.2015.04.021",        # Smith & Randall 2015 CWRU 基准
    "10.1016/j.sigpro.2013.04.015",       # Yan 2014 小波综述
    "10.1109/CVPR.2016.90",               # He 2016 ResNet
    "10.1109/tnnls.2020.2988928",         # Zhu 2021 DSAN
    "10.1093/bioinformatics/btl242",      # Borgward 2006 MMD
]

HEADERS = {"User-Agent": "dsh-bibgen/1.0 (mailto:user@gmail.com)"}


def fetch(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers=HEADERS)
    return json.load(urllib.request.urlopen(req, timeout=40))["message"]


def bibkey(d):
    authors = d.get("author") or []
    first = authors[0].get("family", "anon") if authors else "anon"
    first = re.sub(r"[^A-Za-z]", "", first).lower()
    year = d.get("issued", {}).get("date-parts", [[None]])[0][0]
    title = (d.get("title") or [""])[0]
    word = ""
    for w in re.findall(r"[A-Za-z]{4,}", title):
        if w.lower() not in ("deep", "with", "using", "from", "based", "toward", "learning"):
            word = w.lower()
            break
    return f"{first}{year}{word}"


def escape(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")


def to_bibtex(d):
    doi = d.get("DOI", "")
    key = bibkey(d)
    title = (d.get("title") or [""])[0]
    authors = d.get("author") or []
    names = []
    for a in authors:
        fam = a.get("family", "")
        giv = a.get("given", "")
        if fam:
            names.append(f"{fam}, {giv}" if giv else fam)
    year = d.get("issued", {}).get("date-parts", [[None]])[0][0]
    container = (d.get("container-title") or [""])[0]
    volume = d.get("volume", "")
    number = d.get("issue", "")
    pages = d.get("page", "")
    lines = [f"@article{{{key},"]
    lines.append(f"  title = {{{escape(title)}}},")
    lines.append(f"  author = {{{' and '.join(names)}}},")
    lines.append(f"  year = {year},")
    if container:
        lines.append(f"  journal = {{{escape(container)}}},")
    if volume:
        lines.append(f"  volume = {{{volume}}},")
    if number:
        lines.append(f"  number = {{{number}}},")
    if pages:
        lines.append(f"  pages = {{{pages}}},")
    lines.append(f"  doi = {{{doi}}},")
    lines.append("}")
    return key, "\n".join(lines)


def main():
    out = ["% 经典参考文献（元数据来自 Crossref）", ""]
    for doi in DOIS:
        try:
            d = fetch(doi)
            key, bib = to_bibtex(d)
            out.append(bib)
            out.append("")
            print("OK", key, "|", (d.get("title") or [""])[0][:60])
        except Exception as e:
            print("FAIL", doi, e)
    path = r"D:\智能运维\tf轴承故障诊断\文献  tf+跨域\refs_classic.bib"
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print("写入:", path)


if __name__ == "__main__":
    main()
