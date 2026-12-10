# -*- coding: utf-8 -*-
"""极简 PDF 文本提取：用 zlib 解压内容流，抽取 BT/ET 中的 (...)Tj / [...]TJ 文本"""
import re
import sys
import zlib


def decode_pdf_string(s):
    """解码 PDF 字符串字面量（已去掉外层括号）"""
    out = bytearray()
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == 0x5C:  # 反斜杠
            i += 1
            if i >= n:
                break
            d = s[i]
            if d in b'nrtbf':
                out.append({0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}[d])
                i += 1
            elif 0x30 <= d <= 0x37:  # 八进制
                oct_digits = bytes([d])
                i += 1
                while i < n and len(oct_digits) < 3 and 0x30 <= s[i] <= 0x37:
                    oct_digits += bytes([s[i]])
                    i += 1
                out.append(int(oct_digits, 8) & 0xFF)
            else:
                out.append(d)
                i += 1
        else:
            out.append(c)
            i += 1
    return bytes(out)


def extract_from_content(content):
    """从内容流中提取文本"""
    texts = []
    # 处理 BT ... ET
    for m in re.finditer(rb'BT(.*?)ET', content, re.S):
        block = m.group(1)
        # (...)Tj
        for mm in re.finditer(rb'\(((?:[^()\\]|\\.)*)\)\s*Tj', block, re.S):
            texts.append(decode_pdf_string(mm.group(1)))
        # [...]TJ
        for mm in re.finditer(rb'\[(.*?)\]\s*TJ', block, re.S):
            arr = mm.group(1)
            parts = []
            for sm in re.finditer(rb'\(((?:[^()\\]|\\.)*)\)', arr, re.S):
                parts.append(decode_pdf_string(sm.group(1)))
            texts.append(b''.join(parts))
        # 换行标记（Td/TD/T*）
        texts.append(b'\n')
    return b''.join(texts)


def main(pdf_path, out_path):
    data = open(pdf_path, 'rb').read()
    chunks = []
    # 找所有 stream...endstream
    for m in re.finditer(rb'stream\r?\n(.*?)\r?\nendstream', data, re.S):
        raw = m.group(1)
        try:
            dec = zlib.decompress(raw)
        except Exception:
            continue
        if b'BT' in dec and (b'Tj' in dec or b'TJ' in dec):
            chunks.append(extract_from_content(dec))
    text = b'\n'.join(chunks)
    # 尝试多种编码
    try:
        s = text.decode('utf-8', errors='replace')
    except Exception:
        s = text.decode('latin-1', errors='replace')
    # 清理控制字符
    s = ''.join(ch if (ch == '\n' or ch >= ' ') else ' ' for ch in s)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(s)
    print('提取完成:', out_path, '字符数:', len(s), '流数:', len(chunks))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
