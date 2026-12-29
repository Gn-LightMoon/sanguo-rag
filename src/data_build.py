#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""《三国演义》切分：纯文本 → 段落表（供 RAG 建索引）

用法（在仓库根目录执行）：

    python src/data_build.py --input data/sanguo.txt

产出（默认写到 data/）：

    data/sanguo_chunks.csv   chunk_id, 回目, 段号, 字数, 文本
    data/sample100.csv       前 20 回的前 100 条，给周浩调代码用
    data/questions.csv       6 道题模板（gold_chunk_ids 要人工填，已存在则不覆盖）

参数锁死：chunk 300–500 字、重叠 50 字（与开题一致，改了就作废前面的数字）。
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import statistics
import sys
from pathlib import Path

CHAPTER_RE = re.compile(r"^\s*第\s*[一二三四五六七八九十百千零〇两\d]{1,8}\s*回")
SENT_END = "。！？…"
JUNK_PATTERNS = [
    re.compile(r"^\s*[-—=*\s]*$"),
    re.compile(r"^\s*第?\s*\d+\s*页\s*$"),
    re.compile(r"^\s*(本章完|未完待续|全文完)\s*$"),
]

QUESTIONS = [
    ("Q1", "简单", "关羽在华容道放走了谁？"),
    ("Q2", "简单", "「三顾茅庐」请出的是谁？"),
    ("Q3", "复杂", "空城计为什么能骗过司马懿？"),
    ("Q4", "复杂", "曹操为什么要杀吕伯奢一家？"),
    ("Q5", "多跳", "官渡、赤壁、夷陵三战，胜方各是谁？"),
    ("Q6", "多跳", "从桃园结义到白帝城托孤，刘备集团的关键转折有哪些？"),
]


def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            raw = path.read_text(encoding=enc)
            print(f"[读入] {path}  编码 {enc}  {len(raw):,} 字")
            return raw
        except UnicodeDecodeError:
            continue
    sys.exit(f"[错误] 读不了 {path}，试过 utf-8 / gb18030，另存为 UTF-8 再来。")


def split_chapters(
    text: str, expected_chapters: int | None = None
) -> list[tuple[str, str]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    chapters: list[tuple[str, list[str]]] = []
    for line in lines:
        if CHAPTER_RE.match(line):
            chapters.append((line.strip(), []))
        elif chapters:
            chapters[-1][1].append(line)

    if len(chapters) < 10:
        sys.exit(
            f"[错误] 只找到 {len(chapters)} 回。\n"
            "       检查 TXT 里回目是不是写成「第五十回　…」这种一行一个的格式。"
        )
    if expected_chapters is not None and len(chapters) != expected_chapters:
        sys.exit(
            f"[错误] 找到 {len(chapters)} 回，预期 {expected_chapters} 回。\n"
            "       请检查是否混入其他版本、目录或缺少回目；未写出任何文件。"
        )

    cleaned: list[tuple[str, str]] = []
    for title, body_lines in chapters:
        body = []
        for ln in body_lines:
            if any(p.match(ln) for p in JUNK_PATTERNS):
                continue
            s = ln.strip()
            if s:
                body.append(s)
        cleaned.append((title, "".join(body)))
    return cleaned


def pick_end(text: str, start: int, lo: int, hi: int, target: int) -> int:
    """在 [start+lo, start+hi] 里挑一个句子结尾，越靠近目标长度越好。"""
    a, b = start + lo, min(start + hi, len(text))
    if b >= len(text):
        return len(text)
    best = None
    for i in range(a, b + 1):
        ch = text[i - 1] if i - 1 < len(text) else ""
        if ch in SENT_END:
            if best is None or abs(i - target) < abs(best - target):
                best = i
    return best if best is not None else min(start + target, len(text))


def build_chunks(chapters, min_chars=300, max_chars=500, overlap=50):
    rows = []
    for ch_no, (title, body) in enumerate(chapters, start=1):
        if not body:
            continue
        seg = 0
        i = 0
        n = len(body)
        while i < n:
            end = pick_end(body, i, min_chars, max_chars, 400)
            if end <= i:
                break
            piece = body[i:end].strip()
            if piece:
                seg += 1
                rows.append(
                    {
                        "chunk_id": f"{ch_no:03d}-{seg:02d}",
                        "回目": title,
                        "段号": f"{seg:02d}",
                        "字数": len(piece),
                        "文本": piece,
                    }
                )
            if end >= n:
                break
            nxt = end - overlap
            i = nxt if nxt > i else end
    return rows


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"[写出] {path}  {len(rows)} 行")


def validate(rows, chapters, source: str):
    sizes = [r["字数"] for r in rows]
    bad = [r for r in rows if not (300 <= r["字数"] <= 500)]
    print("\n—— 自检 ——")
    print(f"回数      : {len(chapters)}")
    print(f"chunk 总数: {len(rows)}")
    print(f"字数      : 最小 {min(sizes)} / 中位 {int(statistics.median(sizes))} / 最大 {max(sizes)}")
    print(f"超范围    : {len(bad)} 条（通常只有每回末尾那几条，属正常）")

    random.seed(42)
    print("回溯抽检  :", end=" ")
    ok = 0
    for r in random.sample(rows, min(3, len(rows))):
        snippet = r["文本"][:30].replace("\n", "")
        hit = snippet in source
        ok += int(hit)
        print(f"{r['chunk_id']} {'✓' if hit else '✗'}", end="  ")
    print()
    if ok != min(3, len(rows)):
        print("  ⚠ 有 chunk 在原文里搜不到，可能切串了，先别往下走。")

    # 相邻块重叠是否真的是 50 字
    if len(rows) > 1:
        a, b = rows[0]["文本"], rows[1]["文本"]
        ov = 0
        for k in range(min(len(a), len(b)), 0, -1):
            if a[-k:] == b[:k]:
                ov = k
                break
        print(f"重叠长度  : 前两块重叠 {ov} 字（目标 50）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="纯文本路径，例如 data/sanguo.txt")
    ap.add_argument("--out-dir", default="data", help="输出目录（默认 data）")
    ap.add_argument(
        "--name",
        default="sanguo",
        help="语料名（默认 sanguo）；西游用 xiyou，写出 <name>_chunks.csv",
    )
    ap.add_argument(
        "--expected-chapters",
        type=int,
        default=120,
        help="期望回数（三国 120，西游 100）",
    )
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--sample-chapters", type=int, default=20)
    ap.add_argument("--sample-rows", type=int, default=100)
    args = ap.parse_args()

    corpus_name = args.name.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", corpus_name):
        sys.exit("[错误] --name 只能包含小写英文、数字、下划线或连字符，且以字母开头")

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"[错误] 找不到 {src}，先把《三国演义》纯文本另存到这儿。")

    text = read_text(src)
    chapters = split_chapters(text, expected_chapters=args.expected_chapters)
    rows = build_chunks(chapters, args.min_chars, args.max_chars, args.overlap)
    if not rows:
        sys.exit("[错误] 一个 chunk 都没切出来，检查正文是不是空的。")

    out = Path(args.out_dir)
    chunks_path = out / f"{corpus_name}_chunks.csv"
    write_csv(chunks_path, rows, ["chunk_id", "回目", "段号", "字数", "文本"])

    if corpus_name != "sanguo":
        validate(rows, chapters, text)
        print(f"\n[完成] {corpus_name} 切分完成：{chunks_path}")
        print("下一步：由数据负责人写对应的 questions / qrels；不要复用三国题面。")
        return

    # 前 N 回的前 M 条，给周浩调代码
    sample = [r for r in rows if int(r["chunk_id"].split("-")[0]) <= args.sample_chapters][: args.sample_rows]
    write_csv(out / "sample100.csv", sample, ["chunk_id", "回目", "段号", "字数", "文本"])

    # 题目模板：已存在就不覆盖，避免把人工标好的 gold 冲掉
    qpath = out / "questions.csv"
    if qpath.exists():
        print(f"[跳过] {qpath} 已存在，不覆盖")
    else:
        write_csv(
            qpath,
            [{"qid": q, "type": t, "question": s, "gold_chunk_ids": ""} for q, t, s in QUESTIONS],
            ["qid", "type", "question", "gold_chunk_ids"],
        )
        print("       ↑ 把每题答案所在的 chunk_id 填进 gold_chunk_ids，多个用 | 分隔")

    validate(rows, chapters, text)
    print("\n下一步：打开 data/questions.csv，把每题答案所在的 chunk_id 填进 gold_chunk_ids（至少 1 个），然后 commit + push。")


if __name__ == "__main__":
    main()
