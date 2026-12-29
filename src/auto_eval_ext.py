#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扩题验证的自动答案评估（120 题，冻结 v1，无人工评分）。

读取 outputs/ext/ 下的四行答案文件（题号 / 条件 / 答案 / 引用），
对 120 题 × 3 条件计算：

    - 归一化 Exact Match (EM)
    - Answer Containment（归一化 gold 是否出现在回答中；主报）
    - 字符级 F1
    - 空回答率、复读率、平均长度

用法（项目根目录）：
    python src/auto_eval_ext.py
    python src/auto_eval_ext.py --outputs-dir outputs/ext --expected 120

注意：这是自动指标，不是人工 1–5 分；不要用它覆盖原 6 题的人工结果。
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "ext" / "questions_120.csv"
DEFAULT_OUTPUTS = PROJECT_ROOT / "outputs" / "ext"
DEFAULT_CSV = PROJECT_ROOT / "eval" / "ext" / "auto_scores_120.csv"
DEFAULT_REPORT = PROJECT_ROOT / "eval" / "ext" / "auto_report_120.txt"
CONDITIONS = ("Baseline", "RAG k=3", "RAG k=5")

ALIASES = {
    "孔明": "诸葛亮", "卧龙": "诸葛亮",
    "玄德": "刘备", "刘玄德": "刘备",
    "云长": "关羽", "关云长": "关羽",
    "翼德": "张飞", "张翼德": "张飞",
    "子龙": "赵云", "赵子龙": "赵云",
    "孟德": "曹操", "曹孟德": "曹操",
    "仲达": "司马懿", "司马仲达": "司马懿",
    "仲谋": "孙权", "孙仲谋": "孙权",
    "公瑾": "周瑜", "周公瑾": "周瑜",
    "奉孝": "郭嘉", "郭奉孝": "郭嘉",
    "士元": "庞统", "庞士元": "庞统",
    "元直": "徐庶", "徐元直": "徐庶",
    "幼常": "马谡", "马幼常": "马谡",
    "伯约": "姜维", "姜伯约": "姜维",
    "文远": "张辽", "张文远": "张辽",
    "汉升": "黄忠", "黄汉升": "黄忠",
    "子敬": "鲁肃", "鲁子敬": "鲁肃",
    "伯言": "陆逊", "陆伯言": "陆逊",
    "公台": "陈宫", "陈公台": "陈宫",
    "奉先": "吕布", "吕奉先": "吕布",
    "元让": "夏侯惇", "夏侯元让": "夏侯惇",
    "仲康": "许褚", "许仲康": "许褚",
    "子桓": "曹丕", "曹子桓": "曹丕",
    "子建": "曹植", "曹子建": "曹植",
}
_ALIAS_ITEMS = sorted(ALIASES.items(), key=lambda item: len(item[0]), reverse=True)
_CLAUSE_RE = re.compile(r"[（(]([^）)]*)[）)]")


def read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path} 不是 UTF-8 / GB18030")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(read_text(path), newline=""))
    return list(reader)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = "".join(ch for ch in text if ch.isalnum())
    for alias, canonical in _ALIAS_ITEMS:
        text = text.replace(alias, canonical)
    return text


def gold_variants(gold: str) -> list[str]:
    """整句 + 括号内外的别名，归一化后去重。"""
    raw = [gold]
    raw.extend(match.group(1) for match in _CLAUSE_RE.finditer(gold))
    raw.extend(_CLAUSE_RE.sub("", gold).split())
    variants = []
    for item in raw:
        norm = normalize(item)
        if norm and norm not in variants:
            variants.append(norm)
    return variants


def char_f1(answer: str, gold: str) -> float:
    if not answer or not gold:
        return 0.0
    answer_counts = Counter(answer)
    gold_counts = Counter(gold)
    overlap = sum((answer_counts & gold_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(answer)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def parse_output(path: Path) -> dict[str, str]:
    lines = [line.strip() for line in read_text(path).splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError(f"{path.name} 不足四行")
    return {
        "file": path.name,
        "question_id": lines[0],
        "condition": lines[1],
        "answer": " ".join(lines[2:-1]).strip() or "（模型输出为空）",
        "citation": lines[-1],
    }


def repeat_flag(text: str) -> bool:
    if len(text) < 30:
        return False
    grams = Counter(text[i:i + 6] for i in range(len(text) - 5))
    return any(count >= 3 for count in grams.values())


def evaluate(questions: list[dict], outputs: list[dict]) -> tuple[list[dict], list[dict]]:
    gold_by_qid = {row["question_id"]: row["gold_answer"] for row in questions}
    rows = []
    for item in outputs:
        qid = item["question_id"]
        if qid not in gold_by_qid:
            continue
        gold = gold_by_qid[qid]
        answer_norm = normalize(item["answer"])
        variants = gold_variants(gold)
        contains = any(variant in answer_norm for variant in variants)
        em = answer_norm in variants
        f1 = max((char_f1(answer_norm, variant) for variant in variants), default=0.0)
        empty = (not answer_norm) or ("模型输出为空" in item["answer"])
        rows.append(
            {
                "file": item["file"],
                "question_id": qid,
                "condition": item["condition"],
                "gold_answer": gold,
                "answer": item["answer"],
                "em": int(em),
                "contains": int(contains),
                "char_f1": round(f1, 4),
                "empty": int(empty),
                "repeat": int(repeat_flag(answer_norm)),
                "length": len(item["answer"]),
            }
        )
    return rows, []


def summarize(rows: list[dict], expected_per_condition: int) -> list[dict]:
    summary = []
    for condition in CONDITIONS:
        subset = [row for row in rows if row["condition"] == condition]
        count = len(subset)
        summary.append(
            {
                "condition": condition,
                "n": count,
                "expected": expected_per_condition,
                "em": sum(row["em"] for row in subset) / count if count else 0.0,
                "contains": sum(row["contains"] for row in subset) / count if count else 0.0,
                "char_f1": sum(row["char_f1"] for row in subset) / count if count else 0.0,
                "empty": sum(row["empty"] for row in subset) / count if count else 0.0,
                "repeat": sum(row["repeat"] for row in subset) / count if count else 0.0,
                "avg_length": sum(row["length"] for row in subset) / count if count else 0.0,
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="扩题自动答案评估")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS))
    parser.add_argument("--out-csv", default=str(DEFAULT_CSV))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--expected", type=int, default=120)
    args = parser.parse_args()

    questions = read_csv_rows(Path(args.questions))
    output_dir = Path(args.outputs_dir)
    outputs = []
    seen = set()
    for path in sorted(output_dir.glob("*.txt")):
        item = parse_output(path)
        if item["condition"] not in CONDITIONS:
            print(f"[跳过] 未知条件：{path.name}", file=sys.stderr)
            continue
        key = (item["question_id"], item["condition"])
        if key in seen:
            raise ValueError(f"重复答案：{key}")
        seen.add(key)
        outputs.append(item)

    rows, _ = evaluate(questions, outputs)
    expected_total = args.expected * len(CONDITIONS)
    summary = summarize(rows, args.expected)
    missing = expected_total - len(rows)

    if rows:
        write_csv(Path(args.out_csv), rows)

    lines = [
        f"扩题自动评估报告（{args.expected} 题 × 3 条件）",
        "=" * 34,
        "指标：归一化 EM、答案包含（主报）、字符 F1；无人工 1–5 分、无 Kappa。",
        f"说明：{args.expected} 题为 in-corpus 单段事实题；每题 1 个 gold；未扩 qrels。",
        "",
        "条件 | 已生成 | EM | 答案包含 | 字符F1 | 空回答 | 复读 | 平均长度",
    ]
    for row in summary:
        lines.append(
            f"{row['condition']} | {row['n']}/{row['expected']} | "
            f"{row['em'] * 100:.1f}% | {row['contains'] * 100:.1f}% | "
            f"{row['char_f1']:.3f} | {row['empty'] * 100:.1f}% | "
            f"{row['repeat'] * 100:.1f}% | {row['avg_length']:.1f}"
        )
    lines.extend(
        [
            "",
            f"缺失答案：{missing}/{expected_total}" if missing else "缺失答案：0",
            f"逐条明细：{args.out_csv}",
            "注意：自动指标不是人工判定；原 6 题的人工结果单独保留。",
        ]
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
