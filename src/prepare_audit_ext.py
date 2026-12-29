# -*- coding: utf-8 -*-
"""为 120 题扩展集准备人工抽查的盲评包（精简版）。

抽样：P001, P013, P025, ... P109（每 12 题抽 1 题，共 10 题；3 条件 = 30 条）。
只做二值判断（正确 / 错误），不要求 1–5 分，减轻评委工作量。
不包含 condition；condition 只写入 blind_mapping.csv（本地、不提交）。
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "eval" / "ext" / "auto_scores_120.csv"
OUT = ROOT / "eval" / "ext" / "audit"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rows = read_csv(SCORES)
    by = {r["file"]: r for r in rows}
    # 题目顺序：每 12 题抽 1 题，固定且可复现（10 题 × 3 条件 = 30 条）
    sample_qids = [f"P{i:03d}" for i in range(1, 121, 12)]
    assert len(sample_qids) == 10, len(sample_qids)

    selected = [r for r in rows if r["question_id"] in set(sample_qids)]
    # 每个条件一条，应该 10 * 3 = 30
    assert len(selected) == 30, len(selected)
    random.Random(SEED).shuffle(selected)

    mapping = []
    blind_rows = []
    for i, r in enumerate(selected, start=1):
        blind_id = f"H{i:02d}"
        answer_file = ROOT / "outputs" / "ext" / r["file"]
        lines = [ln.strip() for ln in answer_file.read_text(encoding="utf-8").splitlines()]
        citation = lines[3] if len(lines) >= 4 else ""
        mapping.append({
            "blind_id": blind_id, "file": r["file"],
            "question_id": r["question_id"], "condition": r["condition"],
            "auto_contains": r["contains"], "gold_answer": r["gold_answer"],
        })
        blind_rows.append({
            "blind_id": blind_id,
            "question_id": r["question_id"],
            "question": r.get("question", ""),
            "gold_answer": r["gold_answer"],
            "answer": lines[2] if len(lines) >= 3 else r["answer"],
            "citation": citation,
            "verdict": "", "comment": "",
        })

    # question 文本在 auto_scores 里没有，从 questions_120.csv 补
    qs = read_csv(ROOT / "data" / "ext" / "questions_120.csv")
    qtext = {q["question_id"]: q["question"] for q in qs}
    for r in blind_rows:
        r["question"] = qtext.get(r["question_id"], "")

    fields = ["blind_id", "question_id", "question", "gold_answer", "answer", "citation", "verdict", "comment"]
    for tag in ("A", "B", "C"):
        write_csv(OUT / f"blind_judge_{tag}.csv", blind_rows, fields)
    # 映射表：本地，不提交（eval/.gitignore 已忽略 blind_mapping.csv）
    write_csv(OUT / "blind_mapping.csv", mapping, ["blind_id", "file", "question_id", "condition", "auto_contains", "gold_answer"])

    print(f"抽样题数：{len(sample_qids)}，条目数：{len(selected)}")
    print("盲评包：", OUT / "blind_judge_A.csv", "等 3 份")
    print("映射表：", OUT / "blind_mapping.csv", "（不提交）")


if __name__ == "__main__":
    main()
