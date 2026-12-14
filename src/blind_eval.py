#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成三国 RAG 盲评包。

读取 outputs/R01..R18.txt（四行：题号 / 条件 / 答案 / 引用），
删掉第 2 行条件，重新编号 B01..B18 并打乱，导出：

    eval/blind_judge_A.csv   给评委 1（只含 B 编号、题目、答案、引用、空分数）
    eval/blind_judge_B.csv   给评委 2
    eval/blind_judge_C.csv   给评委 3
    eval/blind_mapping.csv   只有组织者能看：B 编号 -> 原始文件 / 条件
    eval/outputs_manifest.csv  18 个答案文件的 SHA256，用于锁定版本

用法：
    python src/blind_eval.py
    python src/blind_eval.py --seed 42 --out-dir eval

注意：
- 评委包里不能出现原始文件名、条件行、RAG/Baseline 字样。
- blind_mapping.csv 不要发给评委，也不要提交到共享仓库（会破坏盲评）。
- 前 3 条校准题由 --calibration 或本地 eval/calibration.txt 指定；
  这个配置文件不提交，避免队友从仓库反推 B 编号对应的条件。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "eval"

CONDITIONS = {"Baseline", "RAG k=3", "RAG k=5"}
PACKET_FIELDS = [
    "blind_id",
    "question_id",
    "question",
    "answer",
    "citation",
    "score",
    "comment",
]
MAPPING_FIELDS = [
    "blind_id",
    "source_file",
    "question_id",
    "condition",
    "answer_sha256",
]
MANIFEST_FIELDS = ["file", "question_id", "condition", "sha256", "bytes"]


def find_questions_file(project_root: Path = PROJECT_ROOT) -> Path:
    for path in (
        project_root / "data" / "questions.csv",
        project_root / "data" / "_upload" / "data" / "questions.csv",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "找不到 questions.csv，已检查 data/questions.csv 和 "
        "data/_upload/data/questions.csv"
    )


def load_questions(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    questions: dict[str, str] = {}
    for row in rows:
        qid = (row.get("question_id") or "").strip()
        question = (row.get("question") or "").strip()
        if qid and question:
            questions[qid] = question
    if not questions:
        raise ValueError(f"{path} 里没有可用的 question_id/question")
    return questions


def parse_output(path: Path) -> dict[str, str]:
    """严格按四行解析；答案里的换行会被拼回一行。"""
    text = path.read_text(encoding="utf-8-sig")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError(
            f"{path.name} 不足四行（实际 {len(lines)} 行）；"
            "应为：题号 / 条件 / 答案 / 引用"
        )
    qid = lines[0]
    condition = lines[1]
    citation = lines[-1]
    answer = " ".join(lines[2:-1]).strip()
    if not answer:
        answer = "（模型输出为空）"
    if condition not in CONDITIONS:
        raise ValueError(f"{path.name} 的条件行无法识别：{condition!r}")
    return {
        "source_file": path.name,
        "question_id": qid,
        "condition": condition,
        "answer": answer,
        "citation": citation,
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def leak_check(packet_path: Path) -> None:
    """评委包不能出现条件/原始文件名；出现就报错，避免白盲。"""
    text = packet_path.read_text(encoding="utf-8-sig")
    bad_tokens = ["RAG", "Baseline", ".txt"]
    found = [token for token in bad_tokens if token in text]
    if found:
        raise ValueError(
            f"{packet_path.name} 泄漏了 {found}；"
            "请检查是否把条件行或 source_file 写进了评委包"
        )
    if re.search(r"R\d{2}_", text):
        raise ValueError(f"{packet_path.name} 出现了 R01_ 这类原始文件名")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成三国 RAG 盲评包")
    parser.add_argument("--outputs-dir", default=None, help="默认 outputs/")
    parser.add_argument("--questions", default=None, help="默认 data/questions.csv")
    parser.add_argument("--out-dir", default=None, help="默认 eval/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--judges", nargs="+", default=["A", "B", "C"])
    parser.add_argument(
        "--calibration",
        nargs="*",
        default=None,
        help="放在最前面的校准题文件名；不传则读本地 eval/calibration.txt",
    )
    parser.add_argument("--expected", type=int, default=18)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    outputs_dir = (
        Path(args.outputs_dir).resolve()
        if args.outputs_dir
        else DEFAULT_OUTPUT_DIR
    )
    eval_dir = Path(args.out_dir).resolve() if args.out_dir else DEFAULT_EVAL_DIR
    questions_path = (
        Path(args.questions).resolve()
        if args.questions
        else find_questions_file()
    )

    questions = load_questions(questions_path)
    output_files = sorted(outputs_dir.glob("R[0-9][0-9]_*.txt"))
    if len(output_files) != args.expected:
        print(
            f"[警告] outputs/ 里有 {len(output_files)} 个 R*.txt，"
            f"预期 {args.expected} 个；继续执行，请确认没有缺文件。",
            file=sys.stderr,
        )
    if not output_files:
        raise SystemExit(f"[错误] {outputs_dir} 里没有 R*.txt")

    records: list[dict] = []
    for path in output_files:
        record = parse_output(path)
        record["question"] = questions.get(record["question_id"], "")
        if not record["question"]:
            raise ValueError(f"{path.name} 的题号 {record['question_id']} 不在 questions.csv 里")
        record["answer_sha256"] = sha256_text(record["answer"])
        records.append(record)

    by_name = {record["source_file"]: record for record in records}
    calibration_names = args.calibration
    if calibration_names is None:
        config_path = eval_dir / "calibration.txt"
        if config_path.is_file():
            calibration_names = [
                line.strip()
                for line in config_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        else:
            calibration_names = []
    if not calibration_names:
        print("[提示] 未指定校准题；B01–B18 全部随机。", file=sys.stderr)
    calibration = [by_name[name] for name in calibration_names if name in by_name]
    if len(calibration) != len(calibration_names):
        missing = [name for name in calibration_names if name not in by_name]
        print(f"[警告] 校准题不存在，已跳过：{missing}", file=sys.stderr)

    rest = [record for record in records if record not in calibration]
    random.Random(args.seed).shuffle(rest)
    ordered = calibration + rest
    for index, record in enumerate(ordered, start=1):
        record["blind_id"] = f"B{index:02d}"

    mapping_rows = [
        {
            "blind_id": record["blind_id"],
            "source_file": record["source_file"],
            "question_id": record["question_id"],
            "condition": record["condition"],
            "answer_sha256": record["answer_sha256"],
        }
        for record in ordered
    ]
    mapping_path = eval_dir / "blind_mapping.csv"
    write_csv(mapping_path, MAPPING_FIELDS, mapping_rows)

    for judge in args.judges:
        packet_rows = [
            {
                "blind_id": record["blind_id"],
                "question_id": record["question_id"],
                "question": record["question"],
                "answer": record["answer"],
                "citation": record["citation"],
                "score": "",
                "comment": "",
            }
            for record in ordered
        ]
        packet_path = eval_dir / f"blind_judge_{judge}.csv"
        write_csv(packet_path, PACKET_FIELDS, packet_rows)
        leak_check(packet_path)

    manifest_rows = [
        {
            "file": record["source_file"],
            "question_id": record["question_id"],
            "condition": record["condition"],
            "sha256": sha256_file(outputs_dir / record["source_file"]),
            "bytes": (outputs_dir / record["source_file"]).stat().st_size,
        }
        for record in sorted(records, key=lambda item: item["source_file"])
    ]
    write_csv(eval_dir / "outputs_manifest.csv", MANIFEST_FIELDS, manifest_rows)

    print(f"已生成 {len(ordered)} 条盲评记录")
    print(f"评委包：{eval_dir / 'blind_judge_A.csv'} 等 {len(args.judges)} 份")
    print(f"映射表：{mapping_path}（只给你看，不要发给评委/不要 commit）")
    print(f"版本清单：{eval_dir / 'outputs_manifest.csv'}")
    print("前 3 条为校准题，先让三位评委试评；其余 15 条再全量。")


if __name__ == "__main__":
    main()
