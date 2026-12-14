#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并三位评委的盲评分数，计算一致性，列出需要仲裁的条目。

输入（由 src/blind_eval.py 生成）：
    eval/blind_judge_A.csv
    eval/blind_judge_B.csv
    eval/blind_judge_C.csv
    eval/blind_mapping.csv
    eval/scoresheet.csv        （已预填 file/question_id/condition）

输出：
    eval/scores_blind.csv      B 编号 + 三人分数 + 极差 + 是否仲裁
    eval/kappa_report.txt      主数字、分对明细、仲裁清单、人话解读
    eval/scoresheet.csv        把 judge_a/b/c 填回原表（分类列不动）

用法：
    python src/kappa.py
    python src/kappa.py --judge-a eval/blind_judge_A.csv ...

说明：
- 报告只列 B 编号，不列条件/原始文件名，避免共享时破坏盲评。
- 默认优先用 sklearn.cohen_kappa_score；没装则用内置公式，结果应一致。
- 三对两两 κ + 三对平均；附 Fleiss' κ 和观察一致率作参考。
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_DIR = PROJECT_ROOT / "eval"
CATEGORIES = [1, 2, 3, 4, 5]
JUDGE_KEYS = ("judge_a", "judge_b", "judge_c")


# --------------------------------------------------------------------------- #
# 读写
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """先按 UTF-8 读；Excel 另存成 GBK 时自动回退到 GB18030。"""
    data = path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"{path} 既不是 UTF-8 也不是 GB18030 编码")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_score(value: str | None) -> int | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"无法识别的分数：{value!r}") from exc
    if number != int(number) or int(number) not in CATEGORIES:
        raise ValueError(f"分数必须是 1–5 的整数，实际为 {value!r}")
    return int(number)


def load_packet(path: Path) -> dict[str, dict[str, str]]:
    fieldnames, rows = read_csv(path)
    needed = {"blind_id", "score"}
    missing = needed.difference(fieldnames)
    if missing:
        raise ValueError(f"{path} 缺少字段：{sorted(missing)}")
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        blind_id = (row.get("blind_id") or "").strip()
        if not blind_id:
            continue
        if blind_id in result:
            raise ValueError(f"{path} 里 {blind_id} 重复")
        result[blind_id] = {
            "score": parse_score(row.get("score")),
            "comment": (row.get("comment") or "").strip(),
        }
    return result


def load_mapping(path: Path) -> dict[str, dict[str, str]]:
    fieldnames, rows = read_csv(path)
    needed = {"blind_id", "source_file", "question_id"}
    missing = needed.difference(fieldnames)
    if missing:
        raise ValueError(f"{path} 缺少字段：{sorted(missing)}")
    return {(row["blind_id"] or "").strip(): row for row in rows if row.get("blind_id")}


# --------------------------------------------------------------------------- #
# Cohen's kappa（内置实现，和 sklearn 的 labels=1..5 对齐）
# --------------------------------------------------------------------------- #
def cohen_kappa_pairs(
    pairs: list[tuple[int, int]], weighted: bool
) -> tuple[float, float, int]:
    """返回 (kappa, 观察一致率, 有效对数)。"""
    n = len(pairs)
    if n == 0:
        return float("nan"), float("nan"), 0

    k = len(CATEGORIES)
    matrix = [[0] * k for _ in range(k)]
    for left, right in pairs:
        matrix[left - 1][right - 1] += 1

    row_sums = [sum(matrix[i]) for i in range(k)]
    col_sums = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    total = sum(row_sums)
    if total == 0:
        return float("nan"), float("nan"), 0

    max_distance = (k - 1) ** 2
    numerator = 0.0
    denominator = 0.0
    for i in range(k):
        for j in range(k):
            weight = ((i - j) ** 2) / max_distance if weighted else (0.0 if i == j else 1.0)
            numerator += weight * matrix[i][j]
            denominator += weight * row_sums[i] * col_sums[j] / total

    kappa = 1.0 - numerator / denominator if denominator else float("nan")
    observed = sum(matrix[i][i] for i in range(k)) / total
    return kappa, observed, n


def fleiss_kappa(rows: list[list[int]]) -> float:
    """Fleiss' kappa；只使用三人都有分的完整条目。"""
    complete = [row for row in rows if len(row) == 3]
    if not complete:
        return float("nan")
    n_items = len(complete)
    n_raters = 3
    counts = [[0] * len(CATEGORIES) for _ in range(n_items)]
    for item_index, row in enumerate(complete):
        for score in row:
            counts[item_index][score - 1] += 1

    p_items = []
    for item_counts in counts:
        p_items.append(
            (sum(count * count for count in item_counts) - n_raters)
            / (n_raters * (n_raters - 1))
        )
    p_bar = sum(p_items) / n_items
    p_j = [
        sum(item_counts[j] for item_counts in counts) / (n_items * n_raters)
        for j in range(len(CATEGORIES))
    ]
    p_e = sum(value * value for value in p_j)
    if p_e == 1.0:
        return float("nan")
    return (p_bar - p_e) / (1.0 - p_e)


def average(values: list[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    return sum(valid) / len(valid) if valid else float("nan")


def fmt(value: float, digits: int = 3) -> str:
    return "N/A" if math.isnan(value) else f"{value:.{digits}f}"


def pct(value: float) -> str:
    return "N/A" if math.isnan(value) else f"{value * 100:.1f}%"


def interpret(kappa: float) -> str:
    if math.isnan(kappa):
        return "κ 不可计算：可能某位评委全给同一分，或有效评分不足。"
    if kappa < 0:
        return "一致性低于随机水平，评分标准需要重谈。"
    if kappa <= 0.20:
        return "一致性轻微，只能当参考，结论要保守。"
    if kappa <= 0.40:
        return "一致性一般，建议把分歧最大的条目优先仲裁。"
    if kappa <= 0.60:
        return "一致性中等，可以作为主结果，但要在报告里写清分歧。"
    if kappa <= 0.80:
        return "一致性较强，评分标准基本可用。"
    return "一致性很强，评分标准稳定。"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="合并盲评分数并计算一致性")
    parser.add_argument("--judge-a", default=None)
    parser.add_argument("--judge-b", default=None)
    parser.add_argument("--judge-c", default=None)
    parser.add_argument("--mapping", default=None)
    parser.add_argument("--scoresheet", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument("--merged", default=None)
    parser.add_argument("--no-fill", action="store_true", help="不回填 scoresheet.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    eval_dir = DEFAULT_EVAL_DIR
    judge_paths = {
        "judge_a": Path(args.judge_a) if args.judge_a else eval_dir / "blind_judge_A.csv",
        "judge_b": Path(args.judge_b) if args.judge_b else eval_dir / "blind_judge_B.csv",
        "judge_c": Path(args.judge_c) if args.judge_c else eval_dir / "blind_judge_C.csv",
    }
    mapping_path = Path(args.mapping) if args.mapping else eval_dir / "blind_mapping.csv"
    scoresheet_path = (
        Path(args.scoresheet) if args.scoresheet else eval_dir / "scoresheet.csv"
    )
    report_path = Path(args.report) if args.report else eval_dir / "kappa_report.txt"
    merged_path = Path(args.merged) if args.merged else eval_dir / "scores_blind.csv"

    mapping = load_mapping(mapping_path)
    packets = {key: load_packet(path) for key, path in judge_paths.items()}
    all_ids = sorted(mapping)

    merged_rows: list[dict] = []
    fleiss_rows: list[list[int]] = []

    for blind_id in all_ids:
        scores = {
            key: packets[key].get(blind_id, {}).get("score")
            for key in JUDGE_KEYS
        }
        available = [score for score in scores.values() if score is not None]
        spread = max(available) - min(available) if len(available) >= 2 else None
        needs_arbitration = spread is not None and spread >= 2
        merged_rows.append(
            {
                "blind_id": blind_id,
                "question_id": mapping[blind_id].get("question_id", ""),
                "judge_a": "" if scores["judge_a"] is None else scores["judge_a"],
                "judge_b": "" if scores["judge_b"] is None else scores["judge_b"],
                "judge_c": "" if scores["judge_c"] is None else scores["judge_c"],
                "range": "" if spread is None else spread,
                "needs_arbitration": "是" if needs_arbitration else "",
                "comments": " | ".join(
                    packets[key].get(blind_id, {}).get("comment", "")
                    for key in JUDGE_KEYS
                    if packets[key].get(blind_id, {}).get("comment")
                ),
            }
        )
        if all(scores[key] is not None for key in JUDGE_KEYS):
            fleiss_rows.append([scores[key] for key in JUDGE_KEYS])  # type: ignore[list-item]

    # 报告用的三对评委
    pair_specs = [
        ("judge_a", "judge_b", "简俊腾–谢炜健"),
        ("judge_a", "judge_c", "简俊腾–周浩"),
        ("judge_b", "judge_c", "谢炜健–周浩"),
    ]
    pair_results = []
    for left_key, right_key, label in pair_specs:
        pairs = [
            (packets[left_key][blind_id]["score"], packets[right_key][blind_id]["score"])
            for blind_id in all_ids
            if packets[left_key].get(blind_id, {}).get("score") is not None
            and packets[right_key].get(blind_id, {}).get("score") is not None
        ]
        kappa_weighted, observed, n = cohen_kappa_pairs(pairs, weighted=True)
        kappa_unweighted, _, _ = cohen_kappa_pairs(pairs, weighted=False)
        pair_results.append(
            {
                "label": label,
                "pairs": pairs,
                "kappa_weighted": kappa_weighted,
                "kappa_unweighted": kappa_unweighted,
                "observed": observed,
                "n": n,
            }
        )

    avg_weighted = average([row["kappa_weighted"] for row in pair_results])
    avg_unweighted = average([row["kappa_unweighted"] for row in pair_results])
    fleiss = fleiss_kappa(fleiss_rows)
    observed_all = average([row["observed"] for row in pair_results])
    arbitration = [row for row in merged_rows if row["needs_arbitration"]]
    missing = [row for row in merged_rows if not all(row[key] != "" for key in JUDGE_KEYS)]

    write_csv(merged_path, list(merged_rows[0].keys()), merged_rows)

    if not args.no_fill and scoresheet_path.is_file():
        fieldnames, rows = read_csv(scoresheet_path)
        source_to_id = {
            row.get("source_file", ""): blind_id for blind_id, row in mapping.items()
        }
        filled = 0
        for row in rows:
            blind_id = source_to_id.get((row.get("file") or "").strip())
            if not blind_id:
                print(f"[警告] scoresheet 里的 {row.get('file')} 不在 mapping 中", file=sys.stderr)
                continue
            for key in JUDGE_KEYS:
                row[key] = "" if packets[key].get(blind_id, {}).get("score") is None else str(
                    packets[key][blind_id]["score"]
                )
            filled += 1
        write_csv(scoresheet_path, fieldnames, rows)
        print(f"[回填] {scoresheet_path}（{filled} 行）")

    lines = [
        "三国 RAG 盲评一致性报告",
        "====================",
        "",
        f"评分对象：outputs/ R01–R18（v1，commit b5ce5e8）",
        f"条目总数：{len(all_ids)}；缺失评分：{len(missing)}；需仲裁：{len(arbitration)}",
        "",
        "主结果",
        "------",
        f"三对平均 Cohen's κ（二次加权） = {fmt(avg_weighted)}",
        f"三对平均 Cohen's κ（未加权）   = {fmt(avg_unweighted)}",
        f"Fleiss' κ（三人完整条目）      = {fmt(fleiss)}",
        f"平均观察一致率                 = {pct(observed_all)}",
        "",
        "分对明细",
        "--------",
        "评委对 | 二次加权 κ | 未加权 κ | 观察一致率 | 有效条目",
    ]
    for row in pair_results:
        lines.append(
            f"{row['label']} | {fmt(row['kappa_weighted'])} | "
            f"{fmt(row['kappa_unweighted'])} | "
            f"{pct(row['observed'])} | {row['n']}"
        )

    lines.extend(["", "需要仲裁（同题极差 ≥2）", "------------------------"])
    if arbitration:
        for row in arbitration:
            lines.append(
                f"{row['blind_id']}（{row['question_id']}）："
                f"{row['judge_a']} / {row['judge_b']} / {row['judge_c']}，"
                f"极差 {row['range']}"
            )
    else:
        lines.append("无。")

    if missing:
        lines.extend(["", "缺失评分（需补）", "----------------"])
        for row in missing:
            lines.append(f"{row['blind_id']}（{row['question_id']}）")

    lines.extend(
        [
            "",
            "人话解读",
            "--------",
            interpret(avg_weighted),
        ]
    )
    if missing:
        lines.append(
            f"注意：还有 {len(missing)} 条缺失，上面的 κ 只基于已完成的 "
            f"{len(all_ids) - len(missing)} 条完整条目，不能当最终结论。"
        )
    lines.extend(
        [
            "",
            "备注：报告只列 B 编号，不列条件/原始文件名；条件对应关系见 blind_mapping.csv。",
            "κ 基于 1–5 分；三档分类（正确/部分正确/错误）由组织者另行填写，不参与 κ。",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[报告] {report_path}")
    print(f"[合并] {merged_path}")
    print(f"主结果：平均二次加权 κ = {fmt(avg_weighted)}；需仲裁 {len(arbitration)} 条")


if __name__ == "__main__":
    main()
