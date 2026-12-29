#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate retrieval on the Sanguo main set, expansion sets or Xiyou (H3).

Metrics are macro-averaged over questions:

* Recall@k = mean_q(|gold_q ∩ top_k(q)| / |gold_q|)
* Hit@k   = fraction of questions with at least one gold chunk in top-k
* MRR     = mean_q(1 / rank of first gold chunk), or 0 when none is retrieved

The report also includes supporting per-question rows. The headline selection
uses Recall@3, exactly as specified in the project task sheet.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from build_index import (
    DEFAULT_EMBEDDING_TEXT_MODE,
    EMBEDDING_TEXT_MODES,
    build_index,
)
from retriever import (
    PROJECT_ROOT,
    Retriever,
    dataset_slug,
    find_data_file,
    resolve_model_name,
    safe_model_slug,
)

MODELS = (
    "BAAI/bge-small-zh-v1.5",
    "shibing624/text2vec-base-chinese",
)

REPORT_TITLES = {
    "sanguo": "三国演义检索评测报告",
    "xiyou": "西游记零样本迁移检索评测报告（H3）",
}
TOP5_COLUMNS = ("question_id", "rank", "chunk_id", "score", "回目", "文本")


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str


@dataclass(frozen=True)
class QuestionScore:
    question_id: str
    question: str
    gold_ids: tuple[str, ...]
    first_relevant_rank: int | None
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    top_ids: tuple[str, ...]


@dataclass(frozen=True)
class ModelScore:
    model_name: str
    questions: tuple[QuestionScore, ...]
    recall_at_3: float
    recall_at_5: float
    mrr: float
    hit_at_3: float
    hit_at_5: float
    micro_recall_at_3: float
    micro_recall_at_5: float


def read_questions(path: Path) -> list[Question]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"question_id", "question"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} 缺少字段：{', '.join(sorted(missing))}")
        questions = [
            Question(
                question_id=(row.get("question_id") or "").strip(),
                text=(row.get("question") or "").strip(),
            )
            for row in reader
        ]
    if not questions or any(not q.question_id or not q.text for q in questions):
        raise ValueError(f"{path} 的题目为空或字段不完整")
    return questions


def read_qrels(path: Path) -> dict[str, tuple[str, ...]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"question_id", "chunk_id"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} 缺少字段：{', '.join(sorted(missing))}")
        grouped: dict[str, list[str]] = {}
        for row in reader:
            relevance = str(row.get("relevance", "1")).strip()
            if relevance not in {"", "1", "1.0"}:
                continue
            qid = (row.get("question_id") or "").strip()
            chunk_id = (row.get("chunk_id") or "").strip()
            if qid and chunk_id:
                grouped.setdefault(qid, []).append(chunk_id)
    return {
        qid: tuple(dict.fromkeys(chunk_ids))
        for qid, chunk_ids in grouped.items()
    }


def _recall_at(ranked_ids: Iterable[str], gold: set[str], k: int) -> float:
    top = set(list(ranked_ids)[:k])
    return len(top.intersection(gold)) / len(gold)


def index_matches_config(
    index_dir: Path,
    model_name: str,
    text_mode: str,
) -> bool:
    """Treat old caches without text_mode as v1 body-only indexes."""
    metadata_path = index_dir / "metadata.json"
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    indexed_mode = str(metadata.get("text_mode") or "body")
    indexed_model = resolve_model_name(str(metadata.get("model_name", "")))
    return indexed_model == model_name and indexed_mode == text_mode


def score_retrieval(
    model_name: str,
    questions: list[Question],
    gold_by_question: dict[str, tuple[str, ...]],
    retriever: Retriever,
    max_k: int = 5,
) -> tuple[ModelScore, dict[str, list[dict[str, Any]]]]:
    rows: list[QuestionScore] = []
    all_hits: dict[str, list[dict[str, Any]]] = {}

    for question in questions:
        gold_list = gold_by_question.get(question.question_id, ())
        if not gold_list:
            raise ValueError(f"题目 {question.question_id} 没有 gold chunk_id")
        gold = set(gold_list)
        hits = retriever.search(question.text, top_k=max_k)
        ranked_ids = [str(hit["chunk_id"]) for hit in hits]
        ranks = [rank for rank, chunk_id in enumerate(ranked_ids, start=1) if chunk_id in gold]
        first_rank = min(ranks) if ranks else None
        rows.append(
            QuestionScore(
                question_id=question.question_id,
                question=question.text,
                gold_ids=gold_list,
                first_relevant_rank=first_rank,
                recall_at_3=_recall_at(ranked_ids, gold, 3),
                recall_at_5=_recall_at(ranked_ids, gold, 5),
                reciprocal_rank=(1.0 / first_rank) if first_rank else 0.0,
                top_ids=tuple(ranked_ids),
            )
        )
        all_hits[question.question_id] = hits

    count = len(rows)
    total_gold = sum(len(row.gold_ids) for row in rows)
    hit3 = sum(len(set(row.top_ids[:3]).intersection(row.gold_ids)) for row in rows)
    hit5 = sum(len(set(row.top_ids[:5]).intersection(row.gold_ids)) for row in rows)
    summary = ModelScore(
        model_name=model_name,
        questions=tuple(rows),
        recall_at_3=sum(row.recall_at_3 for row in rows) / count,
        recall_at_5=sum(row.recall_at_5 for row in rows) / count,
        mrr=sum(row.reciprocal_rank for row in rows) / count,
        hit_at_3=sum(
            bool(set(row.top_ids[:3]).intersection(row.gold_ids)) for row in rows
        )
        / count,
        hit_at_5=sum(
            bool(set(row.top_ids[:5]).intersection(row.gold_ids)) for row in rows
        )
        / count,
        micro_recall_at_3=hit3 / total_gold,
        micro_recall_at_5=hit5 / total_gold,
    )
    return summary, all_hits


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def write_top5_csv(
    path: Path,
    questions: list[Question],
    hits_by_question: dict[str, list[dict[str, Any]]],
) -> None:
    """Export the live top-5 ranking with source text for E2 noise authoring."""
    rows: list[dict[str, Any]] = []
    for question in questions:
        hits = hits_by_question.get(question.question_id, [])
        if len(hits) < 5:
            raise ValueError(f"题目 {question.question_id} 不足 5 条检索结果")
        for hit in hits[:5]:
            rows.append(
                {
                    "question_id": question.question_id,
                    "rank": int(hit["rank"]),
                    "chunk_id": str(hit["chunk_id"]),
                    "score": f"{float(hit['score']):.8f}",
                    "回目": str(hit.get("chapter") or ""),
                    "文本": str(hit.get("text") or ""),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TOP5_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Top-5] {path}  {len(rows)} 行")


def render_report(
    scores: list[ModelScore],
    chunk_count: int,
    text_mode: str = DEFAULT_EMBEDDING_TEXT_MODE,
    title: str = "三国演义检索评测报告",
) -> tuple[str, ModelScore]:
    ranked_models = sorted(
        scores,
        key=lambda score: (score.recall_at_3, score.mrr, score.recall_at_5),
        reverse=True,
    )
    chosen = ranked_models[0]
    runner_up = ranked_models[1] if len(ranked_models) > 1 else None

    lines = [
        title,
        "=" * max(len(title), 20),
        "",
        f"语料 chunk 数：{chunk_count}",
        f"评测题数：{len(chosen.questions)}",
        f"被编码文本：{text_mode}",
        "相似度：余弦相似度（向量已 L2 归一化）",
        f"Recall@k：先逐题计算 gold 命中比例，再对 {len(chosen.questions)} 题取宏平均。",
        "Hit@k：只要前 k 段至少命中 1 个 gold，该题记为 1。",
        f"MRR：首个 gold 段排名的倒数，{len(chosen.questions)} 题取平均；未命中记 0。",
        "",
        "汇总",
        "----",
        "模型 | Recall@3 | Recall@5 | MRR | Hit@3 | Hit@5 | 微平均 Recall@3 | 微平均 Recall@5",
    ]
    for score in scores:
        lines.append(
            f"{score.model_name} | {_pct(score.recall_at_3)} | "
            f"{_pct(score.recall_at_5)} | {score.mrr:.4f} | "
            f"{_pct(score.hit_at_3)} | {_pct(score.hit_at_5)} | "
            f"{_pct(score.micro_recall_at_3)} | {_pct(score.micro_recall_at_5)}"
        )

    for score in scores:
        lines.extend(
            [
                "",
                f"逐题明细：{score.model_name}",
                "-" * (8 + len(score.model_name)),
                "题号 | Recall@3 | Recall@5 | 首个相关排名 | Top-5 chunk_id | gold chunk_id",
            ]
        )
        for row in score.questions:
            first_rank = str(row.first_relevant_rank) if row.first_relevant_rank else "未命中"
            lines.append(
                f"{row.question_id} | {_pct(row.recall_at_3)} | "
                f"{_pct(row.recall_at_5)} | {first_rank} | "
                f"{' '.join(row.top_ids[:5])} | {' '.join(row.gold_ids)}"
            )

    lines.extend(["", "选型"])
    if runner_up is None:
        lines.append(f"仅评测了一个模型：{chosen.model_name}。")
    else:
        delta = (chosen.recall_at_3 - runner_up.recall_at_3) * 100
        lines.append(
            f"按 Recall@3 排序，{chosen.model_name} 领先 "
            f"{runner_up.model_name} {delta:.2f} 个百分点。"
        )
        if delta >= 3:
            lines.append("差距达到任务单规定的 3 个百分点，选型已确定。")
        else:
            lines.append("差距不足 3 个百分点；仍按单一指标 Recall@3 选较高的模型，并如实记录差距。")

    duplicate_rankers = [
        score
        for score in scores
        if any(
            len(set(row.top_ids[:5]).intersection(row.gold_ids)) == 0
            for row in score.questions
        )
    ]
    if duplicate_rankers:
        examples = []
        for score in duplicate_rankers:
            missed = [
                row.question_id
                for row in score.questions
                if not set(row.top_ids[:5]).intersection(row.gold_ids)
            ]
            examples.append(f"{score.model_name}: {', '.join(missed)}")
        lines.append("Top-5 未命中题目（如实保留）：" + "；".join(examples))

    if runner_up is None:
        conclusion = f"本次仅评测 {chosen.model_name}；未进行多模型选型。"
    else:
        delta = (chosen.recall_at_3 - runner_up.recall_at_3) * 100
        conclusion = (
            f"最终选 {chosen.model_name}，因为 Recall@3 高 {delta:.2f} 个百分点。"
        )
    lines.append(conclusion)
    return "\n".join(lines) + "\n", chosen


def _font_path() -> str:
    candidates = (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError("找不到可显示中文的 Windows 字体（微软雅黑或黑体）")


def _wrap(draw: Any, text: str, font: Any, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        trial = current + char
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines


def render_top3_screenshot(
    path: Path,
    score: ModelScore,
    hits: list[dict[str, Any]],
) -> None:
    """Render the actual live ranking as a legible PNG for the report."""
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (1600, 1320), "#0b1220")
    draw = ImageDraw.Draw(canvas)
    font_path = _font_path()
    title_font = ImageFont.truetype(font_path, 48)
    subtitle_font = ImageFont.truetype(font_path, 25)
    body_font = ImageFont.truetype(font_path, 27)
    meta_font = ImageFont.truetype(font_path, 22)

    draw.rounded_rectangle((55, 45, 1545, 1275), radius=28, fill="#111c31")
    draw.text((95, 82), "三国演义 · 检索 Top-3", font=title_font, fill="#f8fafc")
    draw.text(
        (98, 146),
        f"模型：{score.model_name}   |   相似度：余弦",
        font=subtitle_font,
        fill="#93c5fd",
    )

    question = score.questions[0].question
    draw.rounded_rectangle((95, 205, 1505, 300), radius=18, fill="#172554")
    draw.text((120, 232), f"问题  {question}", font=body_font, fill="#dbeafe")

    y = 335
    for hit in hits[:3]:
        draw.rounded_rectangle((95, y, 1505, y + 285), radius=18, fill="#f8fafc")
        draw.text(
            (122, y + 23),
            f"Top {hit['rank']}   chunk_id = {hit['chunk_id']}",
            font=body_font,
            fill="#0f172a",
        )
        draw.text(
            (1060, y + 20),
            f"相似度  {hit['score']:.4f}",
            font=meta_font,
            fill="#b91c1c",
        )
        preview = hit["text"].replace("\n", " ")
        if len(preview) > 150:
            preview = preview[:150] + "……"
        wrapped = _wrap(draw, preview, meta_font, 1330)
        for line_no, line in enumerate(wrapped[:6]):
            draw.text(
                (122, y + 76 + line_no * 31),
                line,
                font=meta_font,
                fill="#334155",
            )
        y += 305

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", optimize=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="计算三国检索 Recall / MRR")
    parser.add_argument("--chunks", default=None)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--qrels", default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODELS),
        help="默认评测 bge 与 text2vec",
    )
    parser.add_argument("--index-root", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--embedding-text",
        choices=EMBEDDING_TEXT_MODES,
        default=DEFAULT_EMBEDDING_TEXT_MODE,
        help="建索引时编码的文本：body=仅正文；title_body=【回目】+正文",
    )
    parser.add_argument("--report", default=None)
    parser.add_argument(
        "--report-title",
        default=None,
        help="报告标题；默认按语料自动识别（三国 / 西游记）",
    )
    parser.add_argument(
        "--top5-csv",
        default=None,
        help="把选中模型的逐题 Top-5 导出为 CSV（E2 噪声素材前置）",
    )
    parser.add_argument("--screenshot", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-screenshot", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        chunks_path = (
            Path(args.chunks).resolve()
            if args.chunks
            else find_data_file("sanguo_chunks.csv")
        )
        questions_path = (
            Path(args.questions).resolve()
            if args.questions
            else find_data_file("questions.csv")
        )
        qrels_path = (
            Path(args.qrels).resolve()
            if args.qrels
            else find_data_file("qrels.csv")
        )
        report_path = (
            Path(args.report).resolve()
            if args.report
            else PROJECT_ROOT / "eval" / "recall_report.txt"
        )
        index_root = (
            Path(args.index_root).resolve()
            if args.index_root
            else PROJECT_ROOT / "cache" / "indices"
        )
        corpus_slug = dataset_slug(chunks_path)

        questions = read_questions(questions_path)
        qrels = read_qrels(qrels_path)
        scores: list[ModelScore] = []
        hits_by_model: dict[str, dict[str, list[dict[str, Any]]]] = {}
        chunk_count = 0

        for raw_model in args.models:
            model_name = resolve_model_name(raw_model)
            index_dir = index_root / corpus_slug / safe_model_slug(model_name)
            required = (
                index_dir / "embeddings.npy",
                index_dir / "chunks.csv",
                index_dir / "metadata.json",
            )
            index_ready = all(path.is_file() for path in required) and (
                index_matches_config(index_dir, model_name, args.embedding_text)
            )
            if not index_ready:
                print(f"[建索引] {model_name}")
                build_index(
                    chunks_path=chunks_path,
                    out_dir=index_dir,
                    model_name=model_name,
                    batch_size=args.batch_size,
                    device=args.device,
                    local_files_only=args.local_files_only,
                    text_mode=args.embedding_text,
                )
            print(f"[评测] {model_name}")
            retriever = Retriever(
                model_name,
                index_dir=index_dir,
                device=args.device,
                local_files_only=args.local_files_only,
            )
            chunk_count = len(retriever.chunks)
            score, hits = score_retrieval(
                model_name,
                questions,
                qrels,
                retriever,
                max_k=5,
            )
            scores.append(score)
            hits_by_model[model_name] = hits
            print(
                f"       Recall@3={_pct(score.recall_at_3)}  "
                f"Recall@5={_pct(score.recall_at_5)}  MRR={score.mrr:.4f}"
            )

        report, chosen = render_report(
            scores,
            chunk_count,
            text_mode=args.embedding_text,
            title=args.report_title
            or REPORT_TITLES.get(corpus_slug, f"{corpus_slug} 检索评测报告"),
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        print(f"[报告] {report_path}")

        if args.top5_csv:
            write_top5_csv(
                Path(args.top5_csv).resolve(),
                questions,
                hits_by_model[chosen.model_name],
            )

        if not args.no_screenshot:
            screenshot_path = (
                Path(args.screenshot).resolve()
                if args.screenshot
                else PROJECT_ROOT
                / "screenshots"
                / f"top3_{safe_model_slug(chosen.model_name)}_q1.png"
            )
            first_qid = questions[0].question_id
            render_top3_screenshot(
                screenshot_path,
                chosen,
                hits_by_model[chosen.model_name][first_qid],
            )
            print(f"[截图] {screenshot_path}")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(f"[错误] {exc}")


if __name__ == "__main__":
    main()
