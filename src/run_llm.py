#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generation stage for the Sanguo RAG experiments.

Produces the 18 answer files (6 questions x 3 conditions) required by
``docs/四周计划.md`` and ``docs/实验矩阵与结果表.xlsx``:

    outputs/R01_Q1_base.txt     no retrieved context (Baseline)
    outputs/R02_Q1_RAG_k3.txt   top-3 chunks in the prompt
    outputs/R03_Q1_RAG_k5.txt   top-5 chunks in the prompt
    ...
    outputs/R18_Q6_RAG_k5.txt

Every file has exactly four lines: 题号 / 条件 / 答案 / 引用.

The two conditions share ONE prompt template; only the 资料 block differs.
That is the whole point of the experiment, so do not split it into two
templates.

Usage
-----
    # 0) 建索引（只需一次；索引在本机，不提交）
    python src/build_index.py --model BAAI/bge-small-zh-v1.5

    # 1) 先空跑，确认检索和文件命名都对，不下载模型
    python src/run_llm.py --dry-run --limit 1

    # 2) 真跑 1 条看看输出质量
    python src/run_llm.py --limit 1

    # 3) 全量 18 条
    python src/run_llm.py

    # 断点续跑：已存在的文件自动跳过
    python src/run_llm.py --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_PATH = OUTPUT_DIR / "_run_log.jsonl"

SEED = 42
MAX_NEW_TOKENS = 220
DEFAULT_LLM = "Qwen/Qwen2-0.5B-Instruct"
DEFAULT_RETRIEVER_MODEL = "BAAI/bge-small-zh-v1.5"

# (文件名后缀, 条件名写进第二行, 检索 k；0 表示不检索)
CONDITIONS = [
    ("base", "Baseline", 0),
    ("RAG_k3", "RAG k=3", 3),
    ("RAG_k5", "RAG k=5", 5),
]

CHUNK_ID_RE = re.compile(r"\b(\d{3}-\d{2})\b")

# 唯一模板：两个条件只改 {context_block}。
PROMPT_TEMPLATE = """你是《三国演义》的阅读助手。

规则：
1. 如果下面提供了参考资料，你必须依据参考资料作答，并在答案末尾写出你所依据的段落编号（形如 050-07）。
2. 如果没有提供参考资料，就凭你自己的知识直接回答，并在答案末尾写「无引用」。
3. 答案控制在 150 字以内，直接给结论，不要复述题目。

【参考资料】
{context_block}

【示例】
问题：吕布最后死在谁手里？
答案：曹操下令将吕布缢死。（依据 019-08）

【问题】
{question}

【答案】"""

NO_CONTEXT_BLOCK = "（本次未提供参考资料）"


# --------------------------------------------------------------------------- #
# 读取题目
# --------------------------------------------------------------------------- #
def find_questions_file() -> Path:
    """data/questions.csv 优先，其次 data/_upload/data/questions.csv。"""
    for path in (
        PROJECT_ROOT / "data" / "questions.csv",
        PROJECT_ROOT / "data" / "_upload" / "data" / "questions.csv",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "找不到 questions.csv，已检查：\n"
        "  - data/questions.csv\n"
        "  - data/_upload/data/questions.csv"
    )


def load_questions(limit: int | None = None) -> list[dict[str, str]]:
    path = find_questions_file()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            {k.strip(): (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]
    rows = [r for r in rows if r.get("question")]
    if limit is not None:
        rows = rows[:limit]
    return rows


# --------------------------------------------------------------------------- #
# 组装 prompt
# --------------------------------------------------------------------------- #
def build_context_block(hits: list[dict]) -> str:
    """把检索到的段落拼成带编号的资料块；没有命中就给空标记。"""
    if not hits:
        return NO_CONTEXT_BLOCK
    lines = []
    for hit in hits:
        text = " ".join(hit["text"].split())  # 去掉换行，避免串行
        lines.append(f"[{hit['chunk_id']}]（{hit.get('chapter', '')}）{text}")
    return "\n\n".join(lines)


def build_prompt(question: str, hits: list[dict]) -> str:
    return PROMPT_TEMPLATE.format(
        context_block=build_context_block(hits), question=question
    )


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def load_model(model_name: str, device: str):
    """延迟导入，保证 --dry-run 不需要装 torch/transformers。"""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "缺少 transformers 或 torch。先运行：\n"
            "    pip install torch transformers"
        ) from exc

    torch.manual_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return torch, tokenizer, model


def generate(torch, tokenizer, model, prompt: str, device: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,          # temperature = 0
            num_beams=1,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# --------------------------------------------------------------------------- #
# 写文件
# --------------------------------------------------------------------------- #
def clean_answer(text: str) -> str:
    """压成单行，去掉可能残留的模板标记。"""
    text = text.replace("【答案】", " ").strip()
    return " ".join(text.split())


def extract_citations(answer: str, hits: list[dict]) -> list[str]:
    """从模型答案里找出它引用的 chunk_id，保持检索顺序。"""
    found = set(CHUNK_ID_RE.findall(answer))
    ordered = [h["chunk_id"] for h in hits if h["chunk_id"] in found]
    # 模型可能编出检索结果之外编号，附在后面，便于王鑫淮判「引用是否真实」
    extra = sorted(found - {h["chunk_id"] for h in hits})
    return ordered + extra


def write_answer(path: Path, qid: str, cond_name: str, answer: str, cites: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(
        [
            qid,
            cond_name,
            answer or "（模型输出为空）",
            " ".join(cites) if cites else "无",
        ]
    )
    path.write_text(body + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(args) -> int:
    questions = load_questions(limit=args.limit)
    if not questions:
        print("[错误] questions.csv 里没有可用的题目", file=sys.stderr)
        return 1

    print(f"题目数：{len(questions)}　条件数：{len(CONDITIONS)}　"
          f"预计产出 {len(questions) * len(CONDITIONS)} 个文件")

    from retriever import retrieve  # 同目录模块

    torch = tokenizer = model = None
    if not args.dry_run:
        print(f"加载模型 {args.model}（{args.device}）…")
        torch, tokenizer, model = load_model(args.model, args.device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_handle = LOG_PATH.open("a", encoding="utf-8")

    made = skipped = failed = 0
    total = len(questions) * len(CONDITIONS)
    index = 0

    for q_pos, row in enumerate(questions):
        qid = row.get("question_id") or f"Q{q_pos + 1}"
        question = row["question"]

        # 一次检索取到最大 k，两个 RAG 条件共用，省时间也保证排序一致
        try:
            hits = retrieve(
                question,
                top_k=args.top_k,
                model_name=args.retriever_model,
                index_dir=args.index_dir,
                device=args.retriever_device,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"[错误] 检索失败：{exc}", file=sys.stderr)
            print("       先建索引：python src/build_index.py "
                  f"--model {args.retriever_model}", file=sys.stderr)
            log_handle.close()
            return 2

        for c_idx, (cond_suffix, cond_name, k) in enumerate(CONDITIONS, start=1):
            index += 1
            number = q_pos * 3 + c_idx
            filename = f"R{number:02d}_{qid}_{cond_suffix}.txt"
            out_path = OUTPUT_DIR / filename

            if args.resume and out_path.is_file() and out_path.stat().st_size > 0:
                skipped += 1
                print(f"[{index}/{total}] 跳过（已存在） {filename}")
                continue

            used_hits = hits[:k] if k else []
            prompt = build_prompt(question, used_hits)

            started = time.time()
            try:
                if args.dry_run:
                    answer = f"[DRY RUN] 已检索 {len(used_hits)} 段，未调用模型"
                    cites = []
                else:
                    answer = clean_answer(generate(torch, tokenizer, model, prompt, args.device))
                    cites = extract_citations(answer, used_hits)
            except Exception as exc:  # 单条失败不影响整批
                failed += 1
                print(f"[{index}/{total}] 失败 {filename}：{type(exc).__name__} {exc}",
                      file=sys.stderr)
                continue

            write_answer(out_path, qid, cond_name, answer, cites)
            made += 1
            cost = time.time() - started
            print(f"[{index}/{total}] {filename}  {cost:5.1f}s  {answer[:40]}")

            log_handle.write(json.dumps({
                "file": filename,
                "question_id": qid,
                "condition": cond_name,
                "k": k,
                "retrieved": [h["chunk_id"] for h in used_hits],
                "scores": [round(h["score"], 6) for h in used_hits],
                "citations": cites,
                "answer": answer,
                "prompt_chars": len(prompt),
                "seconds": round(cost, 2),
                "model": args.model,
                "retriever_model": args.retriever_model,
            }, ensure_ascii=False) + "\n")
            log_handle.flush()

    log_handle.close()
    print(f"\n完成：新写 {made} 个，跳过 {skipped} 个，失败 {failed} 个")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"运行日志：{LOG_PATH}")

    if failed:
        print("\n有失败的条目。先用 --limit 1 复现单条，再全量重跑（--resume 不会重复做已完成的）。",
              file=sys.stderr)
        return 3
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="跑三国 RAG 主实验，产出 outputs/ 里 18 个答案文件")
    parser.add_argument("--model", default=DEFAULT_LLM,
                        help=f"生成模型，默认 {DEFAULT_LLM}")
    parser.add_argument("--retriever-model", default=DEFAULT_RETRIEVER_MODEL,
                        help=f"向量模型，默认 {DEFAULT_RETRIEVER_MODEL}")
    parser.add_argument("--index-dir", default=None,
                        help="索引目录，默认 cache/indices/sanguo/<模型>")
    parser.add_argument("--top-k", type=int, default=5,
                        help="一次检索取多少段；两个 RAG 条件都从这里切，默认 5")
    parser.add_argument("--device", default="cpu", help="cpu / cuda")
    parser.add_argument("--retriever-device", default="cpu", help="检索用的设备")
    parser.add_argument("--limit", type=int, default=None,
                        help="只跑前 N 道题，用于冒烟测试")
    parser.add_argument("--dry-run", action="store_true",
                        help="只检索不生成，验证流程和文件命名")
    parser.add_argument("--resume", action="store_true",
                        help="跳过 outputs/ 里已存在的文件")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.top_k < 5 and not args.dry_run:
        print("[提示] --top-k 小于 5，RAG k=5 这一档会拿不到 5 段", file=sys.stderr)
    try:
        sys.exit(run(args))
    except KeyboardInterrupt:
        sys.exit("\n已中断。下次加 --resume 接着跑。")


if __name__ == "__main__":
    main()
