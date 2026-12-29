#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vector retrieval for the Sanguo RAG experiments.

The public API is intentionally small so the generation stage can import it::

    from retriever import retrieve
    hits = retrieve("关羽在华容道放走了谁？", top_k=3)

Each hit is a dict containing rank, chunk_id, score, text and the optional
chapter metadata.  Embeddings use cosine similarity (normalised dot product).
Index metadata is checked against both the requested model and text mode so a
v2 ablation index cannot silently be used as the frozen v1 body index.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ALIASES = {
    "bge": "BAAI/bge-small-zh-v1.5",
    "bge-small-zh-v1.5": "BAAI/bge-small-zh-v1.5",
    "text2vec": "shibing624/text2vec-base-chinese",
    "text2vec-base-chinese": "shibing624/text2vec-base-chinese",
}
DEFAULT_MODELS = (
    "BAAI/bge-small-zh-v1.5",
    "shibing624/text2vec-base-chinese",
)

_RETRIEVER_CACHE: dict[tuple[str, str, str, str], "Retriever"] = {}
INDEX_TEXT_MODES = ("body", "title_body")


def resolve_model_name(model_name: str) -> str:
    """Resolve a short CLI alias while leaving full Hugging Face names intact."""
    key = model_name.strip()
    return MODEL_ALIASES.get(key.lower(), key)


def safe_model_slug(model_name: str) -> str:
    resolved = resolve_model_name(model_name)
    return resolved.lower().replace("\\", "-").replace("/", "-").replace("--", "-")


def dataset_slug(path: str | Path) -> str:
    """Derive a stable corpus folder name, e.g. xiyou_chunks.csv -> xiyou."""
    stem = Path(path).stem.lower()
    if stem.endswith("_chunks"):
        stem = stem[: -len("_chunks")]
    slug = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", stem).strip("-")
    return slug or "corpus"


def default_index_dir(
    model_name: str,
    project_root: Path = PROJECT_ROOT,
    dataset: str = "sanguo",
) -> Path:
    return project_root / "cache" / "indices" / dataset / safe_model_slug(model_name)


def find_data_file(filename: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Prefer the canonical data directory, then the uploaded-data fallback."""
    candidates = (
        project_root / "data" / filename,
        project_root / "data" / "_upload" / "data" / filename,
    )
    for path in candidates:
        if path.is_file():
            return path
    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(f"找不到 {filename}，已检查：\n{checked}")


def read_chunks(path: str | Path) -> list[dict[str, Any]]:
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"chunk_id", "文本"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} 缺少字段：{', '.join(sorted(missing))}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{csv_path} 没有数据行")

    seen: set[str] = set()
    for row in rows:
        chunk_id = (row.get("chunk_id") or "").strip()
        text = (row.get("文本") or "").strip()
        if not chunk_id or not text:
            raise ValueError(f"{csv_path} 中存在空的 chunk_id 或文本")
        if chunk_id in seen:
            raise ValueError(f"{csv_path} 中存在重复 chunk_id：{chunk_id}")
        seen.add(chunk_id)
        row["chunk_id"] = chunk_id
        row["文本"] = text
    return rows


class Retriever:
    """Load a persisted index once and answer top-k similarity queries."""

    def __init__(
        self,
        model_name: str,
        index_dir: str | Path | None,
        device: str = "cpu",
        local_files_only: bool = False,
        text_mode: str = "body",
    ) -> None:
        self.model_name = resolve_model_name(model_name)
        if text_mode not in INDEX_TEXT_MODES:
            raise ValueError(
                f"未知文本编码模式 {text_mode!r}，可选：{', '.join(INDEX_TEXT_MODES)}"
            )
        self.text_mode = text_mode
        self.index_dir = (
            Path(index_dir).resolve()
            if index_dir is not None
            else default_index_dir(self.model_name).resolve()
        )
        self.device = device
        self.local_files_only = local_files_only

        embeddings_path = self.index_dir / "embeddings.npy"
        chunks_path = self.index_dir / "chunks.csv"
        metadata_path = self.index_dir / "metadata.json"
        for path in (embeddings_path, chunks_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"索引文件不存在：{path}\n"
                    "先运行：python src/build_index.py "
                    f"--model {self.model_name}"
                )

        with metadata_path.open("r", encoding="utf-8") as handle:
            self.metadata = json.load(handle)
        indexed_model = resolve_model_name(str(self.metadata.get("model_name", "")))
        if indexed_model != self.model_name:
            raise ValueError(
                f"索引模型是 {indexed_model}，但请求的是 {self.model_name}；"
                "请给每个模型使用独立目录或重新建索引。"
            )
        # Early v1 indexes predate the metadata field and therefore mean body.
        indexed_mode = str(self.metadata.get("text_mode") or "body")
        if indexed_mode != self.text_mode:
            raise ValueError(
                f"索引口径是 {indexed_mode}，但请求的是 {self.text_mode}：{self.index_dir}；"
                "请重新运行 build_index.py --embedding-text "
                f"{self.text_mode}，不要混用 v1 正文索引与 v2 回目拼接索引。"
            )

        self.embeddings = np.load(embeddings_path, mmap_mode="r")
        self.chunks = read_chunks(chunks_path)
        if len(self.chunks) != self.embeddings.shape[0]:
            raise ValueError(
                f"索引不一致：{len(self.chunks)} 条文本，"
                f"{self.embeddings.shape[0]} 条向量"
            )

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "缺少 sentence-transformers。请安装项目运行依赖后再试。"
            ) from exc

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            local_files_only=self.local_files_only,
        )

    def search(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")
        if top_k < 1:
            raise ValueError("top_k 必须至少为 1")
        if top_k > len(self.chunks):
            raise ValueError(
                f"top_k={top_k} 超过索引条数 {len(self.chunks)}"
            )

        query_vector = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scores = np.asarray(self.embeddings, dtype=np.float32) @ query_vector.astype(
            np.float32
        )
        # Original row order is the deterministic tie-breaker.
        order = np.lexsort((np.arange(scores.size), -scores))[:top_k]

        hits: list[dict[str, Any]] = []
        for rank, index in enumerate(order, start=1):
            chunk = self.chunks[int(index)]
            hits.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "score": float(scores[index]),
                    "text": chunk["文本"],
                    "chapter": chunk.get("回目", ""),
                    "section": chunk.get("段号", ""),
                }
            )
        return hits


def get_retriever(
    model_name: str = "BAAI/bge-small-zh-v1.5",
    index_dir: str | Path | None = None,
    device: str = "cpu",
    local_files_only: bool = False,
    text_mode: str = "body",
) -> Retriever:
    """Return a process-local cached retriever for repeated application calls."""
    resolved_model = resolve_model_name(model_name)
    resolved_index = (
        Path(index_dir).resolve()
        if index_dir is not None
        else default_index_dir(resolved_model).resolve()
    )
    key = (str(resolved_index), resolved_model, device, text_mode)
    retriever = _RETRIEVER_CACHE.get(key)
    if retriever is None:
        retriever = Retriever(
            resolved_model,
            resolved_index,
            device=device,
            local_files_only=local_files_only,
            text_mode=text_mode,
        )
        _RETRIEVER_CACHE[key] = retriever
    return retriever


def retrieve(
    question: str,
    top_k: int = 5,
    model_name: str = "BAAI/bge-small-zh-v1.5",
    index_dir: str | Path | None = None,
    device: str = "cpu",
    local_files_only: bool = False,
    text_mode: str = "body",
) -> list[dict[str, Any]]:
    """Return top-k chunks with chunk_id, cosine score and source text."""
    retriever = get_retriever(
        model_name=model_name,
        index_dir=index_dir,
        device=device,
        local_files_only=local_files_only,
        text_mode=text_mode,
    )
    return retriever.search(question, top_k=top_k)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="检索《三国演义》相关段落")
    parser.add_argument("question", help="待检索的问题")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--model",
        default="BAAI/bge-small-zh-v1.5",
        help="bge / text2vec 或完整 Hugging Face 模型名",
    )
    parser.add_argument("--index-dir", default=None)
    parser.add_argument("--device", default="cpu", help="cpu / cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--embedding-text",
        choices=INDEX_TEXT_MODES,
        default="body",
        help="索引口径：body=v1 正文（默认）；title_body=v2 消融",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        hits = retrieve(
            args.question,
            top_k=args.top_k,
            model_name=args.model,
            index_dir=args.index_dir,
            device=args.device,
            local_files_only=args.local_files_only,
            text_mode=args.embedding_text,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(f"[错误] {exc}")

    print(f"问题：{args.question}")
    print(f"模型：{resolve_model_name(args.model)}")
    print(f"编码口径：{args.embedding_text}")
    for hit in hits:
        preview = hit["text"].replace("\n", " ")[:100]
        print(
            f"{hit['rank']}. {hit['chunk_id']}  "
            f"相似度={hit['score']:.6f}  {preview}"
        )


if __name__ == "__main__":
    main()
