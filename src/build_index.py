#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a reusable sentence-embedding index for Sanguo chunks.

Example::

    python src/build_index.py --model bge
    python src/build_index.py --model text2vec

The generated files live under cache/indices/<corpus>/<model>/ and are
intentionally ignored by git: embeddings.npy, chunks.csv and metadata.json.

``body`` is the frozen v1 protocol used by the main experiment and by the
supplementary E1/E2/E3 runs.  ``title_body`` is the v2 retrieval ablation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from retriever import (
    PROJECT_ROOT,
    dataset_slug,
    default_index_dir,
    find_data_file,
    read_chunks,
    resolve_model_name,
)

EMBEDDING_TEXT_MODES = ("body", "title_body")
DEFAULT_EMBEDDING_TEXT_MODE = "body"


def embedding_input(chunk: dict[str, Any], text_mode: str) -> str:
    """Return the exact text sent to the embedding model for one chunk."""
    if text_mode == "body":
        return chunk["文本"]
    if text_mode == "title_body":
        title = str(chunk.get("回目", "")).strip()
        return f"【{title}】{chunk['文本']}" if title else chunk["文本"]
    raise ValueError(
        f"未知文本编码模式 {text_mode!r}，可选：{', '.join(EMBEDDING_TEXT_MODES)}"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_ordered_chunks(path: Path, chunks: list[dict[str, Any]]) -> None:
    fieldnames = list(chunks[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(chunks)


def build_index(
    chunks_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    model_name: str = "BAAI/bge-small-zh-v1.5",
    batch_size: int = 32,
    device: str = "cpu",
    local_files_only: bool = False,
    text_mode: str = DEFAULT_EMBEDDING_TEXT_MODE,
) -> Path:
    """Encode all chunks and persist a normalised vector index."""
    chunks_file = (
        Path(chunks_path).resolve()
        if chunks_path is not None
        else find_data_file("sanguo_chunks.csv")
    )
    resolved_model = resolve_model_name(model_name)
    output_dir = (
        Path(out_dir).resolve()
        if out_dir is not None
        else default_index_dir(
            resolved_model,
            PROJECT_ROOT,
            dataset=dataset_slug(chunks_file),
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks = read_chunks(chunks_file)
    print(f"[读入] {chunks_file}  {len(chunks):,} 条")
    print(f"[模型] {resolved_model}  device={device}")
    print(f"[编码文本] {text_mode}")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "缺少 sentence-transformers。请安装项目运行依赖后再试。"
        ) from exc

    model = SentenceTransformer(
        resolved_model,
        device=device,
        local_files_only=local_files_only,
    )
    embeddings = model.encode(
        [embedding_input(chunk, text_mode) for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32, copy=False)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise RuntimeError(
            f"编码结果异常：expected {(len(chunks), 'dim')}，got {embeddings.shape}"
        )

    embeddings_path = output_dir / "embeddings.npy"
    np.save(embeddings_path, embeddings)
    _write_ordered_chunks(output_dir / "chunks.csv", chunks)
    metadata = {
        "format_version": 1,
        "model_name": resolved_model,
        "chunk_count": len(chunks),
        "dimension": int(embeddings.shape[1]),
        "normalize_embeddings": True,
        "similarity": "cosine",
        "text_mode": text_mode,
        "corpus_path": str(chunks_file),
        "corpus_sha256": sha256_file(chunks_file),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[写出] {output_dir}  "
        f"{embeddings.shape[0]:,} × {embeddings.shape[1]} 维"
    )
    return output_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="为三国语料建立向量索引")
    parser.add_argument(
        "--chunks",
        default=None,
        help="默认依次查找 data/sanguo_chunks.csv 与 data/_upload/data/sanguo_chunks.csv",
    )
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--model",
        default="BAAI/bge-small-zh-v1.5",
        help="bge / text2vec 或完整 Hugging Face 模型名",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", help="cpu / cuda")
    parser.add_argument(
        "--embedding-text",
        choices=EMBEDDING_TEXT_MODES,
        default=DEFAULT_EMBEDDING_TEXT_MODE,
        help="body=仅正文；title_body=【回目】+正文",
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        build_index(
            chunks_path=args.chunks,
            out_dir=args.out_dir,
            model_name=args.model,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            text_mode=args.embedding_text,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(f"[错误] {exc}")


if __name__ == "__main__":
    main()
