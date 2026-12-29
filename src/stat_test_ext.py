# -*- coding: utf-8 -*-
"""统计检验：120题扩展集上 Baseline vs RAG 的配对比较。

只使用 auto_scores_120.csv 的 contains 二值列；自动指标不是人工事实准确率。
输出 eval/ext/stats_report_120.txt。
"""
from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "eval" / "ext" / "auto_scores_120.csv"
OUT = ROOT / "eval" / "ext" / "stats_report_120.txt"
CONDS = ("Baseline", "RAG k=3", "RAG k=5")
PAIRS = (("Baseline", "RAG k=3"), ("Baseline", "RAG k=5"), ("RAG k=3", "RAG k=5"))
N_BOOT = 10000
SEED = 42


def load() -> dict[str, dict[str, int]]:
    by: dict[str, dict[str, int]] = defaultdict(dict)
    with SCORES.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            by[row["question_id"].strip()][row["condition"].strip()] = int(row["contains"])
    return by


def exact_mcnemar(b01: int, b10: int) -> float:
    """精确双侧 McNemar：不一致对按 Binomial(n, 0.5)。"""
    n = b01 + b10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b01, b10) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_ci(by, a, b, seed=SEED, n_boot=N_BOOT):
    keys = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        s = 0
        for _ in keys:
            k = rng.choice(keys)
            s += by[k][b] - by[k][a]
        vals.append(s / len(keys))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def main() -> None:
    by = load()
    n = len(by)
    lines = []
    lines.append("120题扩展集统计检验（自动「答案包含率」二值指标）")
    lines.append("=" * 48)
    lines.append(f"样本量：{n} 题；每条件 1 条答案；配对单位=题目。")
    lines.append("注意：contains 是自动指标，不等于人工事实准确率；本文件只做统计，不替代人工抽查。")
    lines.append("")
    lines.append("描述统计")
    lines.append("--------")
    for c in CONDS:
        s = sum(by[k][c] for k in by)
        lines.append(f"{c:<10} {s:>3}/{n}  {s/n:8.2%}")
    lines.append("")
    lines.append("配对检验（精确 McNemar；差值 95% CI 为题目级 bootstrap，10,000 次）")
    lines.append("--------------------------------------------------------------")
    for a, b in PAIRS:
        b01 = sum(1 for v in by.values() if v[a] == 0 and v[b] == 1)
        b10 = sum(1 for v in by.values() if v[a] == 1 and v[b] == 0)
        diff = (b01 - b10) / n
        pval = exact_mcnemar(b01, b10)
        lo, hi = bootstrap_ci(by, a, b)
        lines.append(f"{a} vs {b}")
        lines.append(f"  b01(前0后1)={b01}  b10(前1后0)={b10}")
        lines.append(f"  差值 = {diff:+.4f}  ({diff*100:+.2f} 个百分点)")
        lines.append(f"  95% CI = [{lo:+.4f}, {hi:+.4f}]  ([{lo*100:+.2f}, {hi*100:+.2f}] 个百分点)")
        lines.append(f"  精确双侧 McNemar p = {pval:.3g}")
        lines.append("")
    lines.append("解读")
    lines.append("----")
    lines.append("1) Baseline vs RAG：RAG 在自动包含率上明显更高；方向与扩展集设计一致。")
    lines.append("2) RAG k=3 vs k=5：差值很小，不能仅凭本表断言优劣（两条件高度重叠）。")
    lines.append("3) 该检验只针对自动包含率；人工事实准确率仍以原 6 题为主，扩展 120 题做人工抽查验证。")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
