#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自动评分 v2：在 strict 字符串包含之外，增加数字/别称/短答归一化的宽松口径。

不修改任何模型输出、题目或 gold；只读取已有答案重算指标。
输出：
  eval/ext/auto_scores_120_v2.csv
  eval/ext/auto_report_120_v2.txt
  eval/ext/stats_report_120_v2.txt
  eval/ext/qwen15b_v2_scores.csv / qwen15b_v2_report.txt
  eval/ext/qwen05b_prompt_v2_scores.csv / qwen05b_prompt_v2_report.txt
  eval/ext/audit/audit_v2_validation.txt
  eval/ext/audit/audit_v2_scores.csv
"""
from __future__ import annotations

import csv
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = Path("eval") / "ext"

ALIASES = {
    "孔明": "诸葛亮", "卧龙": "诸葛亮", "玄德": "刘备", "刘玄德": "刘备",
    "云长": "关羽", "关云长": "关羽", "关公": "关羽", "翼德": "张飞", "张翼德": "张飞",
    "子龙": "赵云", "赵子龙": "赵云", "孟德": "曹操", "曹孟德": "曹操",
    "仲达": "司马懿", "司马仲达": "司马懿", "仲谋": "孙权", "孙仲谋": "孙权",
    "公瑾": "周瑜", "周公瑾": "周瑜", "奉孝": "郭嘉", "郭奉孝": "郭嘉",
    "士元": "庞统", "庞士元": "庞统", "元直": "徐庶", "徐元直": "徐庶",
    "幼常": "马谡", "马幼常": "马谡", "伯约": "姜维", "姜伯约": "姜维",
    "文远": "张辽", "张文远": "张辽", "汉升": "黄忠", "黄汉升": "黄忠",
    "子敬": "鲁肃", "鲁子敬": "鲁肃", "伯言": "陆逊", "陆伯言": "陆逊",
    "公台": "陈宫", "陈公台": "陈宫", "奉先": "吕布", "吕奉先": "吕布",
    "元让": "夏侯惇", "夏侯元让": "夏侯惇", "仲康": "许褚", "许仲康": "许褚",
    "子桓": "曹丕", "曹子桓": "曹丕", "子建": "曹植", "曹子建": "曹植",
}
_ALIAS_ITEMS = sorted(ALIASES.items(), key=lambda x: len(x[0]), reverse=True)
_CLAUSE_RE = re.compile(r"[（(]([^）)]*)[）)]")
_CN_NUM_RE = re.compile(r"[零〇一二两三四五六七八九十百千万]+")
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
              "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_PREFIXES = ("答案是", "答案", "应该是", "应是", "是", "为", "答")


def cn_to_int(text: str) -> int | None:
    total = section = number = 0
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch == "十":
            section += (number or 1) * 10
            number = 0
        elif ch == "百":
            section += (number or 1) * 100
            number = 0
        elif ch == "千":
            section += (number or 1) * 1000
            number = 0
        elif ch == "万":
            total += (section + number) * 10000
            section = number = 0
        else:
            return None
    return total + section + number


def base_norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = "".join(ch for ch in text if ch.isalnum())
    for alias, canonical in _ALIAS_ITEMS:
        text = text.replace(alias, canonical)
    return text


V2_SYNONYMS = {
    "生命安全": "性命",
    "担忧": "担心",
}


def v2_norm(text: str) -> str:
    text = base_norm(text)
    def repl(m):
        n = cn_to_int(m.group())
        return str(n) if n is not None else m.group()
    text = _CN_NUM_RE.sub(repl, text)
    for old, new in V2_SYNONYMS.items():
        text = text.replace(old, new)
    return text


def strip_prefix(text: str) -> str:
    for prefix in _PREFIXES:
        if text.startswith(prefix) and len(text) > len(prefix):
            return text[len(prefix):]
    return text


def variants(gold: str, normalizer) -> list[str]:
    raw = [gold]
    raw.extend(m.group(1) for m in _CLAUSE_RE.finditer(gold))
    raw.extend(_CLAUSE_RE.sub("", gold).split())
    out = []
    for item in raw:
        n = normalizer(item)
        if n and n not in out:
            out.append(n)
    return out


def char_f1(a: str, g: str) -> float:
    if not a or not g:
        return 0.0
    ac, gc = Counter(a), Counter(g)
    overlap = sum((ac & gc).values())
    if not overlap:
        return 0.0
    p = overlap / len(a)
    r = overlap / len(g)
    return 2 * p * r / (p + r)


def short_core_match(answer: str, gold: str) -> bool:
    """短答至少要是 gold 的前缀/后缀，且长度不能只是极短片段。

    允许：金/黄金、三通/三通鼓、第五/第五子、先锋/前部先锋、红色/火炭般的红色。
    拒绝：侯/汉寿亭侯、字/司马徽字德操、曹操/怕曹操发现…、10/十个人一个月的口粮。
    """
    if not answer or not gold:
        return False
    if not (gold.startswith(answer) or gold.endswith(answer)):
        return False
    if len(answer) == 1:
        return len(answer) * 2 >= len(gold)  # 单字仅允许接近整体（如 金/黄金）
    return len(answer) * 3 >= len(gold)      # 至少占核心短语的 1/3


def score(answer: str, gold: str) -> dict:
    s_answer = base_norm(answer)
    s_gold = variants(gold, base_norm)
    s_contains = any(v in s_answer for v in s_gold)
    s_em = s_answer in s_gold
    s_f1 = max((char_f1(s_answer, v) for v in s_gold), default=0.0)

    v_answer_raw = v2_norm(answer)
    v_answer = strip_prefix(v_answer_raw)
    v_gold = variants(gold, v2_norm)
    # 严格包含 + 受限短答（前缀/后缀且占足够比例）
    v_contains = any(v in v_answer_raw for v in v_gold) or any(
        short_core_match(v_answer, v) for v in v_gold
    )
    # 长句同义改写：gold 形如“担忧……的<核心短语>”时，核对句尾核心短语；
    # 只对“的”后长度 >= 4 的核心短语启用，避免单字/泛词误命中。
    if not v_contains:
        for g in v_gold:
            if "的" in g:
                head = g.rsplit("的", 1)[-1]
                if len(head) >= 4 and head in v_answer_raw:
                    v_contains = True
                    break
    v_em = v_answer in v_gold
    v_f1 = max((char_f1(v_answer, v) for v in v_gold), default=0.0)
    return {
        "contains_strict": int(s_contains), "contains_v2": int(v_contains),
        "em_strict": int(s_em), "em_v2": int(v_em),
        "char_f1_strict": round(s_f1, 4), "char_f1_v2": round(v_f1, 4),
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    data = path.read_bytes()
    for enc in ("utf-8-sig", "gb18030"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(path)
    return list(csv.DictReader(text.splitlines()))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summary_rows(rows: list[dict], key: str = "condition") -> list[dict]:
    out = []
    groups = sorted({r[key] for r in rows})
    for g in groups:
        sub = [r for r in rows if r[key] == g]
        n = len(sub)
        if not n:
            continue
        out.append({
            "group": g, "n": n,
            "contains_strict": sum(r["contains_strict"] for r in sub) / n,
            "contains_v2": sum(r["contains_v2"] for r in sub) / n,
            "em_v2": sum(r["em_v2"] for r in sub) / n,
            "char_f1_v2": sum(r["char_f1_v2"] for r in sub) / n,
        })
    return out


def write_summary(path: Path, title: str, summary: list[dict]) -> None:
    lines = [title, "=" * 48, "group | n | strict_contains | v2_contains | v2_EM | v2_charF1"]
    for r in summary:
        lines.append(f"{r['group']} | {r['n']} | {r['contains_strict']*100:.2f}% | "
                     f"{r['contains_v2']*100:.2f}% | {r['em_v2']*100:.2f}% | {r['char_f1_v2']:.4f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_output_file(path: Path) -> dict | None:
    lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) < 4:
        return None
    return {
        "file": path.name, "question_id": lines[0], "condition": lines[1],
        "answer": " ".join(lines[2:-1]).strip() or "（模型输出为空）",
        "citation": lines[-1],
    }


def eval_ext() -> list[dict]:
    q = {r["question_id"]: r for r in read_csv(ROOT / "data/ext/questions_120.csv")}
    rows = []
    for p in sorted((ROOT / "outputs/ext").glob("*.txt")):
        item = parse_output_file(p)
        if not item or item["question_id"] not in q:
            continue
        gold = q[item["question_id"]]["gold_answer"]
        r = {"file": item["file"], "question_id": item["question_id"],
             "condition": item["condition"], "gold_answer": gold,
             "answer": item["answer"], "citation": item["citation"]}
        r.update(score(item["answer"], gold))
        r["empty"] = int(not base_norm(item["answer"]) or "模型输出为空" in item["answer"])
        r["length"] = len(item["answer"])
        rows.append(r)
    return rows


def paired_stats(rows: list[dict], out: Path) -> None:
    by = defaultdict(dict)
    for r in rows:
        by[r["question_id"]][r["condition"]] = r["contains_v2"]
    n = len(by)
    conds = ["Baseline", "RAG k=3", "RAG k=5"]
    def exact_p(b01, b10):
        m = b01 + b10
        if not m:
            return 1.0
        tail = sum(math.comb(m, k) for k in range(min(b01, b10) + 1)) / (2 ** m)
        return min(1.0, 2 * tail)
    rng = random.Random(42)
    lines = [f"自动 v2 包含率配对统计；N={n} 题；"]
    for c in conds:
        s = sum(by[k][c] for k in by)
        lines.append(f"{c}: {s}/{n} = {s/n:.2%}")
    for a, b in (("Baseline", "RAG k=3"), ("Baseline", "RAG k=5"), ("RAG k=3", "RAG k=5")):
        b01 = sum(1 for v in by.values() if v[a] == 0 and v[b] == 1)
        b10 = sum(1 for v in by.values() if v[a] == 1 and v[b] == 0)
        keys = list(by)
        diffs = []
        for _ in range(10000):
            s = 0
            for _ in keys:
                k = rng.choice(keys)
                s += by[k][b] - by[k][a]
            diffs.append(s / n)
        diffs.sort()
        lo, hi = diffs[int(.025 * len(diffs))], diffs[int(.975 * len(diffs))]
        lines.append(f"{a} vs {b}: diff={((b01-b10)/n)*100:+.2f}pp  CI=[{lo*100:+.2f},{hi*100:+.2f}]  p={exact_p(b01,b10):.3g}  b01={b01} b10={b10}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def eval_15b() -> None:
    rows = []
    for fname, cond in (("Qwen15B_baseline_120.csv", "Baseline"),
                        ("Qwen15B_Top3_120.csv", "RAG k=3"),
                        ("Qwen15B_Top5_120.csv", "RAG k=5")):
        for r in read_csv(ROOT / "outputs" / fname):
            s = score(r["answer_15B"], r["gold_answer"])
            rows.append({"file": fname, "question_id": r["question_id"], "condition": cond,
                         "gold_answer": r["gold_answer"], "answer": r["answer_15B"],
                         "contains_strict_15B": int(float(r["contains_15B"])), **s})
    write_csv(ROOT / EXT / "qwen15b_v2_scores.csv", rows)
    write_summary(ROOT / EXT / "qwen15b_v2_report.txt", "Qwen2-1.5B 原模板自动评分对照（v1 vs v2）", summary_rows(rows))


def eval_prompts() -> None:
    rows = []
    # 原版从 new_prompt 文件中取一份
    new_rows = {r["题号"]: r for r in read_csv(ROOT / "outputs/Qwen05B_new_prompt_120.csv")}
    short_rows = {r["题号"]: r for r in read_csv(ROOT / "outputs/Qwen05B_short_prompt_120.csv")}
    for qid in sorted(set(new_rows) & set(short_rows)):
        nr, sr = new_rows[qid], short_rows[qid]
        gold = nr["标准答案"]
        for name, ans in (("原版", nr["原版回答"]),
                          ("new_prompt", nr["new_prompt回答"]),
                          ("short_prompt", sr["short_prompt回答"])):
            s = score(ans, gold)
            rows.append({"file": "Qwen05B_prompt", "question_id": qid, "condition": name,
                         "gold_answer": gold, "answer": ans, **s})
    write_csv(ROOT / EXT / "qwen05b_prompt_v2_scores.csv", rows)
    write_summary(ROOT / EXT / "qwen05b_prompt_v2_report.txt", "Qwen2-0.5B 无检索 prompt 对照（v1 vs v2）", summary_rows(rows))


def eval_audit() -> None:
    merged = read_csv(ROOT / EXT / "audit/audit_scores_merged.csv")
    out = []
    tp = fn = fp = tn = 0
    for r in merged:
        s = score(r["answer"], r["gold_answer"])
        human = 1 if r["human_majority"].strip() == "正确" else 0
        v2 = s["contains_v2"]
        if human and v2: tp += 1
        elif human and not v2: fn += 1
        elif not human and v2: fp += 1
        else: tn += 1
        out.append({"blind_id": r["blind_id"], "question_id": r["question_id"],
                    "condition": r["condition"], "human_majority": r["human_majority"],
                    "auto_contains": r["auto_contains"], **s})
    write_csv(ROOT / EXT / "audit/audit_v2_scores.csv", out)
    lines = [
        "10题人工抽查：automatic strict vs v2 校验",
        "=" * 48,
        f"人工多数正确 8/30；strict=6/30；v2={sum(x['contains_v2'] for x in out)}/30",
        f"v2 2x2: TP={tp} FN={fn} FP={fp} TN={tn}",
        "",
        "v2 修正的条目（strict=0, v2=1）：",
    ]
    for x in out:
        if x["contains_strict"] == 0 and x["contains_v2"] == 1:
            lines.append(f"  {x['blind_id']} {x['question_id']} 人工={x['human_majority']}")
    lines.append("v2 与人工不一致的条目：")
    for x in out:
        human = 1 if x["human_majority"] == "正确" else 0
        if human != x["contains_v2"]:
            lines.append(f"  {x['blind_id']} {x['question_id']} 人工={x['human_majority']} v2={x['contains_v2']}")
    (ROOT / EXT / "audit/audit_v2_validation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ext = eval_ext()
    write_csv(ROOT / EXT / "auto_scores_120_v2.csv", ext)
    write_summary(ROOT / EXT / "auto_report_120_v2.txt", "120题扩展集自动评分 v1 vs v2", summary_rows(ext))
    paired_stats(ext, ROOT / EXT / "stats_report_120_v2.txt")
    eval_15b()
    eval_prompts()
    eval_audit()
    print("done: auto_scores_120_v2, 1.5B, prompts, audit validation")


if __name__ == "__main__":
    main()
