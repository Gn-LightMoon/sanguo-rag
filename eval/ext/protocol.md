# 扩题验证方案（120 题，冻结 v1，无人工评分）

## 固定条件

- 题目：`data/ext/questions_120.csv`（P001–P120，120 题）
- qrels：`data/ext/qrels_120.csv`（每题 1 个 gold）
- 语料：`data/_upload/data/sanguo_chunks.csv`，1398 段，冻结
- 检索：BGE v1（`body` / 已选 v1）；v2（`title_body`）只做检索消融
- 生成：Qwen2-0.5B-Instruct，v1 prompt / 解码参数，条件 Baseline、RAG k=3、RAG k=5
- 不做人工 1–5 分、不做 Kappa；原 6 题的人工结果单独保留

## 执行顺序

1. 检索：120 题 × BGE v1，输出 `eval/ext/recall_report_120_v1.txt`
2. 检索消融：120 题 × BGE v2，输出 `eval/ext/recall_report_120_v2.txt`
3. 生成：120 题 × 3 条件 = 360 条，输出 `outputs/ext/`
4. 自动评分：`python src/auto_eval_ext.py`，输出 `eval/ext/auto_scores_120.csv`、`eval/ext/auto_report_120.txt`

## 自动答案指标

- 归一化 EM：去空白/标点/全半角，别名归一
- 答案包含：归一化 gold 是否出现在回答中（主报，注明局限）
- 字符级 F1
- 空回答率、超长率、复读率
- 别名：孔明/诸葛亮、玄德/刘备、云长/关羽、翼德/张飞等

## 报告约定

- 原 6 题：人工正确/部分/错误 + Kappa 0.849（旧结果）
- 新 120 题：自动 EM/包含/字符 F1 + 检索 Recall@3/5/MRR（新结果）
- 不合并两套分数；总数写 126 题，但计算只新增 120 题。
