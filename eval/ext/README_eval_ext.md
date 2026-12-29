# 120 题扩题验证：评估工作

## 已完成（扩展评估）

- `data/ext/questions_120.csv`：P001–P120，120 题
- `data/ext/qrels_120.csv`：每题 1 个 gold
- `data/ext/anchors_120.csv`：核对用 anchor
- `eval/ext/protocol.md`：冻结 v1、无人工评分、自动指标方案
- `src/auto_eval_ext.py`：自动评分脚本（已用 2 题 × 3 条件的小样本测试通过）

## 还缺的输入

- `outputs/ext/`：钟焕兴生成的 120 题 × 3 条件 = 360 条答案（题号 / 条件 / 答案 / 引用四行）
- 周浩的 120 题检索报告（`eval/ext/recall_report_120_v1.txt`）不阻塞自动答案评分，可后补

## 等答案到了跑这一条

```powershell
cd F:\sg-RAG
python src\auto_eval_ext.py
```

输出：

- `eval/ext/auto_scores_120.csv`：逐条 EM / 答案包含 / 字符 F1
- `eval/ext/auto_report_120.txt`：三条件汇总 + 缺失数

## 结果口径

- 只有原 6 题有人工 1–5 分和 Kappa；120 题只有自动指标，不做人工。
- 原 6 题和 120 题分两张表，不合并平均。
- 120 题是 in-corpus 单段事实题、偏易；不叫 held-out。
- 缺失答案会在报告里显示，不补、不猜。
