# 评估部分：从零开始的操作说明

> 对象：`outputs/` 里 18 条 v1 答案（commit `b5ce5e8`）。
> 分工：三位评委（简俊腾、谢炜健、周浩）只打 1–5 分；王鑫淮组织、合并、算 Kappa、填 Excel；第 4 人仲裁按组长要求找钟焕兴。

## 最终结果（2026-12-14）

- 54 分（18 条 × 3 评委）已收齐；`scoresheet.csv` 已填三档/引用/幻觉/备注。
- Kappa：三对平均二次加权 **0.849**，未加权 0.746，Fleiss 0.746，观察一致率 83.3%。
- 2 条仲裁：B09（R16 Q6 Baseline）2/1/3 → 钟焕兴 **2**；B13（R06 Q2 RAG k=5）4/1/4 → 钟焕兴 **4**。
- 最终三档：正确 6、部分正确 1、错误 11；分条件：Baseline 2/1/3，RAG k=3 2/0/4，RAG k=5 2/0/4。
- 引用：18/18 无引用，`citation_ok` 全为「无引用」；`引用正确率` 不能读成 0% 引用正确。
- 幻觉：Baseline 3/6、RAG k=3 3/6、RAG k=5 3/6 判「是」。
- Excel：`逐条输出` F–H 已填、I（要点覆盖）标「—」（本轮未评）；`盲评打分` D–F 已填。
- `kappa_report.txt` 末尾追加了第 4 人仲裁结果；如果重跑 `kappa.py`，需要重新追加这一段。

## 一、文件清单

| 文件 | 作用 | 谁看 |
|---|---|---|
| `eval/scoresheet.csv` | 最终评分表：file / question_id / condition / 三位分数 / 三档 / 引用 / 幻觉 / 备注 | 王鑫淮、组长 |
| `eval/rubric.md` | 评委打分细则（1–5 锚点、三档定义、例子） | 三位评委 |
| `eval/judge_message.md` | 发给评委的说明，可直接复制 | 王鑫淮 |
| `eval/blind_judge_A/B/C.csv` | 三位评委各自的盲评包（B01–B18） | 对应评委 |
| `eval/blind_mapping.csv` | B 编号 → 原始文件/条件 | **只有王鑫淮** |
| `eval/arbitration.csv` | 2 条待仲裁匿名包（B09/B13） | 第 4 人钟焕兴 |
| `eval/arbitration_returned.csv` | 第 4 人仲裁回传结果 | 王鑫淮 |
| `eval/arbitration_message.md` | 发给钟焕兴的仲裁说明 | 王鑫淮 |
| `eval/outputs_manifest.csv` | 18 个答案文件的 SHA256，锁定版本 | 王鑫淮、组长 |
| `eval/scores_blind.csv` | 合并后的 B 编号分数 + 极差 + 是否仲裁 | 王鑫淮 |
| `eval/kappa_report.txt` | Kappa 主数字 + 分对明细 + 仲裁清单 + 解读 | 组长、报告 |
| `src/blind_eval.py` | 生成盲评包 | 代码 |
| `src/kappa.py` | 合并分数、算 Kappa、回填 scoresheet | 代码 |

**包与评委对应（kappa.py 的分对标签按这个顺序）**：A = 简俊腾，B = 谢炜健，C = 周浩。

## 二、命令

```bash
# 1) 生成盲评包（只需在 outputs 定版后跑一次）
python src/blind_eval.py

# 2) 三位评委打分、回传后，合并 + 算 Kappa + 回填 scoresheet
python src/kappa.py

# 只想看 Kappa，不回填 scoresheet
python src/kappa.py --no-fill
```

Windows 下如果 `python` 不是项目用的解释器，换成你本机的 Python 路径。

`kappa.py` 用内置公式计算 Cohen's κ（二次加权/未加权），与 `sklearn.cohen_kappa_score(labels=[1..5], weights="quadratic")` 等价；不依赖 sklearn，装不装都能跑。

## 三、本轮已定的口径（组长截图为主，文档辅助）

1. **1–5 锚点**：5 = 事实一致 + 引用支撑；4 = 事实一致但引用缺失；3 = 主干对漏要素；2 = 沾边但有事实错误；1 = 答错/编造/复读崩坏。
2. **三档映射**：5/4 → 正确；3 → 部分正确；2/1 → 错误。截图没写映射，这是评估负责人暂定，试评时确认；评委只打 1–5，三档由王鑫淮统一填。
3. **引用**：本批 18/18 都是「无引用」，所以 5 分档不适用，事实正确最高 4 分；`citation_ok` 统一写「无引用」，不要写「否」（「否」= 引用了但引错）。
4. **要点覆盖（Excel I 列）**：本轮**先留空/写「—」**，优先保 54 分 + 三档 + Kappa；如果组长要，再按 13 个要点补，届时写成 0–1 小数（如 0.67），不要写「2/3」，否则结果总表 K 列公式算不出。
5. **评委**：简俊腾、谢炜健、周浩；王鑫淮不打分。第 4 人按组长要求找钟焕兴；执行时 B 编号和 mapping 严格保密。
6. **仲裁**：同题极差 ≥2 → 钟焕兴盲评；最终分建议取 4 人中位数，仍平取第 4 人分，`notes` 记录。

## 四、交之前自查

- [ ] `scoresheet.csv` 54 个分数没有空格。
- [ ] 「正确 + 部分正确 + 错误」正好 18 条。
- [ ] `kappa_report.txt` 里有一个主数字 + 一句人话解读 + 仲裁清单。
- [ ] 仲裁条目都有结论，没有挂着的。
- [ ] `scoresheet.csv` 的 `citation_ok` 全是「无引用」，没有「否」。
- [ ] 提交时**不要** `git add eval/blind_mapping.csv`（会破坏盲评）；只提交脚本、scoresheet、report、rubric。

## 五、试评校准（组织者用，不要发给评委）

- 前 3 条（B01–B03）是校准题；具体对应关系只写在本地 `eval/blind_mapping.csv` 和 `eval/calibration.txt`，这两个文件不提交、不外发。
- 其中两条答案一字不差：同一评委给这两条的分数应相同或最多差 1；差 ≥2 说明标准没对齐，停下来重讲细则。
- 第三条是 2 分锚点：用来确认「有事实错误就是 2，不因为大部分对给 3」。
- 试评 3 条计入最终 54 分；只有细则改了才重打。

## 六、和组长的对接

- 今天先交：`scoresheet.csv` 模板 + `rubric.md` + `blind_eval.py` + 三份盲评包。
- 收齐 54 分后交：`scoresheet.csv`（含三档）、`kappa_report.txt`、仲裁清单、一句「18/18 未引用，引用正确率不适用」。
- 评委时间：组长没定，先按「今晚 21:30 或明早 10:00」问三位评委；谁先回按谁的时间。
