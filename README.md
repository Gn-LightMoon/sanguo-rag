# 三国 RAG · IB00266 课程项目

> 让 Qwen2-0.5B **先读《三国演义》原文再答题**，和不读原文直接答，比一比谁答得对；
> 再把检索到的段落里塞进两句错话，看它会不会跟着错。

- 课程：IB00266 自然语言处理 ｜ 2026—2027 第 1 学期
- 成员：简俊腾（组长）· 谢炜健 · 周浩 · 钟焕兴 · 王鑫淮

---

## 一、现在到哪了

| 项目 | 状态 |
|---|---|
| 开题报告 | 已完成（`docs/开题报告.pptx`） |
| 语料 / 检索 / 生成 / 评估 | 从零开始 |
| 总时间 | **算上这周还有四周，截止约 12/20** |
| 本周目标 | 三国纯检索主实验 **18 条输出** + 一张**填满数字的对比表**，11/27（周五）20:00 |

**四周分别是：** 三国闭环 → 抗噪实验 → 西游迁移 → 报告答辩。
完整日期表、每人每周的活、砍单顺序，全在 👉 **`docs/四周计划.md`**，以它为准。

**本周只做三国**，噪声和西游在后面两周——开题里承诺的 H2/H3 都要做，不是砍掉。

---

## 二、目录约定

| 目录 | 放什么 | 谁能改 |
|---|---|---|
| `data/` | 原文 txt、`sanguo_chunks.csv`、`sample100.csv`、`questions.csv`、`noise/`（W2）、`xiyou_chunks.csv`（W3） | 谢炜健（`noise/` 钟焕兴可加） |
| `src/` | **所有代码**：切分、建索引、检索、生成、噪声、评分 | 各自只改自己的文件 |
| `outputs/` | 18 个答案文件 `R01…R18` | 钟焕兴 |
| `eval/` | `recall_report.txt`、`scoresheet.csv`、`kappa_report.txt` | 周浩、王鑫淮 |
| `screenshots/` | 四张必备截图 | 各自截 |
| `docs/` | 任务单、四周计划、实验矩阵与结果表、开题报告、周报 | 组长 |

根目录只放 README 和 `.gitignore`，不要往根目录扔文件。

### 每个人具体放哪（对照这张表，别问）

| 人 | 代码（`src/`） | 产物落在哪 |
|---|---|---|
| **谢炜健** | `data_build.py`（切分 + 元数据 + 校验） | `data/`：`sanguo.txt`、`sanguo_chunks.csv`、`sample100.csv`、`questions.csv`、W3 的 `xiyou_chunks.csv` |
| **周浩** | `build_index.py`、`retriever.py`、`calc_recall.py` | `eval/recall_report.txt`、`screenshots/top3_*.png` |
| **钟焕兴** | `prompt_templates.md`、`run_llm.py`、`make_noise.py` | `outputs/R01…R18`、`data/noise/`（W2）、`screenshots/compare_*.png` |
| **王鑫淮** | `blind_eval.py`、`kappa.py` | `eval/scoresheet.csv`、`eval/kappa_report.txt` |
| **简俊腾** | 不写代码，审 | `docs/`：Excel 填数、`docs/周报_W1.md` 等 |

代码文件名用英文、不带空格；数据文件名照抄上面的写法，别自己发明。

---

## 三、18 条编号（**不要自己起文件名**）

打开 `docs/实验矩阵与结果表.xlsx` 的「实验矩阵」页，**K 列【产出位置】写的就是文件名**，照抄。

| 题号 | 类型 | 不给原文 | 给 3 段 | 给 5 段 |
|---|---|---|---|---|
| Q1 关羽在华容道放走了谁 | 简单 | R01 | R02 | R03 |
| Q2 三顾茅庐请出的是谁 | 简单 | R04 | R05 | R06 |
| Q3 空城计为什么骗过司马懿 | 复杂 | R07 | R08 | R09 |
| Q4 曹操为何杀吕伯奢一家 | 复杂 | R10 | R11 | R12 |
| Q5 官渡 / 赤壁 / 夷陵胜方各是谁 | 多跳 | R13 | R14 | R15 |
| Q6 桃园结义到白帝城托孤的关键转折 | 多跳 | R16 | R17 | R18 |

例：`outputs/R02_Q1_RAG_k3.txt`

每个 txt 里四行：题号 / 条件 / 答案 / 引用的 chunk_id。

---

## 四、锁死的参数（谁都不许改）

《三国演义》单语料 · chunk 300–500 字 · overlap 50 · temperature = 0 · seed = 42 · 向量模型只比 bge 与 text2vec 两个 · 只用这 6 道题。

> 改一个参数，前面跑出来的数字全部作废。这不是保守，是让 5 个人的结果能放进同一张表。

---

## 五、五个人的活

| 人 | 角色 | 交什么 | 卡住问谁 |
|---|---|---|---|
| 谢炜健 | 数据 | `sample100.csv` → `sanguo_chunks.csv` → `questions.csv` | 组长（格式） |
| 周浩 | 检索 | `retriever.py`、`recall_report.txt`、Top-3 截图 | 谢炜健（语料） |
| 钟焕兴 | 生成 | `outputs/` 18 个 txt、Baseline vs RAG 对照截图 | 周浩（检索接口） |
| 王鑫淮 | 评估 | `scoresheet.csv`、`kappa_report.txt`、填 Excel | 钟焕兴（缺文件） |
| 简俊腾 | 组长 | 实验矩阵、结果表、判定 A/B/C/D、周报 | — |

依赖链只有一个方向：**谢炜健 → 周浩 → 钟焕兴 → 王鑫淮 → 组长**。
任何一环晚一天，周五的数字就出不来。

---

## 六、第一次用（每台电脑只做一次）

装好 Git（Windows 搜 Git for Windows，一路默认下一步），然后：

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"

cd 你想放的目录
git clone https://github.com/<组长用户名>/sanguo-rag.git
cd sanguo-rag
```

**实在装不上 Git**：打开仓库网页 → `Add file` → `Upload files` → 拖进去 → `Commit changes`。
能用，但不推荐：网页上传没法 `pull`，容易和别人的版本打架。

---

## 七、协作规则（五条，别加第六条）

1. **只改自己负责的目录。** 别人的文件不要动，要改先在群里说。
2. **动手前先拉：** `git pull --rebase`。不拉就改，必冲突。
3. **每天 22:00 前推一次**，并在群里说一句「今天交了 X，卡在 Y」。
4. **别传大文件：** 模型权重、`.npy` / `.faiss` / `.bin`、虚拟环境都不进仓库，`.gitignore` 已经拦了。
5. **文件名照抄 Excel**，不要自己起名字，不要建子文件夹。

---

## 八、每天的三条 Git 命令

```bash
git pull --rebase
git add .
git commit -m "data: 全量 120 回 chunk 冻结 v1"
git push
```

**推送被拒**（通常是别人先推了）：

```bash
git pull --rebase
git push
```

**改乱了想重来**：

```bash
git checkout -- .
```

### 提交信息前缀

| 前缀 | 用途 |
|---|---|
| `data:` | 语料、切分、题目 |
| `exp:` | 检索、生成、脚本 |
| `out:` | outputs/ 里的答案 |
| `docs:` | 文档、表格、PPT |
| `fix:` | 修 bug |

---

## 九、本周（W1）的顺序与交付

**不卡钟点，只卡一件事：周日晚 20:00 之前，下面五件事全部做完。**

| 顺序 | 谁 | 交什么 |
|---|---|---|
| 1 | 谢炜健 | 跑 `python src/data_build.py --input data/sanguo.txt`，产出 `data/sanguo_chunks.csv` + `sample100.csv` + `questions.csv` |
| 2 | 周浩 | `eval/recall_report.txt`（Recall@3/5、MRR、选型结论） |
| 3 | 钟焕兴 | `outputs/` 里 18 条 |
| 4 | 王鑫淮 | `eval/scoresheet.csv` + `kappa_report.txt` |
| 5 | 简俊腾 | 对比表填满 + 判定 A/B/C/D + `docs/周报_W1.md` |

**第 1 步的脚本已经写好了**，在 `src/data_build.py`：把 TXT 放到 `data/sanguo.txt`，跑一条命令就能出全量 chunk（自动校验字数、重叠和回溯）。谢炜健只要检查 + 填 `questions.csv` 的 gold 段号。

顺序不能倒：没有语料就没有索引，没有索引就没有答案，没有答案就没法打分。
**但同一个人卡住时，其他人可以先并行准备**（周浩拿样例数据调试、钟焕兴用硬编码段落调 prompt）。

周六晚上自己看一眼：五件事里还差几件？差两件以上，就按计划里的降级方案砍 k=5。

后三周见 `docs/四周计划.md`。每一步具体怎么做，看 `docs/任务单_组员版.docx`（一人一页）。
