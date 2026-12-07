# 《三国演义》语料切分 —— sample100 / sanguo_chunks / questions

对应任务单：数据组交付 ① `data/sample100.csv`（前 20 回切 100 条）② `data/sanguo_chunks.csv`（全 120 回）
③ `data/questions.csv`（6 题 + gold chunk_id）。

## 一、交付物

| 文件 | 内容 |
| --- | --- |
| `data/sanguo_chunks.csv` | **全量**：120 回，**1,398 条**，字段 `chunk_id,回目,段号,字数,文本` |
| `data/sample100.csv` | **样例**：前 20 回每回取前 5 段，共 100 条（同一套规则切出来的子集） |
| `data/questions.csv` | 6 道评测题 + `gold_chunk_id`（空格分隔的多个 id）+ `gold_answer` |
| `data/qrels.csv` | 检索评测用：`question_id,chunk_id,relevance=1`，与 questions.csv 的 gold 一一对应 |
| `三国演义.txt` | **修复后的 120 回原著全文**（UTF-8 + CRLF，回目单独一行、段间空行，597,333 字） |
| `data/sanguo_raw.txt` | 同上文件的副本，供脚本默认路径使用（与 `三国演义.txt` 字节一致） |
| `data/sanguo_raw_simplified.txt` | 一行一句的纯文本，自检「贴回原文」就搜这个 |

> `data/sample100.csv` 已是新版（前 20 回每回 5 条）；旧的 1–18 回版本 `sanguo_chunks_1-18.csv` 已归档到 `_obsolete/`。
> 若以后覆盖 CSV 时 Windows 报 WinError 32/5，说明文件正被 Excel 打开，关掉再重跑第三节的命令即可。

## 二、原文从哪来、怎么修好的

- 底本：GitHub `tennessine/corpus` 的 `三国演义.txt`（120 回毛纶/毛宗岗本，UTF-8）。它是把
  Project Gutenberg 的繁体排版本（#23950）转成 GBK 再转回 UTF-8 的产物，**GBK 缺字处留下 1,064 个「?」**
  （部分整段变成假名/符号乱码），分布在 17 回：10、11、19、21、22、23、41、47、54、69、80、86、87、113、114、116、117。
- 修复办法（`repair_text.py`，可重跑）：
  1. 从 `https://aleph.gutenberg.org/cache/epub/23950/pg23950.txt` 取回干净的繁体参考本 → `ref_gutenberg_raw.txt`
     （该站证书链有问题，脚本里用 `ssl._create_unverified_context()` 才能连）。
  2. 逐回把「现有文本」与「参考本」做 `difflib.SequenceMatcher` 字符级对齐，**只替换含坏字符的片段**，
     不含坏字的片段保留原简体文本（避免引入繁简转换差异）。
  3. 后处理：全角兼容标点归正（﹖→？）、异体字（【左玄右旅去方】→玈、【舟冓】→艨、【舟鹿】→艟）、
     删掉 `[陈怡妏3]` 之类校对水印、回目独立成行并前后空行。
- 结果：**共修补 6,297 字**，全文 597,333 字 / 3,149 行 / 120 回、回号 1–120 连续；`?`、`□`、假名、
  拉丁字母**全部为 0**。修复前的版本留在 `_obsolete/三国演义_修复前.txt.bak`（1,064 个坏字，供对照）。
- 唯一保留的瑕疵：5 处「孙休太子」名写作 `【上雨下单】` —— 真字是「雨」字头下加「单」，Unicode 无编码，
  只能这样标注。

## 三、三条命令（原文换了也能一键重出）

```bash
cd sanguo_data
python build_corpus.py --txt data/sanguo_raw.txt --out data/sanguo_chunks.csv          # 全量 1398 条
python build_corpus.py --txt data/sanguo_raw.txt --out data/sample100.csv --from 1 --to 20 --limit 100
python check_corpus.py data/sanguo_chunks.csv    # 交前自检
```

样例如果要从 100 条连续块改成「前 20 回每回 5 条」的分布版，用：

```bash
python - <<'PY'
import csv
rows=[r for r in csv.DictReader(open('data/sanguo_chunks.csv',encoding='utf-8-sig'))
      if int(r['chunk_id'][:3])<=20 and int(r['段号'])<=5]
w=csv.DictWriter(open('data/sample100.csv','w',encoding='utf-8-sig',newline=''),fieldnames=rows[0].keys())
w.writeheader(); w.writerows(rows); print(len(rows))
PY
```

## 四、切分算法（对应任务单那六条规则）

1. **只认《三国演义》**：原文先按空行并段（Gutenberg 是硬换行排版，必须先并回整段，否则句号会被折断）。
2. **按回切**：正则 `^第([一二三四五六七八九十百零〇\d]+)回[：:]?\s*(.+)`，回目统一成
   「第五十回 诸葛亮智算华容 关云长义释曹操」（原文的「，、」换成空格）。
3. **回内切句**：遇 `。！？…` 断句，短于 8 字的碎片并到上一句；**超过 200 字的枚举长句**（如第 91 回
   「唤诸将听令：前督部……；……」）再在 `；，：` 处断开，否则单句就顶满一块，邻居会被挤到 300 字以下。
4. **整句累加打包**：每块累加到 ≈400 字；剩余不足 300 字并进本块；打包后还有「越界兜底」和
   「相邻块整句再平衡」（可向前/后一块借整句），保证每条都落在 300–500。
5. **重叠 50 字**：第 2 块起，`文本 = 上一块正文末尾 50 字 + 本块正文`；`字数` 按含重叠的整串算。
6. **chunk_id**：`%03d-%02d`，回号三位、段号两位，如 `050-07`。

## 五、实测自检结果（已跑通）

`data/sanguo_chunks.csv`：

```
条数: 1398     回目数: 120
字数 min/max/avg: 362 / 500 / 459.5
越界(300-500): 0     字数与实际不符: 0     id 格式错: 0
贴不回原文: 0         缺 50 字重叠的相邻对: 0
```

`data/sample100.csv`（前 20 回、每回 5 条）：

```
条数: 100      回目数: 20
字数 min/max/avg: 381 / 499 / 451.1
越界/不符/格式/贴回/重叠: 全部 0
```

三条交前自检：字数区间、id 格式与字数一致、每块都能在 `sanguo_raw_simplified.txt` 里一字不差搜到、
相邻块 50 字重叠 —— 均通过；另按 `random.Random(42)` 抽 3 条人工看过，语义完整、不断句。

## 六、questions.csv 与 gold

```bash
python find_chunk.py 吕伯奢 --show       # 命中 1 条: 004-09
python find_chunk.py 焚香 --chapter 95   # 空城计那段
```

| 题 | 问题 | gold_chunk_id | 答案要点 |
| --- | --- | --- | --- |
| Q1 | 关羽在华容道放走了谁 | `050-07 050-08` | 曹操（念旧恩、见曹军垂泪，勒马放行） |
| Q2 | 三顾茅庐请出的是谁 | `037-04 038-05` | 诸葛亮（孔明，号卧龙） |
| Q3 | 空城计为什么能骗过司马懿 | `095-11 095-12` | 司马懿知孔明谨慎不弄险，见四门大开、焚香操琴，疑有伏兵而退 |
| Q4 | 曹操为什么杀吕伯奢一家 | `004-09 004-10` | 疑磨刀害己（实为杀猪），先下手杀八口，又杀吕伯奢 |
| Q5 | 官渡/赤壁/夷陵胜方 | `030-12 049-12 084-07` | 官渡曹操、赤壁孙刘、夷陵东吴（陆逊） |
| Q6 | 桃园结义→白帝城托孤的关键转折 | `001-06 085-06` | 结义→三顾→赤壁取荆益→关张遇害、夷陵大败→白帝托孤 |

整题的 `gold_answer` 写在 `data/questions.csv` 里，可直接给评分用；`data/qrels.csv` 是同一套 gold 的
检索评测格式（多个 gold 分多行）。

## 七、目录里其余的东西

| 文件 | 作用 |
| --- | --- |
| `build_corpus.py` | 切分脚本：并段 → 按回切 → 切句 → 300–500 打包 + 50 字重叠 → CSV |
| `check_corpus.py` | 交前自检：字数区间、重叠、id 格式、文本能否贴回原文 |
| `find_chunk.py` | 按关键词定位 chunk_id（`--chapter` 限回、`--show` 看上下文） |
| `repair_text.py` | 用 Gutenberg 参考本修原文乱码/讹字（已跑过，输出即 `data/sanguo_raw.txt`） |
| `ref_gutenberg_raw.txt` | 干净繁体参考本（Gutenberg #23950） |
| `ts_characters.txt` | OpenCC 繁→简表（逐字取第一候选） |
| `_obsolete/` | 上一轮的中间文件：只有 1–18 回的 `raw_fetch.txt`、重复的字表、乱码 run 转储；留档，不再使用 |

## 八、两个坑（踩过）

- **别用 `split("\n")` 后直接切**：硬换行会把一句话拆成几行，切出的块贴不回原文。必须先按空行并段。
- **别拿繁体原文直接入库**：题库/模型都是简体，繁简混用会让检索和人工核对双重出错；
  修复时也只替换坏片段，不要整回换成繁体参考本。
