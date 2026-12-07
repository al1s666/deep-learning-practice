# 代码说明（CODE）

本项目是一个**检索式电商客服 FAQ 自动问答系统**：把用户问句编码成向量，在标准问句库中检索最相似的标准问句并返回答案。本文档面向想读懂代码的人，说明整体结构、核心抽象、数据流与可优化点。

## 1. 目录结构

```
faq_qa/
├── run.py                 # 一键评测入口：python run.py [--dataset faq]
├── download.py            # 下载 AFQMC / LCQMC 公开数据集
├── config.yaml            # 配置：数据集、模型、超参数
├── report.md / report.docx# 实验报告（源稿 / Word）
├── requirements.txt       # 依赖清单
├── data/raw/faq.json      # 自建 80 意图电商客服 FAQ（主数据集）
└── src/
    ├── config.py          # 读取 config.yaml
    ├── data.py            # 数据加载（faq / afqmc / lcqmc 三套，统一成 FaqDataset）
    ├── preprocess.py      # 文本清洗 + 字符 n-gram 分词
    ├── metrics.py         # 评测指标：Top-k 准确率 / MRR / MAP
    ├── main.py            # 主流程：加载 → 建索引 → 检索 → 评测
    ├── plot.py            # 结果可视化（读 outputs/results_*.json 画图）
    ├── plot_architecture.py  # 模型架构示意图
    ├── demo.py            # Gradio 网页 demo（可切换数据集）
    └── retrievers/        # 检索器（核心）
        ├── base.py        # Retriever 抽象接口
        ├── tfidf.py       # 基线1：TF-IDF
        ├── bm25.py        # 基线2：BM25（自实现）
        ├── sbert.py       # 稠密检索：SBERT 句向量
        └── hybrid.py      # 混合检索：BM25 + SBERT 的 RRF 融合
```

## 2. 核心抽象

整个系统围绕两个抽象组织，读懂它们就能读懂全项目：

### 2.1 FaqDataset（`src/data.py`）

一个 dataclass，统一表示「FAQ 检索任务」：

| 字段 | 含义 |
|---|---|
| `name` | 数据集名：`faq` / `afqmc` / `lcqmc` |
| `corpus` | 标准问句列表（知识库，检索的目标） |
| `queries` | 用户问句列表（测试集） |
| `golden` | 每条 query 对应的正确 corpus 下标（评测用） |
| `answers` | 与 corpus 对齐的标准答案（faq 有真实答案；afqmc/lcqmc 为补充构造） |
| `source/license/citation` | 数据来源与出处（写进报告用） |

- 三套数据集都通过 `load_dataset(name, split)` 得到 FaqDataset：
  - `faq`：读 `data/raw/faq.json`（自建 80 意图，每个意图 = 标准问 + 答案 + 若干同义问句）。
  - `afqmc` / `lcqmc`：读公开「问句匹配对」数据（`sentence1 / sentence2 / label`），把「正例对中的 sentence1 去重」作为语料、「正例对的 sentence2」作为测试、golden 为对应 sentence1 的下标。因为原始数据不含答案，`answers` 为补充构造。

### 2.2 Retriever（`src/retrievers/base.py`）

检索器抽象基类，所有检索器实现两个方法：

```python
class Retriever:
    def index(self, corpus):       # 建立索引（离线，一次性）
        ...
    def search(self, queries, top_k=5):  # 检索，返回每条 query 的 top_k 个语料下标（降序）
        ...
```

四个实现：

| 类 | 原理 |
|---|---|
| `TfidfRetriever` | sklearn `TfidfVectorizer`（tokenizer 换成字符二元组）→ 余弦相似度 |
| `BM25Retriever` | 自实现 BM25（k1=1.5, b=0.75）；额外提供 `score_all()` 返回全量分数矩阵 |
| `SBERTRetriever` | `bge-small-zh-v1.5` 句向量；`index` 编码语料、`search` 用点积(=余弦)；`sim_all()` 返回全量相似度 |
| `HybridRetriever` | 用 `BM25.score_all` + `SBERT.sim_all` 算各自排名，再按 RRF 融合取 top-k |

## 3. 数据流（一次评测的完整过程）

```
python run.py --dataset faq
        │
        ├─ src/config.py  load_config()  → 读 config.yaml
        ├─ src/data.py    load_dataset("faq")  → FaqDataset(corpus, queries, golden, answers)
        ├─ src/main.py    build_retrievers(cfg) → [TF-IDF, BM25, SBERT, Hybrid] 四个检索器
        │
        └─ 对每个检索器：
                retriever.index(corpus)        # 建索引/编码
                ranked = retriever.search(queries, top_k=5)   # 检索
                metrics.topk_accuracy(ranked, golden, k) / mrr / map_score   # 评测
                → 打印指标，写入 outputs/results_faq.json
```

随后 `python src/plot.py` 读取 `outputs/results_*.json` 画对比图；`python src/demo.py` 用同一套检索器做网页问答。

## 4. 关键模块说明

- **`preprocess.py`**：`normalize()` 清洗（转小写、去空白/标点、只留中英文数字）；`char_ngrams(text, n=2)` 生成字符二元组（如「如何退货」→「如何/何退/退货」）。这是中文检索不依赖 jieba 的轻量分词方案。
- **`metrics.py`**：`topk_accuracy`、`recall_at_k`、`mrr`、`map_score`。注意：本项目每条 query 只有 1 个正确答案，因此 Recall@k 与 Top-k 准确率等价、MAP 与 MRR 等价（代码里保留了函数以便未来扩展到多相关文档）。
- **`main.py`**：`build_retrievers()` 集中定义用哪些检索器（加新检索器在这里加一行即可）；`evaluate()` 对单个检索器做索引+检索+评测。
- **`demo.py`**：启动时用同一个模型**离线编码三套语料常驻内存**，界面下拉框切数据集即时生效；回答函数 = 编码问句 → 点积 → top-k → 返回「匹配问句 + 相似度 + 答案」。

## 5. 如何扩展

- **加新数据集**：在 `src/data.py` 的 `DATA_SOURCES` 加一条、写一个 `_load_xxx()` 返回 `FaqDataset`，再在 `load_dataset` 里 dispatch；`config.yaml` 的 `dataset.name` 改一下即可切换。
- **加新检索器**：新建 `src/retrievers/xxx.py`，继承 `Retriever` 实现 `index`/`search`，在 `__init__.py` 导出、`main.py` 的 `build_retrievers` 里加一行。
- **换句向量模型**：改 `config.yaml` 的 `sbert.model_name`（如 `moka-ai/m3e-small`、`BAAI/bge-base-zh-v1.5`）。

## 6. 已做的工程优化与剩余改进空间

**已应用的优化**：

1. **模型复用**：`HybridRetriever` 改为复用外部已构建的 BM25 / SBERT 实例（`main.py` 统一构建一次），避免重复加载 bge 模型。
2. **语料向量缓存**：`SBERTRetriever.index()` 按「模型名 + 语料内容」哈希，把编码结果存到 `outputs/cache/emb_*.npy`，二次运行直接加载、免重复编码。
3. **Hybrid 可配置**：`config.yaml` 的 `model.use_hybrid` 控制是否启用混合检索。

**仍可改进**：

1. BM25 的 `score_all` 是纯 Python 双层循环（O(查询数 × 文档数)），大语料下偏慢，可 numpy 向量化或改用 `rank_bm25`。
2. `mrr` 与 `map_score` 逻辑重复（单相关文档下等价），可合并成一个函数并注明。
