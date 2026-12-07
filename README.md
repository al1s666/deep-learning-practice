# 电商客服 FAQ 自动问答系统

进阶题「简易购物自动问答系统（电商客服 FAQ 自动应答）」。

本项目采用**检索式问答**路线：把用户问句编码成句向量，在标准问句库中检索语义最相似的标准问句并返回对应答案。相比生成式大模型，检索式方案在纯 CPU 上可快速评测，指标（Top-k 准确率、MRR、MAP）标准、易于做对比实验。

## 功能

- 三套可切换数据集：`faq`（自建 80 意图电商客服 FAQ，含标准答案）/ AFQMC / LCQMC（公开语义匹配基准）
- 四种检索模型：TF-IDF、BM25（自实现）、SBERT（`BAAI/bge-small-zh-v1.5`）、Hybrid（BM25+SBERT 的 RRF 融合）
- 评测指标：Top-1/3/5 准确率、MRR、MAP
- 结果可视化 + 模型架构图
- Gradio 网页 demo（可切换数据集）

## 目录结构

```
faq_qa/
├── run.py                  # 一键评测入口
├── download.py             # 下载 AFQMC / LCQMC 公开数据集
├── config.yaml             # 配置：数据集、模型、超参数
├── requirements.txt        # 依赖清单
├── CODE.md                 # 代码说明（读代码从这里开始）
├── 期末报告.docx            # 实验报告
├── data/raw/faq.json       # 自建 80 意图电商客服 FAQ 数据集
└── src/
    ├── config.py           # 读取配置
    ├── data.py             # 数据加载（faq / afqmc / lcqmc → FaqDataset）
    ├── preprocess.py       # 文本清洗 + 字符 n-gram 分词
    ├── metrics.py          # Top-k / MRR / MAP
    ├── main.py             # 主流程：加载 → 建索引 → 检索 → 评测
    ├── plot.py             # 结果可视化
    ├── plot_architecture.py  # 模型架构图
    ├── demo.py             # Gradio 网页 demo
    └── retrievers/
        ├── base.py         # 检索器抽象接口
        ├── tfidf.py        # TF-IDF
        ├── bm25.py         # BM25（自实现）
        ├── sbert.py        # SBERT 句向量（含语料向量缓存）
        └── hybrid.py       # 混合检索（RRF 融合）
```

## 如何运行

```bash
pip install -r requirements.txt
python download.py             # 下载 AFQMC / LCQMC 数据集（一次性）
python run.py                  # 评测（默认 faq 数据集）
python run.py --dataset afqmc  # 显式切换: faq / afqmc / lcqmc
python src/plot.py             # 生成结果图表
python src/demo.py             # 启动 Gradio 网页 demo
```

## 数据集（三套可切换）

| 名称 | 规模（语料/测试） | 来源 | 许可 |
|---|---|---|---|
| `faq` | 80 / 320 | 自建电商客服 FAQ（含标准答案） | 自建 |
| `afqmc` | 4313 / 1338 | [AFQMC 蚂蚁金融问句匹配（CLUE）](https://github.com/CLUEbenchmark/CLUE) | CC-BY-4.0 |
| `lcqmc` | 8003 / 4402 | [LCQMC（哈工大深圳，COLING 2018）](https://icrc.hitsz.edu.cn/info/1037/1146.htm) | 研究用途 |

- 数据下载与出处标注见 `download.py` 与 `src/data.py` 的 `DATA_SOURCES`。
- AFQMC / LCQMC 为「问句匹配对」数据，本项目以「正例对的 sentence1 为语料（标准问）、sentence2 为测试（用户问）」构造检索任务。
- 句向量模型默认 `BAAI/bge-small-zh-v1.5`，国内网络经 `hf-mirror` 下载（见 `src/retrievers/sbert.py`）。
