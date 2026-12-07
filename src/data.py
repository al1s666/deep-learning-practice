"""数据集加载：统一接口，支持 faq / afqmc / lcqmc 切换。

三种数据统一为 FaqDataset：corpus(标准问句库) + queries(用户问句) + golden(每条 query 的正确语料下标) + answers(标准答案)。
AFQMC / LCQMC 为「问句匹配对」数据（sentence1/sentence2/label），原始数据不含答案，
故 answers 字段为补充构造，已在字段值中显式标注。
"""
import json
from dataclasses import dataclass
from pathlib import Path

from src.config import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw"


@dataclass
class FaqDataset:
    name: str
    corpus: list          # 标准问句（知识库）
    queries: list         # 用户问句（测试集）
    golden: list          # 每条 query 对应的正确 corpus 下标
    answers: list         # 与 corpus 对齐的标准答案
    source: str = ""
    url: str = ""
    license: str = ""
    citation: str = ""
    split: str = ""


DATA_SOURCES = {
    "faq": {
        "source": "自建中文电商客服 FAQ 数据集（80 意图，含标准答案）",
        "url": "",
        "license": "自建",
        "citation": "",
    },
    "afqmc": {
        "source": "AFQMC 蚂蚁金融问句匹配（CLUE 基准）",
        "url": "https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip",
        "homepage": "https://github.com/CLUEbenchmark/CLUE",
        "license": "CC-BY-4.0",
        "citation": "@misc{xu2020clue, title={CLUE: A Chinese Language Understanding Evaluation Benchmark}, author={Liang Xu et al.}, year={2020}, eprint={2004.05986}}",
    },
    "lcqmc": {
        "source": "LCQMC 中文问句匹配（哈工大深圳，COLING 2018）",
        "url": "https://bj.bcebos.com/paddlenlp/datasets/lcqmc.zip",
        "homepage": "https://icrc.hitsz.edu.cn/info/1037/1146.htm",
        "license": "研究用途（镜像随附 License.pdf / User_Agreement.pdf）",
        "citation": "@inproceedings{liu-etal-2018-lcqmc, title={LCQMC: A Large-scale Chinese Question Matching Corpus}, author={Liu, Xin and others}, booktitle={COLING 2018}, pages={1952--1962}}",
    },
}


def load_dataset(name, split="dev"):
    """按名称加载数据集。name ∈ {faq, afqmc, lcqmc}。"""
    if name == "faq":
        return _load_faq()
    if name in ("afqmc", "lcqmc"):
        return _load_pair_based(name, split)
    raise ValueError(f"未知数据集: {name}，可选 {list(DATA_SOURCES)}")


def _load_faq():
    path = RAW_DIR / "faq.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    faqs = data["faqs"]
    corpus = [f["standard"] for f in faqs]
    answers = [f["answer"] for f in faqs]
    queries, golden = [], []
    for idx, f in enumerate(faqs):
        for q in f["queries"]:
            queries.append(q)
            golden.append(idx)
    src = DATA_SOURCES["faq"]
    return FaqDataset(
        name="faq", corpus=corpus, queries=queries, golden=golden,
        answers=answers, source=src["source"], license=src["license"],
    )


def _load_pair_based(name, split):
    if name == "afqmc":
        pairs = _read_afqmc(RAW_DIR / "afqmc" / f"{split}.json")
    else:
        pairs = _read_lcqmc(RAW_DIR / "lcqmc" / f"{split}.tsv")

    # 语料 = 全部唯一 sentence1（标准问句库，含正负例，作为干扰项池）
    corpus, idx = [], {}
    for s1, s2, lab in pairs:
        if s1 not in idx:
            idx[s1] = len(corpus)
            corpus.append(s1)

    # 测试 = 正例对（label=1）的 sentence2；golden = 其对应 sentence1 的下标
    queries, golden = [], []
    for s1, s2, lab in pairs:
        if str(lab) == "1":
            queries.append(s2)
            golden.append(idx[s1])

    answers = [
        f"[补充构造] 标准问「{c}」的客服答复（{name.upper()} 原始数据为问句匹配对，不含标准答案）"
        for c in corpus
    ]

    src = DATA_SOURCES[name]
    return FaqDataset(
        name=name, corpus=corpus, queries=queries, golden=golden,
        answers=answers, source=src["source"], url=src["url"],
        license=src["license"], citation=src["citation"], split=split,
    )


def _read_afqmc(path):
    """AFQMC 为 JSONL：每行 {"sentence1","sentence2","label"}，label 为字符串。"""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            pairs.append((o["sentence1"], o["sentence2"], o["label"]))
    return pairs


def _read_lcqmc(path):
    """LCQMC 为 TSV（无表头）：sentence1 \\t sentence2 \\t label。"""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            pairs.append((parts[0], parts[1], parts[2]))
    return pairs
