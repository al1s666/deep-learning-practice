"""Gradio 网页 demo：电商客服 FAQ 自动问答（支持界面内切换数据集）。

用法: python src/demo.py
启动时只加载本地已具备数据文件的数据集（faq 自带；afqmc/lcqmc 需先 `python download.py` 下载）。
"""
import os
import sys
from pathlib import Path

# 使 `python src/demo.py` 直接运行时也能 import src 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import gradio as gr
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import load_config
from src.data import load_dataset

DATASETS = ["faq", "afqmc", "lcqmc"]


def _available_datasets():
    """返回本地已具备数据文件的数据集（未下载的数据集会被跳过）。"""
    raw = Path(__file__).resolve().parent.parent / "data" / "raw"
    paths = {
        "faq": raw / "faq.json",
        "afqmc": raw / "afqmc" / "dev.json",
        "lcqmc": raw / "lcqmc" / "dev.tsv",
    }
    return [name for name in DATASETS if paths[name].exists()]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    cfg = load_config()
    model_name = cfg["sbert"]["model_name"]
    batch_size = cfg["sbert"].get("batch_size", 32)

    print(f"加载模型 {model_name} ...")
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)

    available = _available_datasets()
    if not available:
        raise SystemExit("没有可用数据集（faq 数据缺失）")

    retrievers = {}
    for name in DATASETS:
        if name not in available:
            print(f"跳过 {name}（数据未下载，先运行 python download.py）")
            continue
        ds = load_dataset(name)
        print(f"编码语料 {name}（{len(ds.corpus)} 条标准问）...")
        embeddings = model.encode(
            ds.corpus, normalize_embeddings=True, batch_size=batch_size,
            show_progress_bar=False, convert_to_numpy=True,
        )
        retrievers[name] = (ds, embeddings)
        print(f"  {name} 就绪")

    def answer(question, top_k, dataset_name):
        question = (question or "").strip()
        if not question:
            return "请输入问题，例如「怎么退货」"
        ds, embeddings = retrievers[dataset_name]
        qemb = model.encode([question], normalize_embeddings=True, convert_to_numpy=True)
        sims = (qemb @ embeddings.T)[0]
        order = np.argsort(-sims)[: int(top_k)]
        lines = []
        for rank, idx in enumerate(order, 1):
            ans = ds.answers[idx] if ds.name == "faq" else "（该数据集为问句匹配对，原始数据不含标准答案）"
            lines.append(
                f"Top-{rank}（相似度 {float(sims[idx]):.3f}）\n"
                f"  匹配问句：{ds.corpus[idx]}\n"
                f"  回答：{ans}"
            )
        return "\n\n".join(lines)

    examples = [
        ["怎么退货", 1, "faq"],
        ["满多少钱包邮", 1, "faq"],
        ["能不能开发票", 1, "faq"],
        ["快递到哪里了", 1, "faq"],
        ["不想买了能取消吗", 1, "faq"],
    ]

    iface = gr.Interface(
        fn=answer,
        inputs=[
            gr.Textbox(label="请输入问题", placeholder="例如：怎么退货？", lines=1),
            gr.Slider(1, 5, value=1, step=1, label="返回 Top-k"),
            gr.Dropdown(choices=available, value=available[0], label="数据集"),
        ],
        outputs=gr.Textbox(label="回答"),
        title="电商客服 FAQ 自动问答系统",
        description=(
            f"检索式问答：用 {model_name} 句向量把用户问句匹配到标准问句并返回答案。"
            "可切换数据集：faq（含真实答案）；afqmc / lcqmc（问句匹配数据，无标准答案）。"
        ),
        examples=examples,
    )
    iface.launch()


if __name__ == "__main__":
    main()
