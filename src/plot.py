"""结果可视化：读取 outputs/results_*.json，生成「三数据集 × 三模型」对比图。

输出 PNG 到 outputs/figures/。用法: python src/plot.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# 分类色：已验证色盲安全默认调色板的槽位 1-3（蓝/橙/青），色随实体（模型）固定
COLORS = {"tfidf": "#257de0", "bm25": "#f47230", "sbert": "#00b894"}
MODEL_LABELS = {"tfidf": "TF-IDF", "bm25": "BM25", "sbert": "SBERT (bge-small-zh)"}
MODELS = ["tfidf", "bm25", "sbert"]

DATASETS = ["faq", "afqmc", "lcqmc"]
DATASET_LABELS = {"faq": "faq(自建)", "afqmc": "AFQMC", "lcqmc": "LCQMC"}

# 浅色主题 ink
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def load(ds):
    with open(OUT / f"results_{ds}.json", encoding="utf-8") as f:
        return json.load(f)


def metric_matrix(metric):
    """返回 {model: [faq值, afqmc值, lcqmc值]}。"""
    data = {m: [] for m in MODELS}
    for ds in DATASETS:
        by_name = {m["name"]: m for m in load(ds)["models"]}
        for m in MODELS:
            if metric == "mrr":
                v = by_name[m]["mrr"]
            else:
                v = by_name[m]["topk_acc"][metric]
            data[m].append(v)
    return data


def main():
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = INK
    plt.rcParams["xtick.color"] = INK2
    plt.rcParams["ytick.color"] = INK2

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")
    metrics = [("1", "Top-1 准确率"), ("3", "Top-3 准确率"),
               ("5", "Top-5 准确率"), ("mrr", "MRR (MAP)")]

    x = np.arange(len(DATASETS))
    width = 0.26

    for ax, (mkey, mlabel) in zip(axes.flat, metrics):
        data = metric_matrix(mkey)
        for i, model in enumerate(MODELS):
            bars = ax.bar(x + (i - 1) * width, data[model], width,
                          color=COLORS[model], label=MODEL_LABELS[model], zorder=3)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                        f"{b.get_height():.2f}", ha="center", va="bottom",
                        fontsize=8, color=INK2)

        ax.set_title(mlabel, fontsize=12, color=INK, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS], fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("分数", fontsize=10)
        ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(length=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.99), fontsize=10)
    fig.suptitle("检索式问答：三种检索方法在三个数据集上的表现", fontsize=14,
                 color=INK, y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "result_comparison.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
