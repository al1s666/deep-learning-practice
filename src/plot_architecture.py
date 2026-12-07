"""生成模型架构示意图（检索式问答流程）。输出 outputs/figures/architecture.png。"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "figures"

BLUE = "#257de0"
BLUE_LIGHT = "#eef4fc"
ORANGE = "#f47230"
ORANGE_LIGHT = "#fef1e9"
INK = "#191919"
INK2 = "#666666"


def box(ax, cx, cy, w, h, text, fc, ec):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.12,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=10, color=INK, zorder=3)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=16, color=INK2, lw=1.6, zorder=1))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.5, 8.5), facecolor="white")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.axis("off")

    cx = 5.0
    w = 5.2
    # 在线分支（垂直）
    box(ax, cx, 11.0, w, 1.1, "用户问句（query）", "#ffffff", BLUE)
    box(ax, cx, 9.4, w, 1.1, "文本清洗 + 字符二元组分词", BLUE_LIGHT, BLUE)
    box(ax, cx, 7.7, w, 1.4, "SBERT 编码器\n（BERT 编码器 + Mean Pooling）\n→ 句向量 q（L2 归一化）", BLUE_LIGHT, BLUE)
    box(ax, cx, 5.9, w, 1.1, "余弦相似度  q · C", "#ffffff", BLUE)
    box(ax, cx, 4.3, w, 1.1, "Top-k 排序", BLUE_LIGHT, BLUE)
    box(ax, cx, 2.7, w, 1.1, "返回对应标准答案", "#ffffff", BLUE)

    # 离线分支（右侧）
    box(ax, 9.3, 7.7, 4.6, 2.2, "标准问句库（语料）\n离线编码 →\n句向量矩阵 C（L2 归一化）", ORANGE_LIGHT, ORANGE)

    # 箭头
    arrow(ax, cx, 10.45, cx, 10.05)
    arrow(ax, cx, 8.85, cx, 8.45)
    arrow(ax, cx, 7.0, cx, 6.5)
    arrow(ax, cx, 5.35, cx, 4.9)
    arrow(ax, cx, 3.75, cx, 3.3)
    # 离线 -> 相似度
    arrow(ax, 8.35, 6.8, 7.65, 6.1)

    ax.text(cx, 11.9, "在线", ha="center", fontsize=9, color=INK2)
    ax.text(9.3, 9.5, "离线", ha="center", fontsize=9, color=INK2)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "architecture.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
