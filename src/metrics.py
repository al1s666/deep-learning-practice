"""评测指标：Top-k 准确率、MRR、MAP。"""
import numpy as np


def topk_accuracy(ranked, golden, k):
    """Top-k 准确率：正确答案出现在前 k 个检索结果中的比例。"""
    hits = sum(1 for r, g in zip(ranked, golden) if g in r[:k])
    return hits / len(golden)


def recall_at_k(ranked, golden, k):
    """Recall@k。单相关文档场景下与 Top-k 准确率等价（此处保留以便扩展多相关文档）。"""
    return topk_accuracy(ranked, golden, k)


def mrr(ranked, golden):
    """MRR：正确答案排名的倒数均值。"""
    rrs = []
    for r, g in zip(ranked, golden):
        for i, x in enumerate(r):
            if x == g:
                rrs.append(1.0 / (i + 1))
                break
        else:
            rrs.append(0.0)
    return float(np.mean(rrs))


def map_score(ranked, golden):
    """MAP：平均准确率均值。单相关文档场景下与 MRR 相等；多相关文档时可区分。"""
    aps = []
    for r, g in zip(ranked, golden):
        for i, x in enumerate(r):
            if x == g:
                aps.append(1.0 / (i + 1))
                break
        else:
            aps.append(0.0)
    return float(np.mean(aps))
