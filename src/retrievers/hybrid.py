"""混合检索：BM25（稀疏/词法）+ SBERT（稠密/语义）用 RRF 融合。

Reciprocal Rank Fusion: score(d) = Σ_r 1/(k + rank_r(d))，rank 从 1 起。
"""
import numpy as np

from src.retrievers.base import Retriever
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.sbert import SBERTRetriever


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, bm25, sbert, rrf_k=60):
        """复用外部已构建的 BM25 与 SBERT 检索器，避免重复加载模型。"""
        self.bm25 = bm25
        self.sbert = sbert
        self.rrf_k = rrf_k

    def index(self, corpus):
        self.bm25.index(corpus)
        self.sbert.index(corpus)
        self.n = len(corpus)

    def search(self, queries, top_k=5):
        bm = self.bm25.score_all(queries)   # [nq, nd]
        sb = self.sbert.sim_all(queries)    # [nq, nd]

        # 各自排名（0 起）→ 转 1 起
        bm_rank = (-bm).argsort(axis=1).argsort(axis=1) + 1
        sb_rank = (-sb).argsort(axis=1).argsort(axis=1) + 1

        rrf = 1.0 / (self.rrf_k + bm_rank) + 1.0 / (self.rrf_k + sb_rank)
        order = np.argsort(-rrf, axis=1)[:, :top_k]
        return [list(row) for row in order]
