"""基线2：BM25（自实现，零外部依赖）。"""
import math
from collections import Counter

import numpy as np

from src.preprocess import char_ngrams
from src.retrievers.base import Retriever


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, ngram=2, k1=1.5, b=0.75, **kwargs):
        self.ngram = ngram
        self.k1 = k1
        self.b = b

    def index(self, corpus):
        self.corpus = corpus
        self.docs = [char_ngrams(d, self.ngram) for d in corpus]
        self.doc_tf = [Counter(d) for d in self.docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / max(1, len(self.docs))
        self.n = len(self.docs)

        self.df = Counter()
        for d in self.docs:
            for t in set(d):
                self.df[t] += 1
        self.idf = {
            t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for t, df in self.df.items()
        }

    def search(self, queries, top_k=5):
        results = []
        for q in queries:
            qt = set(char_ngrams(q, self.ngram))
            scores = []
            for i, d in enumerate(self.docs):
                tf = Counter(d)
                s = 0.0
                for t in qt:
                    if t in tf:
                        idf = self.idf.get(t, 0.0)
                        num = tf[t] * (self.k1 + 1)
                        den = tf[t] + self.k1 * (
                            1 - self.b + self.b * self.doc_len[i] / self.avgdl
                        )
                        s += idf * num / den
                scores.append(s)
            order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
            results.append(order)
        return results

    def score_all(self, queries):
        """返回每个 query 对所有文档的 BM25 分数，形状 [n_queries, n_docs]。"""
        mat = np.zeros((len(queries), self.n))
        for qi, q in enumerate(queries):
            qt = set(char_ngrams(q, self.ngram))
            for i in range(self.n):
                tf = self.doc_tf[i]
                s = 0.0
                for t in qt:
                    if t in tf:
                        idf = self.idf.get(t, 0.0)
                        num = tf[t] * (self.k1 + 1)
                        den = tf[t] + self.k1 * (
                            1 - self.b + self.b * self.doc_len[i] / self.avgdl
                        )
                        s += idf * num / den
                mat[qi, i] = s
        return mat
