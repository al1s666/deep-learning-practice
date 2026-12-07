"""基线1：TF-IDF + 余弦相似度。"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocess import char_ngrams
from src.retrievers.base import Retriever


class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self, ngram=2, **kwargs):
        self.ngram = ngram
        self.vectorizer = TfidfVectorizer(
            tokenizer=lambda s: char_ngrams(s, self.ngram),
            lowercase=False,
            token_pattern=None,
        )
        self.matrix = None

    def index(self, corpus):
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, queries, top_k=5):
        qm = self.vectorizer.transform(queries)
        # TfidfVectorizer 默认对行做 L2 归一化，点积即余弦相似度
        sim = (qm @ self.matrix.T).toarray()
        order = np.argsort(-sim, axis=1)[:, :top_k]
        return [list(row) for row in order]
