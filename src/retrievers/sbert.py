"""SBERT 句向量检索（稠密检索）。

使用 sentence-transformers，模型默认 paraphrase-multilingual-MiniLM-L12-v2。
国内网络默认走 hf-mirror 下载模型（可被环境变量 HF_ENDPOINT 覆盖）。
"""
import hashlib
import os
from pathlib import Path

# 国内默认走 hf-mirror，避免 huggingface.co 无法访问；用户可用环境变量覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np

from src.retrievers.base import Retriever


class SBERTRetriever(Retriever):
    name = "sbert"

    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2", batch_size=32, **kwargs):
        self.model_name = model_name
        self.batch_size = batch_size
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError("未安装 sentence-transformers，请先 pip install sentence-transformers") from e
        # 优先本地缓存加载，避免每次访问 Hub API（受限流影响）
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)

    def index(self, corpus):
        # 语料向量缓存：按「模型 + 语料内容」哈希存盘，二次运行免重复编码
        cache_dir = Path(__file__).resolve().parent.parent.parent / "outputs" / "cache"
        key = hashlib.md5((self.model_name + "\n" + "\n".join(corpus)).encode("utf-8")).hexdigest()
        cache_file = cache_dir / f"emb_{key}.npy"
        if cache_file.exists():
            self.embeddings = np.load(cache_file)
        else:
            self.embeddings = self.model.encode(
                corpus,
                normalize_embeddings=True,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self.embeddings)

    def search(self, queries, top_k=5):
        qemb = self.model.encode(
            queries,
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        sim = qemb @ self.embeddings.T  # 向量已 L2 归一化，点积即余弦相似度
        order = np.argsort(-sim, axis=1)[:, :top_k]
        return [list(row) for row in order]

    def sim_all(self, queries):
        """返回每个 query 对所有文档的余弦相似度，形状 [n_queries, n_docs]。"""
        qemb = self.model.encode(
            queries, normalize_embeddings=True, batch_size=self.batch_size,
            show_progress_bar=False, convert_to_numpy=True,
        )
        return qemb @ self.embeddings.T
