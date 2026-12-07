"""检索器抽象接口。所有检索器实现 index 与 search 两个方法。"""


class Retriever:
    name = "base"

    def __init__(self, **kwargs):
        pass

    def index(self, corpus):
        """建立索引，corpus 为标准问句列表。"""
        raise NotImplementedError

    def search(self, queries, top_k=5):
        """检索，返回每个 query 的 top_k 个语料下标（按相关度降序）。"""
        raise NotImplementedError
