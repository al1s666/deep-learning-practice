"""文本预处理。

当前用「字符 n-gram」作为中文分词方案（零依赖）。
后续可替换为 jieba 分词，只需实现同样签名的 tokenizer 即可。
"""
import re


def normalize(text: str) -> str:
    """清洗文本：转小写、去空白、去标点，保留中英文与数字。"""
    text = text.lower().strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^a-z0-9一-龥]", "", text)
    return text


def char_ngrams(text: str, n: int = 2):
    """字符 n-gram 分词，例如 '如何退货' -> ['如何','何退','退货']。"""
    t = normalize(text)
    if not t:
        return []
    if len(t) < n:
        return [t]
    return [t[i : i + n] for i in range(len(t) - n + 1)]
