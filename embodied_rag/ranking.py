"""BM25 scoring and reciprocal rank fusion."""

from __future__ import annotations
from collections import Counter, defaultdict
from math import log
import re
from embodied_rag.core import Chunk

try:
    import jieba

    jieba.setLogLevel(60)  # 关闭 "Building prefix dict" 日志
    _HAS_JIEBA = True
except ImportError:  # pragma: no cover
    jieba = None
    _HAS_JIEBA = False

_HAS_TOKEN = re.compile(r"[\w\u4e00-\u9fff]")  # 至少含一个字母/数字/汉字的 token 才保留


def tokenize(text: str) -> list[str]:
    """jieba 分词, 英文部分统一小写; 过滤纯标点/空白 token。

    jieba 缺失时退回 v0 的正则 token 化 (仅测试兜底, 正常环境不会走到)。
    """
    if _HAS_JIEBA:
        return [t.lower() for t in jieba.lcut(text) if _HAS_TOKEN.search(t)]
    from embodied_rag.core import tokens as _v0_tokens

    return _v0_tokens(text)


class BM25Retriever:
    """标准 BM25 (Okapi): 含文档长度归一化, k1=1.5, b=0.75。

    idf 用 Lucene 变体保证非负: idf = ln(1 + (N - df + 0.5) / (df + 0.5))。
    分词: jieba.lcut, 英文小写; title 与 text 拼接后参与索引。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._postings: dict[str, dict[str, int]] = defaultdict(
            dict
        )  # term -> {chunk_id: tf}
        self._df: Counter = Counter()  # term -> df
        self._doc_len: dict[str, int] = {}  # chunk_id -> 分词后长度
        self._texts: dict[str, Chunk] = {}
        self._avgdl: float = 0.0

    def add(self, chunk: Chunk):
        toks = tokenize(chunk.title + " " + chunk.text)
        counts = Counter(toks)
        for term, tf in counts.items():
            self._postings[term][chunk.chunk_id] = tf
        self._df.update(counts.keys())
        self._doc_len[chunk.chunk_id] = len(toks)
        self._texts[chunk.chunk_id] = chunk
        self.chunks.append(chunk)
        total = sum(self._doc_len.values())
        self._avgdl = total / max(1, len(self._doc_len))

    def bm25_scores(self, query: str) -> dict[str, float]:
        """返回 {chunk_id: 原始 BM25 分} (未归一化), 供测试手算校验与 signals 复用。"""
        n = len(self.chunks)
        if n == 0:
            return {}
        avgdl = self._avgdl or 1.0
        k1, b = self.k1, self.b
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):  # 去重, 同一 term 只累计一次
            tf_map = self._postings.get(term)
            if not tf_map:
                continue
            df = self._df.get(term, 0)
            idf = log(1.0 + (n - df + 0.5) / (df + 0.5))
            for cid, tf in tf_map.items():
                dl = self._doc_len.get(cid, 0) or 1
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[cid] += idf * tf * (k1 + 1.0) / denom
        return dict(scores)

    def search(self, query: str, k: int = 5) -> list[dict]:
        raw = self.bm25_scores(query)
        if not raw:
            return []
        ordered = sorted(raw.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        max_s = max(raw.values()) or 1.0
        rows = []
        for cid, s in ordered:
            c = self._texts[cid]
            rows.append(
                {
                    "chunk_id": cid,
                    "title": c.title,
                    "text": c.text,
                    "source": c.source,
                    "score": round(s, 6),
                    "signals": {"bm25": round(s / max_s, 4)},
                }
            )
        return rows


def rrf_fuse(rank_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion。

    rank_lists: 多个按相关度降序的 chunk_id 列表 (最优在前)。
    返回 {chunk_id: 融合分}, 融合分 = sum(1/(k + rank + 1)), rank 从 0 计。
    """
    scores: dict[str, float] = defaultdict(float)
    for lst in rank_lists:
        for rank, cid in enumerate(lst):
            scores[cid] += 1.0 / (k + rank + 1)
    return dict(scores)
