import math
import pytest
from embodied_rag.core import Chunk
from embodied_rag.ranking import BM25Retriever, rrf_fuse, tokenize


def _tiny_bm25():
    r = BM25Retriever()  # k1=1.5 b=0.75
    r.add(Chunk("d1", "", "apple banana apple", "s1"))  # len 3
    r.add(Chunk("d2", "", "banana cherry", "s2"))  # len 2
    return r


def test_bm25_exact_scores_length_norm_and_idf():
    """手算: N=2, avgdl=2.5, idf=ln(1+(N-df+0.5)/(df+0.5)), 含 k1/b 长度归一化。"""
    r = _tiny_bm25()
    scores = r.bm25_scores("banana")
    k1, b, avgdl = 1.5, 0.75, 2.5
    idf_banana = math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))  # df=2 -> ln(1.2)
    # d1: dl=3; d2: dl=2; tf 均=1
    expected_d1 = idf_banana * (1 * (k1 + 1)) / (1 + k1 * (1 - b + b * 3 / avgdl))
    expected_d2 = idf_banana * (1 * (k1 + 1)) / (1 + k1 * (1 - b + b * 2 / avgdl))
    assert scores["d1"] == pytest.approx(expected_d1, rel=1e-9)
    assert scores["d2"] == pytest.approx(expected_d2, rel=1e-9)
    # 文档长度归一化生效: 短文档 d2 得分更高
    assert scores["d2"] > scores["d1"]
    assert scores["d2"] / scores["d1"] == pytest.approx(
        expected_d2 / expected_d1, rel=1e-9
    )


def test_bm25_rare_term_higher_idf_and_search_order():
    r = _tiny_bm25()
    scores_banana = r.bm25_scores("banana")
    scores_cherry = r.bm25_scores("cherry")  # df=1 -> idf=ln(2) > ln(1.2)
    idf_cherry = math.log(2.0)
    expected_d2 = idf_cherry * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2.5))
    assert scores_cherry["d2"] == pytest.approx(expected_d2, rel=1e-9)
    assert scores_cherry["d2"] > scores_banana["d2"]
    # search(): 只返回命中文档, 按分数降序; signals["bm25"] 为 max 归一化
    hits = r.search("cherry", 5)
    assert [h["chunk_id"] for h in hits] == ["d2"]
    assert hits[0]["signals"]["bm25"] == pytest.approx(1.0, abs=1e-4)
    hits2 = r.search("banana", 5)
    assert [h["chunk_id"] for h in hits2] == ["d2", "d1"]
    assert hits2[1]["signals"]["bm25"] == pytest.approx(
        scores_banana["d1"] / scores_banana["d2"], abs=1e-4
    )
    # 返回格式与 v0 兼容
    assert set(hits2[0].keys()) == {
        "chunk_id",
        "title",
        "text",
        "source",
        "score",
        "signals",
    }


def test_bm25_tf_saturation_and_lowercase():
    r = BM25Retriever()
    r.add(Chunk("long", "", "robot " * 50 + "calibration", "s"))  # tf(robot)=50, dl=51
    r.add(Chunk("short", "", "robot", "s"))  # tf(robot)=1, dl=1
    scores = r.bm25_scores("robot")
    k1, b = 1.5, 0.75
    n, avgdl = 2, 26.0
    idf = math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))
    e_long = idf * (50 * (k1 + 1)) / (50 + k1 * (1 - b + b * 51 / avgdl))
    e_short = idf * (1 * (k1 + 1)) / (1 + k1 * (1 - b + b * 1 / avgdl))
    assert scores["long"] == pytest.approx(e_long, rel=1e-9)
    assert scores["short"] == pytest.approx(e_short, rel=1e-9)
    # tf 饱和: tf=50 不线性碾压 tf=1, 但仍应更高
    assert e_long < 3 * e_short
    # 英文 lower: 大写查询与小写查询等价
    assert r.bm25_scores("ROBOT") == r.bm25_scores("robot")


def test_tokenize_mixed_zh_en():
    toks = tokenize("LeRobot 记录校准, SO-101 arm!")
    assert "lerobot" in toks and all(t == t.lower() for t in toks)
    assert "记录" in toks or "记录校准" in toks  # jieba 分词, 不锁定具体粒度
    assert all(
        t.strip() and any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in t)
        for t in toks
    )  # 纯标点/空白 (如 ",") 被过滤


# ---------------------------------------------------------------- RRF


def test_rrf_formula_and_ordering():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 63)
    # 平票: a 与 b 并列第一, c 与 d 并列第三
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]
    order = sorted(fused, key=lambda x: -fused[x])
    assert set(order[:2]) == {"a", "b"} and set(order[2:]) == {"c", "d"}


def test_rrf_k_parameter_and_top_weighting():
    fused = rrf_fuse([["x", "y"]], k=0)
    assert fused["x"] == pytest.approx(1.0)  # rank0 -> 1/(0+0+1)
    assert fused["y"] == pytest.approx(1 / 2)  # rank1 -> 1/(0+1+1)
    # k 越小头部权重差距越大 (单列表: k=0 差 1/2, k=1 差 1/6)
    f1 = rrf_fuse([["x", "y"]], k=1)
    assert fused["x"] - fused["y"] > f1["x"] - f1["y"]
