from math import log2
from pathlib import Path


from embodied_rag.metrics import (
    recall_at_k,
    precision_at_k,
    mrr_at_k,
    ndcg_at_k,
    hit_at_k,
    citation_support,
    citation_precision,
    latency_stats,
    evaluate_retriever,
)

RANKED = ["a", "b", "c", "d", "e"]
GOLD = {"b", "d"}
TOL = 1e-4


def approx(x, y):
    assert abs(x - y) < TOL, f"{x} != {y}"


def test_recall():
    approx(recall_at_k(RANKED, GOLD, 3), 0.5)  # top3={a,b,c} 命中 b
    approx(recall_at_k(RANKED, GOLD, 5), 1.0)  # top5 含 b,d
    assert recall_at_k(RANKED, set(), 3) == 0.0
    assert recall_at_k([], GOLD, 3) == 0.0


def test_precision():
    approx(precision_at_k(RANKED, GOLD, 3), 1 / 3)
    approx(precision_at_k(RANKED, GOLD, 5), 2 / 5)


def test_mrr():
    approx(mrr_at_k(RANKED, GOLD, 10), 0.5)  # b 在第 2 位
    approx(mrr_at_k(["x", "y"], GOLD, 10), 0.0)
    approx(mrr_at_k(RANKED, GOLD, 1), 0.0)  # 第 1 位不是 gold
    assert mrr_at_k(RANKED, set(), 10) == 0.0


def test_ndcg():
    # dcg = 1/log2(3); idcg = 1/log2(2) + 1/log2(3)
    approx(ndcg_at_k(RANKED, GOLD, 3), 0.63093 / 1.63093)
    # dcg = 1/log2(3) + 1/log2(5); idcg 同上
    approx(ndcg_at_k(RANKED, GOLD, 5), 1.06161 / 1.63093)
    approx(ndcg_at_k(["b", "d", "x"], GOLD, 3), 1.0)  # 理想排序: 两个 gold 占前两位
    approx(ndcg_at_k(["b", "a", "d"], GOLD, 3), 1.5 / 1.63093)  # gold 在第1、3位
    assert ndcg_at_k(RANKED, set(), 5) == 0.0


def test_hit():
    assert hit_at_k(RANKED, GOLD, 2) == 1.0
    assert hit_at_k(RANKED, GOLD, 1) == 0.0


def test_citation():
    assert citation_support(["b", "x"], GOLD) is True
    assert citation_support(["x", "y"], GOLD) is False
    approx(citation_precision(["b", "x"], GOLD), 0.5)
    assert citation_precision([], GOLD) == 0.0
    assert citation_precision(["x"], GOLD) == 0.0


def test_latency_stats():
    s = latency_stats(list(range(1, 101)))
    approx(s["p95"], 95.0)  # 最近邻秩: ceil(0.95*100)-1 = 94 -> 第95个
    approx(s["p50"], 50.0)
    approx(s["mean"], 50.5)
    assert latency_stats([]) == {"mean": 0.0, "p50": 0.0, "p95": 0.0}


def _fake_search_factory(rank_map):
    def search(query, k):
        return [{"chunk_id": cid} for cid in rank_map[query]][:k]

    return search


def test_evaluate_retriever_summary():
    rank_map = {
        "q1": ["a", "b", "c", "d"],  # gold b -> rank2
        "q2": ["c", "d", "a", "b"],  # gold a,b -> rank3
        "q3": ["x", "y", "z"],  # no_answer, gold 为空
    }
    cases = [
        {
            "qa_id": "1",
            "query": "q1",
            "gold_chunk_ids": ["b"],
            "question_type": "single_evidence",
        },
        {
            "qa_id": "2",
            "query": "q2",
            "gold_chunk_ids": ["a", "b"],
            "question_type": "multi_hop",
        },
        {
            "qa_id": "3",
            "query": "q3",
            "gold_chunk_ids": [],
            "question_type": "no_answer",
        },
    ]
    summary, details = evaluate_retriever(
        _fake_search_factory(rank_map), cases, ks=(1, 3), mrr_k=5, ndcg_k=5
    )
    assert summary["n_cases"] == 3 and summary["n_answerable"] == 2
    assert summary["n_no_answer"] == 1
    # q1: recall@3=1, mrr=0.5; q2: top3 只含 a -> recall@3=1/2, mrr=1/3
    approx(summary["recall@3"], 0.75)
    approx(summary["mrr@5"], (0.5 + 1 / 3) / 2)
    approx(summary["by_question_type"]["single_evidence"]["mrr@5"], 0.5)
    # q2: gold={a,b} 在排名3、4位: dcg=1/log2(4)+1/log2(5), idcg=1/log2(2)+1/log2(3)
    approx(
        summary["by_question_type"]["multi_hop"]["ndcg@5"],
        (1 / log2(4) + 1 / log2(5)) / (1 + 1 / log2(3)),
    )
    assert details[0]["first_gold_rank"] == 2
    assert details[2]["skip"] is True and details[2]["first_gold_rank"] is None
    assert summary["latency_ms"]["p95"] > 0


def test_evaluate_retriever_multi_gold_rank_is_first_hit():
    rank_map = {
        "q": ["x", "b", "a"],
    }
    cases = [{"qa_id": "1", "query": "q", "gold_chunk_ids": ["a", "b"]}]
    _, details = evaluate_retriever(_fake_search_factory(rank_map), cases, ks=(3,))
    assert details[0]["first_gold_rank"] == 2  # b 先命中
