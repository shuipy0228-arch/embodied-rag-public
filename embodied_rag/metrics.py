"""检索评测指标库。纯标准库实现，无外部依赖。

约定:
- ranked_ids: 按得分降序排列的 chunk_id 列表。
- gold_ids: gold chunk_id 集合; 为空时视为 no_answer 类问题,
  各指标返回 0.0, 批量评测时单独统计、不计入检索指标均值。
"""

from math import log2, ceil
import time
from collections import defaultdict

__all__ = [
    "recall_at_k",
    "precision_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "hit_at_k",
    "citation_support",
    "citation_precision",
    "latency_stats",
    "evaluate_retriever",
]


def recall_at_k(ranked_ids, gold_ids, k=5):
    """|topk ∩ gold| / |gold|; gold 为空返回 0.0。"""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    topk = set(ranked_ids[:k])
    return len(topk & gold) / len(gold)


def precision_at_k(ranked_ids, gold_ids, k=5):
    """|topk ∩ gold| / k; gold 为空返回 0.0。"""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    topk = ranked_ids[:k]
    if not topk:
        return 0.0
    return len(set(topk) & gold) / len(topk)


def mrr_at_k(ranked_ids, gold_ids, k=10):
    """第一个 gold 命中排名的倒数, 未命中为 0; gold 为空返回 0.0。"""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    for i, cid in enumerate(ranked_ids[:k]):
        if cid in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked_ids, gold_ids, k=10):
    """二元相关 nDCG@k; gold 为空返回 0.0。"""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    dcg = sum(1.0 / log2(i + 2) for i, cid in enumerate(ranked_ids[:k]) if cid in gold)
    ideal = sum(1.0 / log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal > 0 else 0.0


def hit_at_k(ranked_ids, gold_ids, k=5):
    """topk 内是否命中至少一个 gold。"""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return 1.0 if set(ranked_ids[:k]) & gold else 0.0


def citation_support(cited_ids, gold_ids):
    """引用支持: 答案引用中是否至少含一个 gold chunk。"""
    gold = set(gold_ids)
    if not gold:
        return False
    return bool(set(cited_ids) & gold)


def citation_precision(cited_ids, gold_ids):
    """引用精确率: 引用中 gold 占比; 无引用返回 0.0。"""
    if not cited_ids:
        return 0.0
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return len(set(cited_ids) & gold) / len(cited_ids)


def latency_stats(ms_list):
    """延迟统计(毫秒)。p50/p95 用最近邻秩法, 空列表返回全 0。"""
    vals = sorted(ms_list)
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}

    def nearest_rank(q):
        idx = min(len(vals) - 1, max(0, ceil(q * len(vals)) - 1))
        return vals[idx]

    return {
        "mean": sum(vals) / len(vals),
        "p50": nearest_rank(0.50),
        "p95": nearest_rank(0.95),
    }


def _case_metrics(ranked_ids, gold_ids, ks, mrr_k, ndcg_k):
    row = {}
    for k in ks:
        row[f"recall@{k}"] = recall_at_k(ranked_ids, gold_ids, k)
        row[f"precision@{k}"] = precision_at_k(ranked_ids, gold_ids, k)
        row[f"hit@{k}"] = hit_at_k(ranked_ids, gold_ids, k)
    row[f"mrr@{mrr_k}"] = mrr_at_k(ranked_ids, gold_ids, mrr_k)
    row[f"ndcg@{ndcg_k}"] = ndcg_at_k(ranked_ids, gold_ids, ndcg_k)
    return row


def _mean(rows, key):
    vals = [r[key] for r in rows if key in r]
    return sum(vals) / len(vals) if vals else 0.0


def evaluate_retriever(search_fn, cases, ks=(1, 3, 5), mrr_k=10, ndcg_k=10):
    """批量评测一个检索器。

    search_fn: callable(query, k) -> list[dict], dict 需含 "chunk_id"
      (与 HybridRetriever.search 的返回兼容)。
    cases: list[dict], 每条含 "query", "gold_chunk_ids", 可选
      "question_type" 与 "qa_id"。gold 为空的按 no_answer 单独计数。

    返回 (summary, details):
      summary: 全量均值 + 按 question_type 分组均值 + 延迟统计。
      details: 每题明细(命中排名、各指标、单次延迟), 供误差分析。
    """
    max_k = max(list(ks) + [mrr_k, ndcg_k])
    rows, latencies, n_no_answer, n_answerable = [], [], 0, 0
    for case in cases:
        query = case["query"]
        gold = case.get("gold_chunk_ids") or []
        t0 = time.perf_counter()
        hits = search_fn(query, max_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        ranked = [h["chunk_id"] for h in hits]
        if not gold:
            n_no_answer += 1
            rows.append(
                {
                    "qa_id": case.get("qa_id", ""),
                    "query": query,
                    "question_type": case.get("question_type", "no_answer"),
                    "first_gold_rank": None,
                    "latency_ms": dt_ms,
                    "skip": True,
                }
            )
            continue
        n_answerable += 1
        row = {
            "qa_id": case.get("qa_id", ""),
            "query": query,
            "question_type": case.get("question_type", "unspecified"),
            "latency_ms": dt_ms,
            "skip": False,
        }
        gold_set = set(gold)
        row["first_gold_rank"] = next(
            (i + 1 for i, c in enumerate(ranked[:max_k]) if c in gold_set), None
        )
        row.update(_case_metrics(ranked, gold, ks, mrr_k, ndcg_k))
        rows.append(row)

    scored = [r for r in rows if not r["skip"]]
    metric_keys = (
        [f"recall@{k}" for k in ks]
        + [f"precision@{k}" for k in ks]
        + [f"hit@{k}" for k in ks]
        + [f"mrr@{mrr_k}", f"ndcg@{ndcg_k}"]
    )
    summary = {
        "n_cases": len(cases),
        "n_answerable": n_answerable,
        "n_no_answer": n_no_answer,
        "latency_ms": latency_stats(latencies),
    }
    for key in metric_keys:
        summary[key] = round(_mean(scored, key), 4)
    by_type = {}
    for r in scored:
        by_type.setdefault(r["question_type"], []).append(r)
    summary["by_question_type"] = {
        t: {key: round(_mean(rs, key), 4) for key in metric_keys}
        for t, rs in sorted(by_type.items())
    }
    details = rows
    return summary, details
