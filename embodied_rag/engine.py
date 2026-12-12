"""A local, extractive baseline. Inputs are supplied in memory."""

from dataclasses import asdict
from .graph import GraphRetrieverV2, build_kg
from .ranking import BM25Retriever, rrf_fuse


class EvidenceIndex:
    def __init__(self, chunks, triples):
        self.docs = {}
        self.lexical = BM25Retriever()
        for doc in chunks:
            if doc.chunk_id in self.docs:
                raise ValueError("duplicate chunk_id")
            self.docs[doc.chunk_id] = doc
            self.lexical.add(doc)
        self.graph = GraphRetrieverV2(build_kg(triples), list(self.docs.values()))

    def search(self, query, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        if not query.strip():
            return []
        ranks = {}
        for name, index in (("bm25", self.lexical), ("graph", self.graph)):
            hits = index.search(query, max(20, k))
            ranks[name] = {hit["chunk_id"]: i for i, hit in enumerate(hits, 1)}
        scores = rrf_fuse([list(order) for order in ranks.values()])
        ids = sorted(scores, key=lambda cid: (-scores[cid], cid))[:k]
        return [
            {
                **asdict(self.docs[cid]),
                "score": scores[cid],
                "ranks": {name: order.get(cid) for name, order in ranks.items()},
            }
            for cid in ids
        ]

    def answer(self, query, k=3):
        hits = self.search(query, k)
        return {
            "answer": " ".join(hit["text"] for hit in hits) or "证据不足，无法回答。",
            "citations": [
                {"chunk_id": h["chunk_id"], "source": h["source"]} for h in hits
            ],
        }
