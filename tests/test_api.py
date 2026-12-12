import pytest
from fastapi.testclient import TestClient
from embodied_rag.api import app, index
from embodied_rag.engine import EvidenceIndex

client = TestClient(app)


def test_evidence_and_citations():
    assert client.get("/health").json()["documents"] == 3
    payload = {"query": "DepthCam", "k": 1}
    hit = client.post("/retrieve", json=payload).json()["hits"][0]
    answer = client.post("/answer", json=payload).json()
    assert hit["ranks"] == {"bm25": 1, "graph": 1}
    assert answer["citations"] == [{"chunk_id": "a", "source": "sensor-note"}]
    assert answer["answer"] == hit["text"]


def test_abstention():
    assert index.answer("QuasarUnknown")["citations"] == []
    assert index.search("  ") == []


def test_bounds():
    assert client.post("/retrieve", json={"query": "x", "k": 0}).status_code == 422
    with pytest.raises(ValueError):
        EvidenceIndex([index.docs["a"]] * 2, [])
