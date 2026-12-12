"""Synthetic fixtures for retrieval. No external corpus required."""

from .core import Chunk
from .engine import EvidenceIndex


def build_demo():
    chunks = [
        Chunk("a", "DepthCam", "DepthCam 采集深度图。", "sensor-note"),
        Chunk("b", "CloudMap", "CloudMap 将深度图转换为点云。", "geometry-note"),
        Chunk("c", "GripSim", "GripSim 记录夹爪开合状态。", "control-note"),
    ]
    triples = [
        {
            "chunk_id": c.chunk_id,
            "triples": [{"head": c.title, "relation": rel, "tail": obj}],
        }
        for c, rel, obj in zip(
            chunks, ["输出", "读取", "记录"], ["深度图", "深度图", "夹爪状态"]
        )
    ]
    return EvidenceIndex(chunks, triples)


if __name__ == "__main__":
    from argparse import ArgumentParser
    import json

    parser = ArgumentParser()
    parser.add_argument("query", nargs="?", default="DepthCam")
    query = parser.parse_args().query
    index = build_demo()
    print(
        json.dumps(
            {"hits": index.search(query), **index.answer(query)},
            ensure_ascii=False,
            indent=2,
        )
    )
