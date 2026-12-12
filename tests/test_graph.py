"""知识图谱 单元测试。

- build_kg: 实体归一化 / 重复边聚合 / chunk_id 上限 / 自环, 全部手算校验;
- GraphRetrieverV2: 3 节点 2 边小 fixture, 精确匹配命中、邻居扩展提分、
  无关查询返回空, 分数均为手算值;
- save_kg/load_kg: 落盘-回读 roundtrip。
"""

from pathlib import Path

import pytest


from embodied_rag.core import Chunk
from embodied_rag.graph import (
    CHUNK_ID_CAP,
    GraphRetrieverV2,
    build_kg,
    load_kg,
    save_kg,
)


# ---------------------------------------------------------------- build_kg 手算校验


def _rows():
    return [
        {
            "chunk_id": "c1",
            "triples": [
                {"head": "LeRobot", "relation": "支持", "tail": "SO-101"},
                {
                    "head": "lerobot ",
                    "relation": "支持",
                    "tail": " so-101 ",
                },  # 归一化后同边
                {"head": "LeRobot", "relation": "使用", "tail": "HDF5"},
            ],
        },
        {
            "chunk_id": "c2",
            "triples": [
                {"head": "SO-101", "relation": "支持", "tail": "LeRobot"},
            ],
        },
    ]


def test_build_kg_entity_normalization_and_display():
    """手算: 4 条三元组 -> lerobot 出现 4 次(head×3+tail×1), so-101 3 次, hdf5 1 次。"""
    kg = build_kg(_rows())
    nodes = kg["nodes"]
    assert set(nodes) == {"lerobot", "so-101", "hdf5"}
    assert nodes["lerobot"]["name"] == "LeRobot"  # 保留首现原文
    assert nodes["lerobot"]["mentions"] == 4
    assert nodes["lerobot"]["chunk_ids"] == ["c1", "c2"]  # chunk 去重保序
    assert nodes["so-101"]["name"] == "SO-101"
    assert nodes["so-101"]["mentions"] == 3
    assert nodes["so-101"]["chunk_ids"] == ["c1", "c2"]
    assert nodes["hdf5"]["mentions"] == 1 and nodes["hdf5"]["chunk_ids"] == ["c1"]


def test_build_kg_edge_aggregation_and_direction():
    """手算: (lerobot,支持,so-101) 出现 2 次聚合为 1 条; 方向相反是另一条边。"""
    kg = build_kg(_rows())
    edges = kg["edges"]
    assert len(edges) == 3
    assert edges[0] == {
        "head": "lerobot",
        "tail": "so-101",
        "relation": "支持",
        "count": 2,
        "chunk_ids": ["c1"],
    }
    by_key = {(e["head"], e["relation"], e["tail"]): e for e in edges}
    assert by_key[("so-101", "支持", "lerobot")]["count"] == 1
    assert by_key[("so-101", "支持", "lerobot")]["chunk_ids"] == ["c2"]
    assert by_key[("lerobot", "使用", "hdf5")]["count"] == 1
    assert sum(e["count"] for e in edges) == 4  # 等于三元组总数


def test_build_kg_chunk_id_cap_20():
    """25 个 chunk 各出 1 条同型三元组: count=25, 但 chunk_ids 只留前 20 个。"""
    rows = [
        {
            "chunk_id": f"c{i:02d}",
            "triples": [{"head": "A", "relation": "rel", "tail": "B"}],
        }
        for i in range(25)
    ]
    kg = build_kg(rows)
    assert CHUNK_ID_CAP == 20
    assert kg["nodes"]["a"]["mentions"] == 25  # mentions 不截断
    assert kg["nodes"]["a"]["chunk_ids"] == [f"c{i:02d}" for i in range(20)]
    assert kg["edges"][0]["count"] == 25
    assert kg["edges"][0]["chunk_ids"] == [f"c{i:02d}" for i in range(20)]


def test_build_kg_self_loop_and_relation_norm():
    """自环 (A, r, A): 节点 mentions +2, 生成一条 head==tail 的边; 关系去首尾空白。"""
    kg = build_kg(
        [
            {
                "chunk_id": "c1",
                "triples": [{"head": "  ROS2  ", "relation": "包含 ", "tail": "ROS2"}],
            }
        ]
    )
    assert set(kg["nodes"]) == {"ros2"}
    assert kg["nodes"]["ros2"]["mentions"] == 2
    e = kg["edges"][0]
    assert e["head"] == "ros2" and e["tail"] == "ros2"
    assert e["relation"] == "包含" and e["count"] == 1 and e["chunk_ids"] == ["c1"]


def test_build_kg_skips_malformed_triples():
    kg = build_kg(
        [
            {
                "chunk_id": "c1",
                "triples": [
                    {"head": "", "relation": "r", "tail": "B"},  # 空 head -> 跳过
                    {"head": "A", "relation": None, "tail": "B"},  # 缺 relation -> 跳过
                    {"head": "A", "relation": "r", "tail": "B"},  # 正常
                ],
            },
            {"chunk_id": "c2"},  # 无 triples 字段
        ]
    )
    assert set(kg["nodes"]) == {"a", "b"}
    assert len(kg["edges"]) == 1 and kg["edges"][0]["count"] == 1


def test_save_load_roundtrip(tmp_path):
    kg = build_kg(_rows())
    p = tmp_path / "kg.json"
    save_kg(kg, p)
    assert load_kg(p) == kg
    assert "LeRobot" in p.read_text(encoding="utf-8")  # 中文/原文不转义


# ---------------------------------------------------------------- GraphRetrieverV2


def _kg():
    return {
        "nodes": {
            "lerobot": {"name": "LeRobot", "mentions": 3, "chunk_ids": ["c1"]},
            "so-101": {"name": "SO-101", "mentions": 2, "chunk_ids": ["c2"]},
            "hdf5": {"name": "HDF5", "mentions": 1, "chunk_ids": ["c3"]},
        },
        "edges": [
            {
                "head": "lerobot",
                "tail": "so-101",
                "relation": "支持",
                "count": 2,
                "chunk_ids": ["c1"],
            },
            {
                "head": "lerobot",
                "tail": "hdf5",
                "relation": "导出",
                "count": 1,
                "chunk_ids": ["c1"],
            },
        ],
    }


def _chunks():
    return [
        Chunk("c1", "LeRobot", "LeRobot 主从臂遥操作", "m1"),  # lerobot ×2
        Chunk("c2", "SO-101 硬件", "so-101 末端夹爪", "m2"),  # so-101 ×2
        Chunk("c3", "HDF5", "hdf5 数据集格式", "m3"),  # hdf5 ×2
        Chunk("c4", "ROS 导航", "nav2 导航栈配置", "m4"),  # 无实体
    ]


def test_graph_search_exact_match_and_neighbor_expansion():
    """手算: query "lerobot" 精确命中; c1=2×1.0, c2/c3=邻居×2×0.5=1.0, 归一化除以 2.0。"""
    r = GraphRetrieverV2(_kg(), _chunks())
    hits = r.search("lerobot", 5)
    assert [h["chunk_id"] for h in hits] == ["c1", "c2", "c3"]  # c4 无关被排除
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-6)
    # 邻居扩展: c2 不含 "lerobot", 因 1 跳邻居 so-101 出现 2 次 -> 2*0.5/2.0 = 0.5
    assert hits[1]["chunk_id"] == "c2"
    assert hits[1]["score"] == pytest.approx(0.5, abs=1e-6)
    assert hits[1]["signals"]["graph2"] == pytest.approx(0.5, abs=1e-4)
    assert hits[1]["signals"]["matched_entities"] == ["LeRobot"]
    # 返回格式与 v0/v1 兼容
    assert set(hits[0].keys()) == {
        "chunk_id",
        "title",
        "text",
        "source",
        "score",
        "signals",
    }
    assert hits[0]["title"] == "LeRobot" and hits[0]["source"] == "m1"


def test_graph_search_query_contains_entity_substring():
    """query 包含实体名 "so-101" (子串方向): c2 得 2×1.0, 邻居 lerobot 使 c1 得 2×0.5。"""
    r = GraphRetrieverV2(_kg(), _chunks())
    hits = r.search("so-101 末端夹爪怎么选", 5)
    assert [h["chunk_id"] for h in hits] == ["c2", "c1"]  # hdf5 不是 so-101 的邻居
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-6)
    assert hits[0]["signals"]["matched_entities"] == ["SO-101"]
    assert hits[1]["score"] == pytest.approx(0.5, abs=1e-6)


def test_graph_search_entity_contains_query_word():
    """实体名包含查询词方向: "leader" 被实体 "SO101Leader" 包含, 精确/子串均不命中。"""
    kg = _kg()
    kg["nodes"]["so101leader"] = {
        "name": "SO101Leader",
        "mentions": 1,
        "chunk_ids": ["c5"],
    }
    chunks = _chunks() + [Chunk("c5", "从臂", "so101leader 固件升级", "m5")]
    r = GraphRetrieverV2(kg, chunks)
    hits = r.search("leader 固件", 5)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "c5"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-6)
    assert hits[0]["signals"]["matched_entities"] == ["SO101Leader"]


def test_graph_search_chinese_entity_substring_and_neighbor():
    """中文实体: query 含 "机械臂标定" -> c1 命中; 邻居 DH参数 使 c2 提分 (1×0.5/1.0)。"""
    kg = {
        "nodes": {
            "机械臂标定": {"name": "机械臂标定", "mentions": 2, "chunk_ids": ["c1"]},
            "dh参数": {"name": "DH参数", "mentions": 1, "chunk_ids": ["c2"]},
        },
        "edges": [
            {
                "head": "机械臂标定",
                "tail": "dh参数",
                "relation": "基于",
                "count": 3,
                "chunk_ids": ["c1"],
            }
        ],
    }
    chunks = [
        Chunk("c1", "标定指南", "机械臂标定需要先读 DH 参数", "m1"),
        Chunk("c2", "参数表", "DH参数与连杆坐标系", "m2"),
    ]
    r = GraphRetrieverV2(kg, chunks)
    hits = r.search("机械臂标定流程是什么", 5)
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-6)
    assert len(hits) == 2
    assert hits[1]["chunk_id"] == "c2"
    assert hits[1]["score"] == pytest.approx(0.5, abs=1e-6)


def test_graph_search_match_top_k_cap_8():
    """12 个实体全部子串命中 -> 只取 top-8, 其余实体的 chunk 不得分。"""
    kg = {
        "nodes": {
            f"e{i:02d}": {"name": f"E{i:02d}", "mentions": 1, "chunk_ids": []}
            for i in range(12)
        },
        "edges": [],
    }
    chunks = [Chunk(f"c{i:02d}", "", f"E{i:02d} 内容", "m") for i in range(12)]
    r = GraphRetrieverV2(kg, chunks)
    hits = r.search("E00 E01 E02 E03 E04 E05 E06 E07 E08 E09 E10 E11", 20)
    assert len(hits) == 8
    assert [h["chunk_id"] for h in hits] == [f"c{i:02d}" for i in range(8)]
    assert hits[0]["signals"]["matched_entities"] == [f"E{i:02d}" for i in range(8)]


def test_graph_search_irrelevant_query_returns_empty():
    r = GraphRetrieverV2(_kg(), _chunks())
    assert r.search("今天天气怎么样", 5) == []
    assert GraphRetrieverV2(_kg(), []).search("lerobot", 5) == []  # 空语料


def test_config_neighbor_weight_override():
    """config 覆盖: 邻居权重置 0 后只剩匹配实体命中的 chunk。"""
    r = GraphRetrieverV2(_kg(), _chunks(), config={"neighbor_weight": 0.0})
    hits = r.search("lerobot", 5)
    assert [h["chunk_id"] for h in hits] == ["c1"]


def test_add_and_chunks_compat_with_chunk_dataclass():
    r = GraphRetrieverV2(_kg(), [])
    for c in _chunks():
        r.add(c)
    assert [c.chunk_id for c in r.chunks] == ["c1", "c2", "c3", "c4"]
    assert r.search("lerobot", 1)[0]["chunk_id"] == "c1"
    # dict 形式的 chunk 行同样兼容
    r2 = GraphRetrieverV2(
        _kg(),
        [
            {
                "chunk_id": "c1",
                "title": "LeRobot",
                "text": "LeRobot 主从臂遥操作",
                "source": "m1",
            }
        ],
    )
    assert r2.search("lerobot", 1)[0]["chunk_id"] == "c1"


def test_retriever_from_saved_kg_file(tmp_path):
    p = tmp_path / "kg.json"
    save_kg(_kg(), p)
    r = GraphRetrieverV2(str(p), _chunks())  # 直接传 kg 文件路径
    hits = r.search("lerobot", 3)
    assert [h["chunk_id"] for h in hits] == ["c1", "c2", "c3"]
