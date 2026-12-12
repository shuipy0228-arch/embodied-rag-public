"""知识图谱: 三元组建图 + 实体匹配图检索。

组成:
- build_kg(triples_rows): 读三元组原始行, 实体归一化 + 重复边聚合;
- save_kg / load_kg: kg 的 JSON 落盘与读取;
- GraphRetrieverV2(kg, chunks, config): 实体匹配 -> 1 跳邻居扩展 -> chunk 打分。

接口约定与 v0/v1 检索器兼容:
- add(Chunk) 逐条加入语料; chunks 属性为已加入的 Chunk 列表;
- search(query, k) -> list[dict], 每个 dict 含
  chunk_id / title / text / source / score / signals;
  signals 内带 "graph2" (归一化图得分) 与 "matched_entities" (查询匹配到的实体名)。

纯标准库实现 (jieba 可选, 仅用于查询切词, 缺失时退回正则切词, 保证模块可用)。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from math import log
from pathlib import Path

from embodied_rag.core import Chunk

# jieba 可选导入 (缺失时退回正则切词, 保证模块可用)
try:
    import jieba

    jieba.setLogLevel(60)  # 关闭 "Building prefix dict" 日志
    _HAS_JIEBA = True
except ImportError:  # pragma: no cover
    jieba = None
    _HAS_JIEBA = False

# 每个节点/每条边最多保留的 chunk_id 数 (mentions/count 不受影响)
CHUNK_ID_CAP = 20

# GraphRetrieverV2 默认配置 (config 参数可逐项覆盖)
DEFAULT_CONFIG = {
    "match_top_k": 8,  # 查询最多匹配的实体数
    "matched_weight": 1.0,  # 匹配实体权重
    "neighbor_weight": 0.5,  # 1 跳邻居实体权重
    "max_neighbors": 64,  # 邻居实体上限 (按边权 log(1+count) 降序保留)
    "min_entity_len": 2,  # 子串/词方向匹配要求实体名(或查询词)最小长度, 控制噪声
}

_EN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]{2,}")


def _norm(name) -> str:
    """实体/关系归一化: strip + 压缩连续空白为单个空格 + lower。"""
    return " ".join(str(name).split()).lower()


# ---------------------------------------------------------------- 建图


def build_kg(triples_rows) -> dict:
    """从三元组原始行构建知识图谱。

    triples_rows: 每行 {"chunk_id", ..., "triples": [{"head","relation","tail"}, ...]},
      与 scripts/extract_triples.py 的输出一致。

    归一化: 实体/关系均以 strip + 压缩空白 + lower 为聚合 key,
      节点/边的 "name"/"relation" 字段保留首现原文。
    聚合: 完全相同的 (head, relation, tail) 边合并计数; 每节点/每边的
      chunk_ids 去重保序, 最多保留 CHUNK_ID_CAP=20 个; mentions/count 不设上限。

    返回 {"nodes": {norm_key: {"name", "mentions", "chunk_ids"}},
          "edges": [{"head", "tail", "relation", "count", "chunk_ids"}]}
    """
    node_name: dict[str, str] = {}  # key -> 首现原文
    node_mentions: dict[str, int] = defaultdict(int)
    node_chunks: dict[str, list] = defaultdict(list)
    edges: dict[tuple, dict] = {}  # (head_key, rel_key, tail_key) -> 聚合边
    for row in triples_rows:
        cid = str(row.get("chunk_id", "") or "")
        for t in row.get("triples") or []:
            if not isinstance(t, dict):
                continue
            head_raw, rel_raw, tail_raw = (
                t.get("head"),
                t.get("relation"),
                t.get("tail"),
            )
            if not head_raw or not rel_raw or not tail_raw:
                continue
            h, tl = _norm(head_raw), _norm(tail_raw)
            rk = _norm(rel_raw)
            if not h or not tl or not rk:
                continue
            for raw, key in ((head_raw, h), (tail_raw, tl)):
                if key not in node_name:
                    node_name[key] = str(raw).strip()
                node_mentions[key] += 1
                lst = node_chunks[key]
                if cid and len(lst) < CHUNK_ID_CAP and cid not in lst:
                    lst.append(cid)
            ek = (h, rk, tl)
            if ek not in edges:
                edges[ek] = {
                    "relation": str(rel_raw).strip(),
                    "count": 0,
                    "chunk_ids": [],
                }
            e = edges[ek]
            e["count"] += 1
            if cid and len(e["chunk_ids"]) < CHUNK_ID_CAP and cid not in e["chunk_ids"]:
                e["chunk_ids"].append(cid)
    nodes = {
        k: {
            "name": node_name[k],
            "mentions": node_mentions[k],
            "chunk_ids": node_chunks[k],
        }
        for k in node_name
    }
    edges_out = [
        {
            "head": h,
            "tail": tl,
            "relation": e["relation"],
            "count": e["count"],
            "chunk_ids": e["chunk_ids"],
        }
        for (h, _rk, tl), e in edges.items()
    ]  # 按首现顺序
    return {"nodes": nodes, "edges": edges_out}


def save_kg(kg: dict, path) -> None:
    """kg 写 JSON 文件 (UTF-8, 中文不转义)。"""
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(kg, ensure_ascii=False, indent=1), encoding="utf-8")


def load_kg(path) -> dict:
    """读取 save_kg 落盘的 kg JSON 文件。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 查询切词


def _query_words(query: str) -> set:
    """查询切词: 英文 token 全保留, 中文用 jieba (缺失时退回 CJK 连续串)。"""
    words = set()
    for m in _EN_TOKEN.findall(query):
        words.add(m.lower())
    if _HAS_JIEBA:
        for t in jieba.lcut(query):
            n = _norm(t)
            if n:
                words.add(n)
    else:  # pragma: no cover - 仅无 jieba 环境走到
        for run in _CJK_RUN.findall(query):
            words.add(run)
    return words


# ---------------------------------------------------------------- 图检索器


class GraphRetrieverV2:
    """基于 KG 的实体匹配 + 1 跳邻居扩展检索器。

    检索流程:
    1. 实体匹配 (match_entities): 先精确匹配归一化 key, 再子串双向匹配
       (query 包含实体名 / 实体名包含查询词), 取 top-8 (config["match_top_k"]);
       优先级: 精确 > query 包含实体名 > 实体名包含查询词, 同级内实体名更长、
       mentions 更高者优先。
    2. 邻居扩展: 从匹配实体沿边扩展 1 跳邻居, 边权 = log(1 + count),
       按边权降序最多保留 config["max_neighbors"] 个邻居实体。
    3. chunk 打分: 得分 = Σ(匹配实体在该 chunk 的出现次数 × matched_weight
       + 邻居实体出现次数 × neighbor_weight), 出现次数按 title+text
       大小写不敏感子串计数; 按最高分归一化后返回 top-k。
    """

    def __init__(self, kg, chunks=None, config=None):
        if isinstance(kg, (str, Path)):  # 允许直接传 kg 文件路径
            kg = load_kg(kg)
        self.kg = kg
        self.nodes: dict = kg.get("nodes", {})
        self._adj: dict[str, list] = defaultdict(list)  # key -> [(邻居key, 边权)]
        for e in kg.get("edges", []):
            w = log(1 + e.get("count", 1))
            h, t = e.get("head"), e.get("tail")
            if not h or not t:
                continue
            self._adj[h].append((t, w))
            if t != h:  # 自环不产生新邻居
                self._adj[t].append((h, w))
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        self.chunks: list[Chunk] = []
        self._texts: dict[str, str] = {}  # chunk_id -> (title+" "+text).lower()
        for c in chunks or []:
            self.add(c)

    # -- 语料 --

    @staticmethod
    def _as_chunk(chunk) -> Chunk:
        if isinstance(chunk, Chunk):
            return chunk
        return Chunk(
            chunk["chunk_id"],
            chunk.get("title", "") or "",
            chunk.get("text", "") or "",
            chunk.get("source", "") or "",
        )

    def add(self, chunk):
        c = self._as_chunk(chunk)
        self.chunks.append(c)
        self._texts[c.chunk_id] = (c.title + " " + c.text).lower()

    # -- 实体匹配 --

    def match_entities(self, query) -> list:
        """返回 [(key, 原文实体名)], 按匹配优先级排序, 最多 match_top_k 个。"""
        cfg = self.config
        qn = _norm(query)
        if not qn:
            return []
        picked: dict[str, tuple] = {}  # key -> (tier, -长度, -mentions, norm名)
        for key, node in self.nodes.items():
            name = _norm(node.get("name") or key)
            if not name:
                continue
            if name == qn or key == qn:
                picked[key] = (0, 0, -int(node.get("mentions", 0)), name)
            elif len(name) >= cfg["min_entity_len"] and name in qn:
                picked[key] = (1, -len(name), -int(node.get("mentions", 0)), name)
        for w in _query_words(query):
            if len(w) < cfg["min_entity_len"]:
                continue
            for key, node in self.nodes.items():
                if key in picked:
                    continue
                name = _norm(node.get("name") or key)
                if name and w in name:
                    picked[key] = (2, -len(w), -int(node.get("mentions", 0)), name)
        ranked = sorted(picked.items(), key=lambda kv: kv[1] + (kv[0],))
        return [
            (k, self.nodes[k].get("name") or k) for k, _ in ranked[: cfg["match_top_k"]]
        ]

    # -- 检索 --

    def search(self, query, k: int = 5) -> list:
        matched = self.match_entities(query)
        if not matched or not self.chunks:
            return []
        cfg = self.config
        matched_keys = [key for key, _ in matched]
        matched_set = set(matched_keys)
        # 1 跳邻居扩展: 边权 log(1+count), 邻居间取最大边权排序去重
        best_nb: dict[str, float] = {}
        for mk in matched_keys:
            for nb, w in self._adj.get(mk, ()):
                if nb in matched_set:
                    continue
                if nb not in best_nb or w > best_nb[nb]:
                    best_nb[nb] = w
        neighbors = sorted(best_nb, key=lambda nb: (-best_nb[nb], nb))[
            : cfg["max_neighbors"]
        ]
        weights = {key: float(cfg["matched_weight"]) for key in matched_keys}
        for nb in neighbors:
            weights[nb] = float(cfg["neighbor_weight"])
        # chunk 打分: 出现次数按 lower 后的 title+text 子串计数
        scored = []
        for c in self.chunks:
            text = self._texts.get(c.chunk_id)
            if text is None:  # 兼容外部直接改 chunks 列表的情况
                text = (c.title + " " + c.text).lower()
                self._texts[c.chunk_id] = text
            raw = 0.0
            for key, w in weights.items():
                nm = _norm(self.nodes[key].get("name") or key)
                occ = text.count(nm) if nm else 0
                if occ:
                    raw += w * occ
            if raw > 0:
                scored.append((raw, c))
        if not scored:
            return []
        mx = max(r for r, _ in scored) or 1.0
        scored.sort(key=lambda rc: (-rc[0], rc[1].chunk_id))
        matched_names = [name for _, name in matched]
        rows = []
        for raw, c in scored[: max(1, k)]:
            score = raw / mx
            rows.append(
                {
                    "chunk_id": c.chunk_id,
                    "title": c.title,
                    "text": c.text,
                    "source": c.source,
                    "score": round(score, 6),
                    "signals": {
                        "graph2": round(score, 4),
                        "matched_entities": list(matched_names),
                    },
                }
            )
        return rows
