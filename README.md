# Embodied RAG

用 BM25 和实体关系图检索机器人文档，按排名融合结果，并返回可追溯的原文。

```text
Query → BM25 + Entity graph → RRF → Evidence + Citations
```

## 快速开始

推荐使用 Python 3.11 和独立虚拟环境。在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python -m embodied_rag.demo DepthCam
python -m pytest -q
```

示例在三条虚构设备记录中检索。第一条命中应为 `a`，来源为 `sensor-note`。改用 `QuasarUnknown` 可验证无命中时的拒答。

## 检索与评测

| 模块 | 实现 |
| --- | --- |
| [关键词检索](embodied_rag/ranking.py) | BM25 做文档长度归一化，RRF 按排名融合两路结果 |
| [实体图](embodied_rag/graph.py) | 合并重复三元组，对直接命中和一跳邻居分别加权 |
| [检索接口](embodied_rag/engine.py) | 拒绝重复文档 ID，输出各路排名与原文引用 |
| [评测](embodied_rag/metrics.py) | Recall、MRR、nDCG 和引用支持率 |

用 `python -m uvicorn embodied_rag.api:app` 启动本地示例。向 `/retrieve` 或 `/answer` 发送 POST 请求，请求体为 `{"query": "DepthCam", "k": 2}`。前者提供排名，后者提供摘录与引用。

## 适用范围

公开版演示词法召回、图谱扩展和抽取式回答。无命中时拒答，命中并不保证证据充分。完整实验另有向量微调、重排和生成式判定，私有语料与评测集不随仓库提供。
