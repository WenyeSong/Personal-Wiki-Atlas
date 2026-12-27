"""统计一次任务中生成向量的用量，并通过可选的响应头汇总上游检索服务的计数。

响应头中只传递计数，原文和向量保留在各自的服务内。
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar

HEADER = "X-Wiki-Embedding-Usage"
RETRIEVAL_PATHS = {
    "/api/kb/document/chunks/query.json",
    "/api/knowledgecorpus/retrieval/recall.json",
    "/api/pressure/raw_search.json",
    "/api/pressure/raw_search_batch.json",
    "/api/pressure/search.json",
}
_current = ContextVar("embedding_usage", default=None)


def _counts():
    return dict(calls=0, texts=0, batches=0, requests=0, tokens=0, missing=0)


@contextmanager
def capture_embeddings():
    usage = {"local": _counts(), "upstream": _counts(), "unknown_responses": 0}
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


# 根据事件类型和调用明细更新当前向量用量统计，无返回值。
def record_embedding(event: str, fields: dict) -> None:
    current = _current.get()
    if current is None:
        return
    stats = current["local"]
    if event == "embedding.encode":
        stats["calls"] += 1
        stats["texts"] += fields.get("items", 0)
    elif event == "embedding.batch":
        stats["batches"] += 1
        stats["requests"] += fields.get("attempts", 1)
        usage = fields.get("usage")
        if isinstance(usage, dict):
            # 不同供应商可能同时返回输入和合计，向量模型没有生成输出，只取一次。
            for key in ("total_tokens", "prompt_tokens", "input_tokens"):
                value = usage.get(key)
                if type(value) is int and value >= 0:
                    stats["tokens"] += value
                    return
        stats["missing"] += 1


def merge_retrieval_usage(header: str | None) -> None:
    current = _current.get()
    if current is None:
        return
    stats = current["upstream"]
    try:
        values = json.loads(header) if header and len(header) <= 512 else None
    except (ValueError, RecursionError):
        values = None
    if not isinstance(values, dict) or any(type(values.get(k)) is not int or values[k] < 0 for k in stats):
        current["unknown_responses"] += 1
        return
    for key in stats:
        stats[key] += values[key]
