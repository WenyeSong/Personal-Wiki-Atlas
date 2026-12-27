"""将本地模拟文档的切块同步到 Milvus，并提供原文向量检索。

可见范围由本地文档文件决定，Milvus 仅负责向量检索。
"""

import asyncio
import json
import logging
from threading import Lock

from app.clients.embedding_client import batch_embed
from app.clients.milvus_client import get_client
from app.config import get_settings
from app.models import Chunk, Document, Scope
from app.utils.hashing import hash_text
from mock_service.schema import init_source_collection

_lock = Lock()
logger = logging.getLogger(__name__)


def enabled() -> bool:
    s = get_settings()
    return bool(s.app_env == "local" and s.mock_mode and s.milvus_uri and s.embedding_backend == "api")


def chunk_key(doc: Document, chunk: Chunk) -> str:
    return hash_text(json.dumps([get_settings().embedding_identity, doc.user_id, doc.kb_id, doc.doc_id,
                                 chunk.chunk_id, hash_text(chunk.content)], ensure_ascii=False))


def _filter(scope: Scope, doc_id: str) -> str:
    return " and ".join(f"{name} == {json.dumps(value, ensure_ascii=False)}"
                        for name, value in (("user_id", scope.user_id), ("kb_id", scope.kb_id), ("doc_id", doc_id)))


def _keys(expr: str) -> set[str]:
    it = get_client().query_iterator(collection_name=get_settings().source_collection, filter=expr,
                                     output_fields=["key"], batch_size=1000, consistency_level="Strong")
    keys = set()
    try:
        while rows := it.next():
            keys.update(row["key"] for row in rows)
    finally:
        it.close()
    return keys


async def _write_missing(rows: dict[str, tuple[Document, Chunk]]) -> None:
    s = get_settings()
    by_text = {}
    for key, (_, chunk) in rows.items():
        by_text.setdefault(chunk.content, []).append(key)
    texts = list(by_text)
    width = s.embedding_batch_size * 4
    for start in range(0, len(texts), width):
        batch = texts[start:start + width]
        vectors = await batch_embed(batch)
        data = []
        for text, vector in zip(batch, vectors, strict=True):
            for key in by_text[text]:
                doc, chunk = rows[key]
                data.append(dict(key=key, user_id=doc.user_id, kb_id=doc.kb_id, doc_id=doc.doc_id,
                                 chunk_id=chunk.chunk_id, content=text, dense_vector=vector))
        for offset in range(0, len(data), 256):
            get_client().upsert(collection_name=s.source_collection, data=data[offset:offset + 256])
        logger.info("原文向量回填 %d/%d", start + len(batch), len(texts))


# 对照目标文档补齐原文索引，返回预期条目数和本次缺失条目数。
def sync(target: tuple[Scope, str] | None = None) -> tuple[int, int]:
    """在工作线程同步单个文档或整个本地 Mock。先写新版，再清理旧版。"""
    from mock_service import repository

    if not enabled():
        return 0, 0
    with _lock:
        init_source_collection()
        if target:
            doc = repository.get_document(*target)
            docs = [doc] if doc else []
        else:
            docs = repository.list_all_documents()
        expected = {chunk_key(doc, c): (doc, c) for doc in docs if doc.status == "COMPLETED"
                    for c in doc.chunks if c.kb_id == doc.kb_id and c.doc_id == doc.doc_id}
        current = _keys(_filter(*target) if target else "")
        missing = {key: pair for key, pair in expected.items() if key not in current}
        if missing:
            asyncio.run(_write_missing(missing))
        # 全量回填可能与其他进程共享集合，仅清理明确指定文档的旧版本。
        if target:
            stale = list(current - expected.keys())
            for start in range(0, len(stale), 500):
                get_client().delete(collection_name=get_settings().source_collection, ids=stale[start:start + 500])
        return len(expected), len(missing)


def refresh(scope: Scope, doc_id: str) -> None:
    try:
        sync((scope, doc_id))
    except Exception:
        logger.exception("Mock 原文索引同步失败，请重试回填")


# 用多组向量检索候选片段，按查询顺序返回片段编号与得分的映射列表。
def search(candidates: list[tuple[Document, Chunk]], vectors: list[list[float]], limit: int,
           *, rerank: set[int] | None = None) -> list[dict[int, float]]:
    """只搜索本次可见的当前版本。混合排序需要为全部关键词命中补齐向量分数。"""
    scores: list[dict[int, float]] = [{} for _ in vectors]
    if not candidates or limit <= 0 or not vectors:
        return scores
    groups: tuple[dict[str, int], dict[str, int]] = ({}, {})
    for i, (doc, chunk) in enumerate(candidates):
        if doc.status == "COMPLETED" and (doc.kb_id, doc.doc_id) == (chunk.kb_id, chunk.doc_id):
            groups[int(bool(rerank and i in rerank))][chunk_key(doc, chunk)] = i
    for matched, group in enumerate(groups):
        keys = list(group)
        for start in range(0, len(keys), 512):
            batch = keys[start:start + 512]
            results = get_client().search(
                collection_name=get_settings().source_collection, data=vectors, anns_field="dense_vector",
                search_params={"metric_type": "COSINE"}, filter=f"key in {json.dumps(batch)}",
                limit=len(batch) if matched else min(len(batch), limit), consistency_level="Strong",
            )
            for row, hits in zip(scores, results, strict=True):
                for hit in hits:
                    key = hit.get("key", hit.get("id"))
                    if key in group:
                        row[group[key]] = max(-1.0, min(1.0, float(hit["distance"])))
    return scores
