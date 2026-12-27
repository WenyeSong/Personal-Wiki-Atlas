"""验证模拟文档在新增、更新和删除后，原文索引能否同步反映对应变化。

同一组用例覆盖内存替身和可选的本机 Milvus。
"""

import asyncio
import json
import os
from uuid import uuid4

import httpx
import pytest

from app.config import get_settings
from app.models import Scope
from mock_service import repository, retrieval, source_index, uploads
from mock_service.main import app


class MemoryIndex:
    def __init__(self):
        self.rows = {}

    def upsert(self, *, data, **kwargs):
        self.rows.update({row["key"]: row for row in data})

    def delete(self, *, ids, **kwargs):
        for key in ids:
            del self.rows[key]

    def search(self, *, data, filter, limit, **kwargs):
        keys = json.loads(filter.removeprefix("key in "))
        return [sorted([{"id": k, "distance": sum(a*b for a, b in zip(q, self.rows[k]["dense_vector"]))}
                        for k in keys if k in self.rows], key=lambda hit: -hit["distance"])[:limit] for q in data]


@pytest.mark.parametrize("live", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.getenv("RUN_MOCK_MILVUS") != "1", reason="需要本机 Mock Milvus"))])
def test_mock_source_lifecycle(monkeypatch, live):
    settings = get_settings()
    if live:
        assert settings.app_env == "local" and settings.mock_mode and "localhost" in settings.milvus_uri
    else:
        settings = settings.model_copy(update={"embedding_dim": 4})
        db = MemoryIndex()
        monkeypatch.setattr(source_index, "get_client", lambda: db)
        monkeypatch.setattr(source_index, "init_source_collection", lambda: None)
        monkeypatch.setattr(source_index, "_keys", lambda expr: set(db.rows))
    settings = settings.model_copy(update={"embedding_backend": "api"})
    monkeypatch.setattr(source_index, "enabled", lambda: True)
    monkeypatch.setattr(source_index, "get_settings", lambda: settings)
    monkeypatch.setattr(retrieval, "get_settings", lambda: settings)
    calls = []
    vector = [1.0] + [0.] * (settings.embedding_dim - 1)

    async def embed(texts):
        calls.append(texts)
        return [vector for _ in texts]

    monkeypatch.setattr(source_index, "batch_embed", embed)
    monkeypatch.setattr(retrieval, "batch_embed", embed)
    scope = Scope(user_id="synthetic-" + uuid4().hex, kb_id="demo")
    path, doc = uploads.stage_upload(scope, "index.txt", "第一版合成文本".encode())
    target = scope, doc.doc_id
    expr = source_index._filter(*target)

    async def check_r01():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mock") as client:
            body = dict(userId=scope.user_id, kbIds=["demo"], docIds=[doc.doc_id], query="xyz", topN="1", chunkType="all")
            url = "/api/kb/document/chunks/query.json"
            result = (await client.post(url, json=body)).json()
            assert result["code"] == "200" and result["data"]["total"] == "1"
            assert result["data"]["chunks"][0]["doc"]["docId"] == doc.doc_id
            foreign = (await client.post(url, json={**body, "userId": "foreign"})).json()
            assert foreign["data"]["chunks"] == []

    try:
        uploads.process_upload(path)
        keys = source_index._keys(expr)
        assert len(keys) == 1
        assert source_index.sync(target) == (1, 0)
        asyncio.run(check_r01())
        rows = asyncio.run(retrieval.raw_probe_search_batch([vector, vector], 1, user_id=scope.user_id))
        assert [hits[0]["doc_obj"].doc_id for hits in rows] == [doc.doc_id] * 2
        assert calls == [["第一版合成文本"], ["xyz"]]
        assert uploads.retry_uploaded_document(*target)
        assert not source_index._keys(expr)
        path.with_name("source.bin").write_bytes("第二版合成文本".encode())
        uploads.process_upload(path)
        new_keys = source_index._keys(expr)
        assert len(new_keys) == 1 and keys.isdisjoint(new_keys)
    finally:
        repository.delete_document(*target)
    assert not source_index._keys(expr)


def test_mixed_recall_scores_keyword_hits_outside_dense_top_k(monkeypatch):
    from app.models import Chunk, Document

    scope = Scope(user_id="u", kb_id="k")
    chunks = [Chunk(kb_id="k", doc_id="d", chunk_id=str(i), content=text)
              for i, text in enumerate(["无关", "甲方", "甲方约定"])]
    doc = Document(**scope.model_dump(), doc_id="d", doc_name="测试", status="COMPLETED", chunks=chunks)
    other = doc.model_copy(update={"user_id": "other"})
    db = MemoryIndex()
    monkeypatch.setattr(source_index, "enabled", lambda: True)
    monkeypatch.setattr(source_index, "get_client", lambda: db)
    monkeypatch.setattr(retrieval, "list_documents", lambda s: [doc])
    monkeypatch.setattr(retrieval, "get_settings", lambda: get_settings().model_copy(update={"embedding_backend": "api"}))
    for c, score in zip(chunks, [0.99, 0.1, 0.8], strict=True):
        db.rows[source_index.chunk_key(doc, c)] = {"dense_vector": [score]}
    db.rows[source_index.chunk_key(other, chunks[1])] = {"dense_vector": [1.0]}

    async def embed(texts):
        assert texts == ["甲方"]
        return [[1.]]

    monkeypatch.setattr(retrieval, "batch_embed", embed)
    hits = asyncio.run(retrieval.hybrid_search(scope, "甲方", 1))
    assert hits[0][1] == chunks[2]
    assert hits[0][2] == pytest.approx(0.65 + 0.35 * 0.8)
